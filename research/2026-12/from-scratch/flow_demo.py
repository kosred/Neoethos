"""The map on a demo account of MetaTrader 5, by itself, all day. It refuses to touch an account that is not a demo.

pip install MetaTrader5 numpy pandas holidays tzdata
python flow_demo.py            says what it would do and sends nothing
python flow_demo.py --demo     trades on the demo account that is open in MetaTrader 5 (the button "Algo Trading" must be on)

Three times a day it looks at what is known, decides, enters on the minute and, above all, leaves on the minute. Every order is written to flow_demo_trades.csv.
It needs what the map has learned for the month (plans/plan_2027-01.npz from `flow_map.py plan`): it fetches the file of a new month by itself, and uses the last one when there is none.
An empty file with the name STOP beside the program closes everything and ends it."""
import csv
import datetime as dt
import json
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from zoneinfo import ZoneInfo

import holidays
import numpy as np
import pandas as pd

from flow_core import COST, FIX, LEGS, ORIGIN, PLACES, STOP, causes, choose, marks, one_account, path_of
from month_end import closes

HERE = Path(__file__).resolve().parent
PLANS = "https://raw.githubusercontent.com/kosred/Neoethos/claude/research-experiments-2026-12/research/2026-12/from-scratch/plans/"
RISK, MOST = 0.5, 2.0  # percent of the account that one stop costs, and all open stops together
MAGIC, DEVIATION = 20270101, 20  # our own orders, and the points a price may move while the order travels
HISTORY, LEAST_DAYS = 95_000, 300  # five-minute candles to ask for, and the weekdays that the causes need
NY, BEFORE = ZoneInfo("America/New_York"), 90  # seconds before a place opens at which it decides
COLUMNS = ["day", "place", "pair", "side", "why", "planned_start", "planned_end", "hope_bp", "stop_bp", "volume", "asked", "filled", "entered", "spread_in_bp", "left_at", "left_asked", "left", "spread_out_bp", "how", "result_bp", "risks", "money", "commission", "swap"]


class Clock:
    now, sleep = staticmethod(time.time), staticmethod(time.sleep)


def offsets(server):
    """Seconds that the broker's clock is ahead of UTC for every candle. Each week begins at 17:00 in New York, and no clock changes within a week."""
    first = np.r_[0, np.flatnonzero(np.diff(server) > 40 * 3600) + 1]
    ahead = np.full(len(server), np.nan)
    for a, b in zip(first, np.r_[first[1:], len(server)]):
        for hours in range(-6, 13):
            opened = dt.datetime.fromtimestamp(int(server[a]) - hours * 3600, NY)
            if opened.hour == 17 and opened.minute < 30 and opened.weekday() in (4, 6, 0, 1, 2, 3) and a:
                ahead[a:b] = hours * 3600
                break
    return pd.Series(ahead).ffill().bfill().to_numpy()


class Demo:
    def __init__(self, mt5, clock=Clock, send=False, plans=HERE / "plans", log=HERE / "flow_demo_trades.csv", state=HERE / "flow_demo_open.json", index=None):
        self.mt5, self.clock, self.send, self.plans, self.log, self.state = mt5, clock, send, Path(plans), Path(log), Path(state)
        self.index = index or self.yahoo
        self.open = {int(k): v for k, v in json.loads(self.state.read_text()).items()} if self.state.exists() else {}
        account = mt5.account_info()
        if account is None:
            raise SystemExit(f"MetaTrader 5 has no account open: {mt5.last_error()}")
        if account.trade_mode != mt5.ACCOUNT_TRADE_MODE_DEMO:
            raise SystemExit("This is not a demo account. The program does not trade on it.")
        self.names = {pair: self.find(pair) for pair in sorted(set(LEGS.values()) | set(COST))}
        for p in mt5.positions_get() or []:
            if p.magic == MAGIC and p.ticket not in self.open:  # ours, but nobody remembers when it should end
                side = 1 if p.type == mt5.POSITION_TYPE_BUY else -1
                self.open[p.ticket] = {"name": p.symbol, "side": side, "volume": p.volume, "filled": p.price_open, "stop_bp": np.nan, "leave_at": 0, "why": "found open at the start"}

    def say(self, text):
        print(f"{dt.datetime.fromtimestamp(self.clock.now()):%d/%m %H:%M:%S} {text}", flush=True)

    def yahoo(self, today):
        with tempfile.TemporaryDirectory() as fresh:
            return closes(Path(fresh), "^GSPC", (today - pd.Timedelta(days=900)).date(), (today + pd.Timedelta(days=1)).date())

    def find(self, pair):
        """The broker's own name of a pair, EURUSD.r or EURUSDm for example."""
        names = [s.name for s in self.mt5.symbols_get(f"*{pair}*") or [] if s.trade_mode == self.mt5.SYMBOL_TRADE_MODE_FULL]
        if not names:
            raise SystemExit(f"The broker has no {pair} that can be traded")
        name = min(names, key=len)
        self.mt5.symbol_select(name, True)
        return name

    def candles(self, pair, since):
        """The broker's five-minute candles of a pair. The terminal fetches them only when somebody asks, so this asks until they reach from `since` to now."""
        size, still = 0, 0
        while still < 3:
            r = self.mt5.copy_rates_from_pos(self.names[pair], self.mt5.TIMEFRAME_M5, 0, HISTORY)
            n = 0 if r is None else len(r)
            fresh = n and self.mt5.symbol_info_tick(self.names[pair]).time - r["time"][-1] < 900  # both on the broker's clock
            if fresh and r["time"][0] < since:
                break
            still, size = (still + 1, size) if n == size else (0, n)
            self.clock.sleep(2)
        if not fresh:
            raise RuntimeError(f"{pair}: the terminal has no fresh candles, {self.mt5.last_error()}")
        return r["time"].astype(np.int64), r["open"]

    def money(self, days):
        """Every currency in dollars, from the broker's own five-minute candles."""
        out, ahead = {}, None
        for c, pair in LEGS.items():
            server, price = self.candles(pair, days[0].timestamp())
            if ahead is None:
                ahead = pd.Series(offsets(server), server)
                off = self.mt5.symbol_info_tick(self.names[pair]).time - self.clock.now() - ahead.iloc[-1]
                if abs(off) > 900:
                    raise RuntimeError(f"the broker's last quote is {off:+.0f} seconds from this computer's clock: the market is closed or a clock is wrong")
                if off > 5 or off < -60:  # a quiet minute has no quote, but a quote from the future means a slow clock here
                    self.say(f"this computer's clock and the broker's are {off:+.0f} seconds apart: set the clock, the exits depend on it")
            sec = server - ahead.reindex(server, method="ffill").bfill().to_numpy().astype(np.int64)
            out[c] = marks(sec, price, days[-1]) * (-1 if pair.startswith("USD") else 1)
        return out

    def plan(self, today):
        file = self.plans / f"plan_{today:%Y-%m}.npz"
        if not file.exists():
            try:
                body = urllib.request.urlopen(PLANS + file.name, timeout=20).read()
                file.write_bytes(body)
                self.say(f"new plan: {file.name}")
            except OSError as error:
                self.say(f"{file.name} cannot be fetched: {error}")
        if not file.exists():
            older = sorted(self.plans.glob("plan_*.npz"))
            if not older:
                raise SystemExit(f"no plan in {self.plans}")
            file = older[-1]
            self.say(f"no plan for {today:%Y-%m}, {file.name} is used")
        return np.load(file)

    def decide(self, place, today):
        """The trades of this place today, exactly as flow_map.py chooses them."""
        days = pd.bdate_range(end=today, periods=LEAST_DAYS + 20)
        shares = pd.Series(self.index(today))
        shares = shares.set_axis(pd.DatetimeIndex(shares.index))
        shares = np.log(shares[shares.index < today])
        closed = holidays.financial_holidays("NYSE", years=range(today.year - 1, today.year + 1))
        if shares.index[-1] < next(d for d in days[-2::-1] if d.date() not in closed):
            raise RuntimeError(f"the last close of the S&P 500 is of {shares.index[-1]:%d/%m}, yesterday's is missing")
        shares, money, plan = shares.reindex(days, method="ffill"), self.money(days), self.plan(today)
        enough = min(np.isfinite(p[int((days[0].timestamp() - ORIGIN) // 300) :]).sum() for p in money.values())
        if enough < LEAST_DAYS * 200:
            self.say(f"only {enough} candles of five minutes: set 'Max bars in chart' to Unlimited in MetaTrader 5 and open the seven dollar pairs on M5")
        x = causes(days, money, shares)
        assert list(x.columns) == list(plan["causes"]), "the plan was made with other causes"
        clock, path = path_of(place, days, money)
        guess, effect = np.full((len(days), path.shape[1] - 1, path.shape[2]), np.nan), plan[place].astype(float)
        guess[-1] = np.tensordot(x.to_numpy()[-1], effect, 1)
        t = choose(place, days, clock, path, x, guess, {today.year * 12 + today.month: effect}, COST)
        return one_account(t[t["day"] == today])

    def tick(self, name):
        t = self.mt5.symbol_info_tick(name)
        return t.bid, t.ask

    def order(self, name, side, volume, comment, **more):
        """A market order; asks again for a few seconds when the price has moved."""
        mt5, info = self.mt5, self.mt5.symbol_info(name)
        filling = mt5.ORDER_FILLING_FOK if info.filling_mode & 1 else mt5.ORDER_FILLING_IOC if info.filling_mode & 2 else mt5.ORDER_FILLING_RETURN
        for _ in range(40):
            bid, ask = self.tick(name)
            r = mt5.order_send({"action": mt5.TRADE_ACTION_DEAL, "symbol": name, "volume": volume, "type": mt5.ORDER_TYPE_BUY if side > 0 else mt5.ORDER_TYPE_SELL, "price": ask if side > 0 else bid,
                                "deviation": DEVIATION, "magic": MAGIC, "comment": comment, "type_time": mt5.ORDER_TIME_GTC, "type_filling": filling, **more})
            if r is not None and r.retcode == mt5.TRADE_RETCODE_DONE:
                return r, bid, ask
            self.say(f"{name}: order refused, {mt5.last_error() if r is None else (r.retcode, r.comment)}")
            self.clock.sleep(0.5)
        return None, bid, ask

    def enter(self, trade):
        name, side = self.names[trade["pair"]], int(trade["side"])
        info, (bid, ask) = self.mt5.symbol_info(name), self.tick(name)
        price, stop_bp = (ask if side > 0 else bid), STOP * trade["swing"]
        stop = round(price * np.exp(-side * stop_bp / 1e4), info.digits)
        account = self.mt5.account_info()
        lost = -(self.mt5.order_calc_profit(self.mt5.ORDER_TYPE_BUY if side > 0 else self.mt5.ORDER_TYPE_SELL, name, 1.0, price, stop) or np.nan)
        volume = np.floor(account.equity * RISK / 100 / lost / info.volume_step) * info.volume_step
        volume = round(min(volume, info.volume_max), 8)
        text = f"{trade['place']} {trade['pair']} {'buy' if side > 0 else 'sell'} {volume} lots, stop {stop_bp:.0f} bp, until {trade['until']}, because of: {trade['why']}"
        if not volume >= info.volume_min:
            return self.say(f"too small for the account: {text}")
        if (len(self.open) + 1) * RISK > MOST:
            return self.say(f"enough risk is open already: {text}")
        if not self.send:
            return self.say(f"would trade: {text}")
        r, bid, ask = self.order(name, side, volume, f"map {trade['place']} {trade['until']}", sl=stop)
        if r is None:
            return self.say(f"not entered: {text}")
        ticket, filled = next(((p.ticket, p.price_open) for p in self.mt5.positions_get(symbol=name) or [] if p.magic == MAGIC), (r.order, r.price or price))
        self.open[ticket] = trade | {"name": name, "volume": volume, "asked": ask if side > 0 else bid, "filled": filled, "entered": self.clock.now(), "stop_bp": stop_bp, "spread_in_bp": np.log(ask / bid) * 1e4}
        self.keep()
        self.say(f"entered at {filled}: {text}")

    def keep(self):
        self.state.write_text(json.dumps(self.open, default=float))

    def leave(self, ticket, how="clock"):
        """Closes one position, or writes down what its stop did."""
        t = self.open[ticket]
        name, side = t["name"], int(t["side"])
        bid, ask = self.tick(name)
        here = [p for p in self.mt5.positions_get(symbol=name) or [] if p.ticket == ticket]
        if here:
            r, bid, ask = self.order(name, -side, here[0].volume, "map out", position=ticket)
            if r is None:
                return self.say(f"{name} IS STILL OPEN, close it by hand (ticket {ticket})")
        else:
            how = "stop"
        left_at, ahead = self.clock.now(), round((self.mt5.symbol_info_tick(name).time - self.clock.now()) / 1800) * 1800
        self.clock.sleep(1)
        deals = [d for d in self.mt5.history_deals_get(position=ticket) or []]
        out = [d for d in deals if d.entry != self.mt5.DEAL_ENTRY_IN]
        price = out[-1].price if out else (bid if side > 0 else ask)
        result = side * np.log(price / t["filled"]) * 1e4
        sums = {k: sum(getattr(d, k) for d in deals) for k in ("profit", "commission", "swap")}
        row = {**{k: t.get(k) for k in COLUMNS}, "left_at": out[-1].time - ahead if out and how == "stop" else left_at, "left_asked": bid if side > 0 else ask, "left": price, "spread_out_bp": np.log(ask / bid) * 1e4, "how": how, "result_bp": result, "risks": result / t["stop_bp"],
               "money": sums["profit"], "commission": sums["commission"], "swap": sums["swap"]}
        new = not self.log.exists()
        with self.log.open("a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, COLUMNS)
            if new:
                w.writeheader()
            w.writerow(row)
        del self.open[ticket]
        self.keep()
        self.say(f"left {name} at {price} by {how}: {result:+.1f} bp, {result / t['stop_bp']:+.2f} of the risk, money {sum(sums.values()):+.2f}")

    def coming(self, now):
        """When the next place opens: (moment of the decision, place, day)."""
        found = []
        for add in range(5):
            day = pd.Timestamp(dt.datetime.fromtimestamp(now, dt.timezone.utc).date()) + pd.Timedelta(days=add)
            if day.dayofweek < 5:
                for place, (zone, start, _) in PLACES.items():
                    found.append((day.tz_localize(zone).timestamp() + start * 60 - BEFORE, place, day))
        return min(f for f in found if f[0] > now)

    def run(self, until=np.inf):
        """Decisions, entries and exits in the order of the clock. An exit never waits for anything else."""
        waiting = []  # (moment, what, trade)
        self.say("fetching old candles, the first time this takes a few minutes")
        try:
            today = pd.Timestamp(dt.datetime.fromtimestamp(self.clock.now(), dt.timezone.utc).date())
            candles = self.money(pd.bdate_range(end=today, periods=LEAST_DAYS + 20))
            self.say("candles of five minutes found: " + ", ".join(f"{LEGS[c]} {np.isfinite(p).sum()}" for c, p in candles.items()))
        except RuntimeError as error:  # on a weekend the last quote is old: this is asked again before every decision
            self.say(f"{error}")
        when, place, day = self.coming(self.clock.now())
        self.say(f"{'trading on the demo account' if self.send else 'only watching'}; next: {place} at {dt.datetime.fromtimestamp(when + BEFORE):%d/%m %H:%M}")
        while self.clock.now() < until:
            now = self.clock.now()
            for ticket in [k for k, t in self.open.items() if now >= t["leave_at"] or (HERE / "STOP").exists()]:
                self.leave(ticket)
            if (HERE / "STOP").exists():
                return self.say("STOP found: everything is closed")
            due = sorted((w for w in waiting if w[0] <= now), key=lambda w: w[0])
            waiting = [w for w in waiting if w[0] > now]
            for moment, trade in due:
                if now - moment < 120:
                    self.enter(trade)
            if now >= when:
                try:
                    chosen = self.decide(place, day)
                    self.say(f"{place} {day:%d/%m}: {len(chosen)} trades")
                    zone = PLACES[place][0]
                    for t in chosen.to_dict("records"):
                        opened = day.tz_localize(zone).timestamp()
                        out = opened + t["end"] * 60 + (120 if place == "London" and t["end"] == FIX else 1)
                        t |= {"day": f"{day:%Y-%m-%d}", "leave_at": out, "until": f"{dt.datetime.fromtimestamp(out):%H:%M}", "planned_start": opened + t["start"] * 60, "planned_end": out, "hope_bp": t["hope"]}
                        waiting.append((opened + t["start"] * 60 + 1, t))
                except Exception as error:  # a day without trades is better than a wrong one, and open positions must still be closed on time
                    self.say(f"{place} {day:%d/%m}: no trades, {type(error).__name__}: {error}")
                when, place, day = self.coming(max(self.clock.now(), when))
            ahead = min([when] + [w[0] for w in waiting] + [t["leave_at"] for t in self.open.values()])
            self.clock.sleep(min(max(ahead - self.clock.now(), 0.05), 5))


if __name__ == "__main__":
    import MetaTrader5

    if not MetaTrader5.initialize():
        raise SystemExit(f"MetaTrader 5 did not answer: {MetaTrader5.last_error()}")
    try:
        Demo(MetaTrader5, send="--demo" in sys.argv).run()
    finally:
        MetaTrader5.shutdown()
