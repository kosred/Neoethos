"""The map on a demo account of MetaTrader 5, by itself, all day. It refuses to touch an account that is not a demo.

pip install MetaTrader5 numpy pandas holidays tzdata
python flow_demo.py --test     one minute: checks everything the night will need, sends one order, closes it and says what this broker costs
python flow_demo.py            says what it would do and sends nothing
python flow_demo.py --demo     trades on the demo account that is open in MetaTrader 5 (the button "Algo Trading" must be on)

Three times a day it looks at what is known, decides, enters on the minute and, above all, leaves on the minute. Every order is written to flow_demo_trades.csv, all it says to flow_demo_trades.txt.
It needs what the map has learned for the month (plans/plan_2027-01.npz from `flow_map.py plan`): it fetches the file of a new month by itself, and uses the last one when there is none.
An empty file with the name STOP beside the program closes everything and ends it. test_flow_demo.py tries all of it on a pretend terminal."""
import csv
import datetime as dt
import io
import json
import sys
import tempfile
import time
import urllib.request
import zlib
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
FALL = 15  # stops lost since the best moment of the log: a map that works falls so deep once in 25 years, a dead one every second year. From there on nothing new is opened
MAGIC, DEVIATION = 20270101, 20  # our own orders, and the points a price may move while the order travels
HISTORY, LEAST_DAYS = 95_000, 300  # five-minute candles to ask for, and the weekdays that the causes need
NY, BEFORE = ZoneInfo("America/New_York"), 90  # seconds before a place opens at which it decides
CLOCKS = "America/New_York", "Europe/Athens", "UTC"  # whose summer time the clock of a broker may follow
AGAIN = {10004, 10006, 10020, 10021, 10024}  # nothing was done, and asking again makes sense: requote, rejected, price changed, no price, too many requests
MAYBE = {10008, 10009, 10010, 10011, 10012, 10031}  # something may have been done: placed, done, done in part, error, timeout, connection lost
USED = {"USDJPY": 120, "AUDJPY": 104, "GBPUSD": 99, "EURUSD": 68, "EURJPY": 19, "GBPJPY": 8, "AUDUSD": 5, "CHFJPY": 5, "NZDUSD": 4}  # trades of the map a year since 2021
COLUMNS = ["day", "place", "pair", "side", "why", "planned_start", "planned_end", "hope_bp", "stop_bp", "volume", "asked", "filled", "entered", "spread_in_bp", "left_at", "left_asked", "left", "spread_out_bp", "how", "result_bp", "risks", "money", "commission", "swap"]


class Clock:
    now, sleep = staticmethod(time.time), staticmethod(time.sleep)


def broker_clock(server):
    """How many seconds a broker's clock is ahead of UTC at any of its times, and the name of that clock. MetaTrader 5 gives the times of the broker's clock although its pages say UTC.
    The right one makes the weeks begin at 17:00 in New York, and it has to do so in four weeks of five: a holiday may move one of them."""
    opened, best = server[1:][np.diff(server) > 40 * 3600], (0.0, None)
    utc = lambda sec: pd.DatetimeIndex(pd.to_datetime(np.atleast_1d(sec), unit="s", utc=True))
    ahead = lambda sec, zone, hours: (utc(sec).tz_convert(zone).tz_localize(None) - utc(sec).tz_localize(None)).total_seconds().to_numpy().astype(np.int64) + hours * 3600
    for zone in CLOCKS:
        for hours in range(-12, 15):
            share = (utc(opened - ahead(opened, zone, hours)).tz_convert(NY).hour == 17).mean() if len(opened) else 0
            best = max(best, (share, (zone, hours)), key=lambda b: b[0])
    if best[0] < 0.8:
        raise RuntimeError(f"the broker's clock is not understood: at best {best[0]:.0%} of the {len(opened)} weeks begin at 17:00 in New York")
    return lambda sec: ahead(sec, *best[1]), "{} {:+d} hours".format(*best[1])


class Demo:
    def __init__(self, mt5, clock=Clock, send=False, plans=HERE / "plans", log=HERE / "flow_demo_trades.csv", state=HERE / "flow_demo_open.json", index=None):
        self.mt5, self.clock, self.send, self.plans, self.log, self.state = mt5, clock, send, Path(plans), Path(log), Path(state)
        self.index, self.magic, self.said, self.shares = index or self.yahoo, MAGIC, ("", 0.0), {}
        account, terminal = mt5.account_info(), mt5.terminal_info()
        if not account or not terminal:
            raise SystemExit(f"MetaTrader 5 has no account open: {mt5.last_error()}")
        if account.trade_mode != mt5.ACCOUNT_TRADE_MODE_DEMO:
            raise SystemExit("This is not a demo account. The program does not trade on it.")
        if send and (not terminal.trade_allowed or terminal.tradeapi_disabled or not account.trade_expert):
            raise SystemExit("MetaTrader 5 does not let programs trade: press the button 'Algo Trading' so that it is green, and start again. "
                             "If it is green: Tools > Options > Expert Advisors, and take the tick away from 'Disable automatic trading via the external Python API'.")
        self.account = self.mark(account)
        self.names = {pair: self.find(pair) for pair in sorted(set(LEGS.values()) | set(COST))}
        missing = [pair for pair in LEGS.values() if not self.names[pair]]
        if missing:
            raise SystemExit(f"The broker has no {', '.join(missing)}, and the map needs the seven dollar pairs")
        self.pairs = [pair for pair in COST if self.names[pair]]
        kept = json.loads(self.state.read_text()) if send and self.state.exists() else {}
        self.open = {int(k): t for k, t in kept["open"].items()} if kept.get("account") == self.account else {}

    def mark(self, account):
        """A number for the account that says nothing about it."""
        return zlib.crc32(f"{account.login} {account.server}".encode())

    def say(self, text):
        now = self.clock.now()
        if text == self.said[0] and now - self.said[1] < 60:
            return
        self.said, line = (text, now), f"{dt.datetime.fromtimestamp(now):%d/%m %H:%M:%S} {text}"
        print(line, flush=True)
        with self.log.with_suffix(".txt").open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    def today(self):
        return pd.Timestamp(dt.datetime.fromtimestamp(self.clock.now(), dt.timezone.utc).date())

    def yahoo(self, today):
        for _ in range(6):
            try:
                with tempfile.TemporaryDirectory() as fresh:
                    return closes(Path(fresh), "^GSPC", (today - pd.Timedelta(days=900)).date(), (today + pd.Timedelta(days=1)).date())
            except OSError as error:
                problem = error
                self.clock.sleep(5)
        raise problem

    def find(self, pair):
        """The broker's own name of a pair, EURUSD.r or EURUSDm for example."""
        names = [s.name for s in self.mt5.symbols_get(f"*{pair}*") or [] if s.trade_mode == self.mt5.SYMBOL_TRADE_MODE_FULL]
        if not names:
            return self.say(f"the broker has no {pair} that can be traded")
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
        """Every currency in dollars, from the broker's own five-minute candles. Any doubt about the clock, the quotes or the history is an error, and an error means no trades."""
        out, late, last, first = {}, [], max(days[-1], self.today()), int((days[0].timestamp() - ORIGIN) // 300)  # on a Sunday evening there are prices after the last weekday
        for c, pair in LEGS.items():
            server, price = self.candles(pair, days[0].timestamp())
            if not out:
                self.ahead, self.zone = broker_clock(server)
            quote = self.mt5.symbol_info_tick(self.names[pair])
            late.append(quote.time_msc / 1000 - self.ahead(quote.time)[0] - self.clock.now())
            if abs(late[-1]) > 900:
                raise RuntimeError(f"the last quote of {pair} is {late[-1]:+.0f} seconds from this computer's clock: the market is closed or a clock is wrong")
            out[c] = marks(server - self.ahead(server), price, last) * (-1 if pair.startswith("USD") else 1)
            if np.isfinite(out[c][first:]).sum() < LEAST_DAYS * 200:
                raise RuntimeError(f"{pair}: only {np.isfinite(out[c][first:]).sum()} candles of five minutes. Set 'Max bars in chart' to Unlimited in MetaTrader 5 and open the seven dollar pairs on M5")
        if not -10 < max(late) < 2:  # the newest quote of seven pairs is a few seconds old at most, and never from the future
            self.say(f"this computer's clock and the broker's are {max(late):+.0f} seconds apart: set the clock, the exits depend on it")
        return out

    def plan(self, today):
        file = self.plans / f"plan_{today:%Y-%m}.npz"
        if not file.exists():
            try:
                body = urllib.request.urlopen(PLANS + file.name, timeout=20).read()
                assert np.load(io.BytesIO(body))["month"] == f"{today:%Y-%m}", "this is not the plan of that month"
                file.write_bytes(body)
                self.say(f"new plan: {file.name}")
            except Exception as error:  # not there yet, or only a part of it arrived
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
        if today not in self.shares:  # asked once a day
            shares = pd.Series(self.index(today))
            shares = shares.set_axis(pd.DatetimeIndex(shares.index))
            shares = np.log(shares[shares.index < today])
            closed = holidays.financial_holidays("NYSE", years=range(today.year - 1, today.year + 1))
            if shares.index[-1] < next(d for d in days[-2::-1] if d.date() not in closed):
                raise RuntimeError(f"the last close of the S&P 500 is of {shares.index[-1]:%d/%m}, yesterday's is missing")
            self.shares = {today: shares}
        shares, money, plan = self.shares[today].reindex(days, method="ffill"), self.money(days), self.plan(today)
        x = causes(days, money, shares)
        assert list(x.columns) == list(plan["causes"]), "the plan was made with other causes"
        clock, path = path_of(place, days, money)
        guess, effect = np.full((len(days), path.shape[1] - 1, path.shape[2]), np.nan), plan[place].astype(float)
        guess[-1] = np.tensordot(x.to_numpy()[-1], effect, 1)
        t = choose(place, days, clock, path, x, guess, {today.year * 12 + today.month: effect}, self.pairs)
        return one_account(t[t["day"] == today])

    def tick(self, name):
        t = self.mt5.symbol_info_tick(name)
        return (t.bid, t.ask) if t else (np.nan, np.nan)

    def ours(self, name=None):
        """Our open positions, or None when the terminal does not answer: no answer never means that nothing is open."""
        found = self.mt5.positions_get(symbol=name) if name else self.mt5.positions_get()
        if found is None:
            return [] if self.mt5.positions_total() == 0 and self.mt5.last_error()[0] == self.mt5.RES_S_OK else None
        return [p for p in found if p.magic == self.magic]

    def traded(self, ticket):
        """What the broker's deals say of one position: all of them, and the volumes that went in and out. None when a deal turned it around or the terminal does not answer."""
        deals, mt5 = self.mt5.history_deals_get(position=ticket), self.mt5
        if deals is None or any(d.entry not in (mt5.DEAL_ENTRY_IN, mt5.DEAL_ENTRY_OUT, mt5.DEAL_ENTRY_OUT_BY) for d in deals):
            return None
        return deals, sum(d.volume for d in deals if d.entry == mt5.DEAL_ENTRY_IN), sum(d.volume for d in deals if d.entry != mt5.DEAL_ENTRY_IN)

    def may(self):
        """Asked before every single order: is the terminal there, and is it still the demo account of the start?"""
        account = self.mt5.account_info() or (self.mt5.initialize() and self.mt5.account_info())
        terminal = account and self.mt5.terminal_info()
        if not terminal or not terminal.connected:
            return self.say(f"MetaTrader 5 does not answer or has lost the broker: {self.mt5.last_error()}")
        if account.trade_mode != self.mt5.ACCOUNT_TRADE_MODE_DEMO or self.mark(account) != self.account:
            raise SystemExit("Another account has been opened in MetaTrader 5. The program sends nothing to it and stops.")
        return self.send

    def order(self, name, side, volume, comment, **more):
        """One market order: the answer, or None, and the prices of that moment."""
        mt5, (bid, ask) = self.mt5, self.tick(name)
        if not self.may():
            return None, bid, ask
        mode = mt5.symbol_info(name).filling_mode
        r = mt5.order_send({"action": mt5.TRADE_ACTION_DEAL, "symbol": name, "volume": volume, "type": mt5.ORDER_TYPE_BUY if side > 0 else mt5.ORDER_TYPE_SELL, "price": ask if side > 0 else bid,
                            "deviation": DEVIATION, "magic": self.magic, "comment": comment, "type_time": mt5.ORDER_TIME_GTC,
                            "type_filling": mt5.ORDER_FILLING_FOK if mode & 1 else mt5.ORDER_FILLING_IOC if mode & 2 else mt5.ORDER_FILLING_RETURN, **more})
        if r is None or r.retcode != mt5.TRADE_RETCODE_DONE:
            self.say(f"{name}: the answer to the order was {mt5.last_error() if r is None else (r.retcode, r.comment)}")
        return r, bid, ask

    def enter(self, trade):
        name, side = self.names[trade["pair"]], int(trade["side"])
        text = f"{trade['place']} {trade['pair']} {'buy' if side > 0 else 'sell'}, until {trade['until']}, because of: {trade['why']}"
        if (len(self.open) + 1) * RISK > MOST:
            return self.say(f"enough risk is open already: {text}")
        if self.send and self.fallen() >= FALL:
            return self.say(f"{self.fallen():.0f} stops have been lost since the best moment: the map may have stopped working. Nothing new is opened until somebody has looked at the log and put it away: {text}")
        if self.send and (self.ours(name) != [] or any("missing" in t for t in self.open.values())):
            self.say(f"an older position is still open or not cleared up, or the terminal does not answer. This waits: {text}")
            return "later"
        for _ in range(20):  # price, stop and size are fresh every time
            info, (bid, ask), stop_bp = self.mt5.symbol_info(name), self.tick(name), STOP * trade["swing"]
            price = ask if side > 0 else bid
            stop = round(float(price * np.exp(-side * stop_bp / 1e4)), info.digits)
            lost = -(self.mt5.order_calc_profit(self.mt5.ORDER_TYPE_BUY if side > 0 else self.mt5.ORDER_TYPE_SELL, name, 1.0, price, stop) or np.nan)
            volume = np.floor(self.mt5.account_info().equity * RISK / 100 / lost / info.volume_step) * info.volume_step
            volume = round(float(min(volume, info.volume_max)), 8)
            if not volume >= info.volume_min:
                return self.say(f"too small for the account, {volume} lots with a stop of {stop_bp:.0f} bp: {text}")
            if not self.send:
                return self.say(f"would trade {volume} lots with a stop of {stop_bp:.0f} bp: {text}")
            r, bid, ask = self.order(name, side, volume, f"map {trade['place']} {trade['until']}", sl=stop)
            if r is None or r.retcode not in AGAIN:
                break
            self.clock.sleep(0.5)
        found = []
        for _ in range(20 if r is None or r.retcode in MAYBE else 0):  # never sent a second time: an answer that got lost, or a part that was filled, shows here
            found = self.ours(name)
            if found:
                break
            self.clock.sleep(0.5)
        if not found:
            return self.say(f"not entered: {text}")
        p = found[-1]
        self.open[p.identifier] = trade | {"name": name, "volume": p.volume, "at_risk": lost * p.volume, "asked": ask if side > 0 else bid, "filled": p.price_open, "entered": self.clock.now(), "stop_bp": stop_bp, "spread_in_bp": np.log(ask / bid) * 1e4}
        self.keep()
        self.say(f"entered at {p.price_open} with {p.volume} lots and a stop of {stop_bp:.0f} bp: {text}")

    def fallen(self):
        """How many stops the log is under its best moment."""
        won = np.r_[0, pd.read_csv(self.log)["risks"].fillna(0).cumsum()] if self.log.exists() else np.zeros(1)
        return won.max() - won[-1]

    def keep(self):
        self.state.write_text(json.dumps({"account": self.account, "open": self.open}, default=float))

    def exits(self, everything=False):
        """Sends every exit that is due, one right after the other, and writes down what has gone. It is called again and again until nothing is due."""
        held = self.ours() if self.may() else None
        if held is None:
            return []
        held, now = {p.identifier: p for p in held}, self.clock.now()  # a ticket can change when the broker reopens a position, its identifier does not
        for p in held.values():
            if p.identifier not in self.open:  # ours, but nobody knows when it should end
                self.open[p.identifier] = {"name": p.symbol, "side": 1 if p.type == self.mt5.POSITION_TYPE_BUY else -1, "volume": p.volume, "filled": p.price_open, "stop_bp": np.nan, "leave_at": 0, "why": "found open"}
        due = [k for k, t in self.open.items() if everything or now >= t["leave_at"]]
        for ticket in [k for k in due if k in held and now >= self.open[k].get("next", 0)]:
            t, p, volume = self.open[ticket], held[ticket], held[ticket].volume
            if "tries" in t:  # an order has gone out before: the list may be older than what the broker has already done, or an order may still be on its way
                traded, coming = self.traded(ticket), self.mt5.orders_get(symbol=t["name"])
                unclear = traded is None or coming is None or any(o.magic == self.magic for o in coming)
                if unclear and now - t["sent"] < 10:  # after that an open position is the greater danger
                    continue
                volume = round(min(volume, traded[1] - traded[2]), 8) if traded and traded[1] else volume
                if volume <= 0:
                    continue
            r, t["bid"], t["ask"] = self.order(t["name"], -int(t["side"]), volume, "map out", position=p.ticket)
            t["tries"], t["sent"] = t.get("tries", 0) + 1, now
            t["next"] = now + (60 if t["tries"] > 40 else 2 if r is None or r.retcode in MAYBE else 0)
            if t["tries"] % 20 == 0:
                self.say(f"{t['name']} IS STILL OPEN after {t['tries']} orders, close it by hand (ticket {ticket})")
        if due:
            self.keep()
        rows = [self.write(ticket) for ticket in due if ticket not in held]
        return [row for row in rows if row]

    def write(self, ticket):
        """What became of one position that is not listed any more: one line in the log, when the broker's own deals have taken out all that went in. Until then it stays open here and nothing new begins."""
        t, mt5, traded = self.open[ticket], self.mt5, self.traded(ticket)
        if traded is None or traded[1] <= 0 or abs(traded[1] - traded[2]) > 1e-9:
            if self.clock.now() - t.setdefault("missing", self.clock.now()) > 120:
                self.say(f"{t['name']} is not listed any more, but its deals do not say that it is closed (position {ticket}). Nothing new is opened. Look in MetaTrader 5; when it is closed, delete {self.state.name} and start again")
            return None
        deals, out = traded[0], [d for d in traded[0] if d.entry != mt5.DEAL_ENTRY_IN]
        name, side, (bid, ask) = t["name"], int(t["side"]), (t["bid"], t["ask"]) if "bid" in t else self.tick(t["name"])
        price = sum(d.price * d.volume for d in out) / traded[2]
        how = {mt5.DEAL_REASON_SL: "stop", mt5.DEAL_REASON_SO: "margin"}.get(out[-1].reason, "clock" if "tries" in t else "hand")
        ahead = round((mt5.symbol_info_tick(name).time - self.clock.now()) / 1800) * 1800
        result = side * np.log(price / t["filled"]) * 1e4
        sums = {k: sum(getattr(d, k) for d in deals) for k in ("profit", "commission", "swap")}
        sums["commission"] += sum(getattr(d, "fee", 0) for d in deals)
        risks = sum(sums.values()) / t["at_risk"] if t.get("at_risk") else np.nan  # after commission, like the research
        row = {**{k: t.get(k) for k in COLUMNS}, "left_at": out[-1].time_msc / 1000 - ahead, "left_asked": bid if side > 0 else ask, "left": price, "spread_out_bp": np.log(ask / bid) * 1e4, "how": how,
               "result_bp": result, "risks": risks, "money": sums["profit"], "commission": sums["commission"], "swap": sums["swap"]}
        new = not self.log.exists()
        with self.log.open("a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, COLUMNS)
            if new:
                w.writeheader()
            w.writerow(row)
        del self.open[ticket]
        self.keep()
        self.say(f"left {name} at {price} by {how}: {result:+.1f} bp, {risks:+.2f} of the risk after commission, money {sum(sums.values()):+.2f}")
        return row

    def test(self):
        """Takes every step of a trading day once, with one order of the usual size that is closed again, and compares the broker's costs with those of the research."""
        account, terminal, place, today = self.mt5.account_info(), self.mt5.terminal_info(), self.coming(self.clock.now())[1], self.today()
        self.say(f"demo account at {account.company} with {account.equity:.0f} {account.currency}, leverage 1:{account.leverage}, {terminal.ping_last / 1000:.0f} ms to the broker, at most {terminal.maxbars} candles in a chart")
        if self.mt5.positions_get(symbol=self.names["EURUSD"]):
            raise SystemExit("NOT READY: a position in EURUSD is open. Try again when there is none.")
        self.say("closes, plan and old candles, the first time this takes a few minutes")
        try:
            self.say(f"{place} of {today:%d/%m}: {len(self.decide(place, today))} trades. The broker's clock is {self.zone}")
        except Exception as error:
            raise SystemExit(f"NOT READY: {type(error).__name__}: {error}")
        self.magic, self.open, self.state, self.log = MAGIC + 1, {}, self.state.with_name("flow_demo_test.json"), self.log.with_name("flow_demo_test.csv")  # the other window does not see this order
        self.enter({"place": "test", "pair": "EURUSD", "side": 1, "swing": 10.0, "why": "a test", "until": "now", "day": f"{today:%Y-%m-%d}", "leave_at": self.clock.now() + 3})
        row = []
        for _ in range(60 if self.open else 0):
            self.clock.sleep(0.5)
            row = self.exits()
            if row:
                break
        if not row:
            raise SystemExit("NOT READY: the order did not go in or did not come out, see the lines above and the positions in MetaTrader 5")
        self.state.unlink()
        more = 0.0
        for pair in self.pairs:
            bid, ask = self.tick(self.names[pair])
            worth = self.mt5.order_calc_profit(self.mt5.ORDER_TYPE_BUY, self.names[pair], 1.0, ask, ask * 1.0001)  # one basis point of one lot, in the money of the account
            spread, fee = np.log(ask / bid) * 1e4, -row[0]["commission"] / row[0]["volume"] / worth
            more += USED[pair] * (spread + fee - COST[pair]) / sum(USED[p] for p in self.pairs)
            self.say(f"   {pair}: spread {spread:.2f} + commission {fee:.2f} = {spread + fee:.2f} basis points, the research counts {COST[pair]:.2f}")
        self.say("READY: closes, plan, candles, order, stop, exit and log work")
        self.say(f"COSTS at this moment: {more:+.2f} basis points a trade against the research, " + ("this broker fits" if more <= 0.5 else "this broker is dear" if more <= 1 else "this broker is TOO DEAR for the map"))

    def coming(self, now):
        """When the next place opens: (moment of the decision, place, day)."""
        found = []
        for add in range(5):
            day = self.today() + pd.Timedelta(days=add)
            if day.dayofweek < 5:
                for place, (zone, start, _) in PLACES.items():
                    found.append((day.tz_localize(zone).timestamp() + start * 60 - BEFORE, place, day))
        return min(f for f in found if f[0] > now)

    def attempt(self, what, *given):
        """A day without trades is better than a wrong one, and open positions must still be closed on time: nothing but another account ends the program."""
        try:
            return what(*given)
        except Exception as error:
            self.say(f"{what.__name__}: {type(error).__name__}: {error}")

    def run(self, until=np.inf):
        """Exits, entries and decisions in the order of the clock. An exit never waits for anything else."""
        waiting = []  # (moment, trade)
        self.say("fetching old candles, the first time this takes a few minutes")
        candles = self.attempt(self.money, pd.bdate_range(end=self.today(), periods=LEAST_DAYS + 20))  # only tells: everything is asked again before every decision
        if candles:
            self.say(f"the broker's clock is {self.zone}, candles of five minutes: " + ", ".join(f"{LEGS[c]} {np.isfinite(p).sum()}" for c, p in candles.items()))
        when, place, day = self.coming(self.clock.now())
        self.say(f"{'trading on the demo account' if self.send else 'only watching'}; next: {place} at {dt.datetime.fromtimestamp(when + BEFORE):%d/%m %H:%M}")
        while self.clock.now() < until:
            stop = (HERE / "STOP").exists()
            if self.send:
                self.attempt(self.exits, stop)
            if stop and (not self.send or self.ours() == [] and not self.open):
                return self.say("STOP found: everything is closed")
            now = self.clock.now()
            due, waiting = sorted((w for w in waiting if w[0] <= now), key=lambda w: w[0]), [w for w in waiting if w[0] > now]
            for moment, trade in due:
                if stop or now - moment > 120:
                    self.say(f"not entered, two minutes are over: {trade['place']} {trade['pair']}")
                elif self.attempt(self.enter, trade) == "later":
                    waiting.append((moment, trade))
            if now >= when:
                chosen = self.attempt(self.decide, place, day)
                if chosen is not None:
                    self.say(f"{place} {day:%d/%m}: {len(chosen)} trades")
                    opened = day.tz_localize(PLACES[place][0]).timestamp()
                    for t in chosen.to_dict("records"):
                        out = opened + t["end"] * 60 + (120 if place == "London" and t["end"] == FIX else 1)
                        t |= {"day": f"{day:%Y-%m-%d}", "leave_at": out, "until": f"{dt.datetime.fromtimestamp(out):%H:%M}", "planned_start": opened + t["start"] * 60, "planned_end": out, "hope_bp": t["hope"]}
                        waiting.append((opened + t["start"] * 60 + 1, t))
                when, place, day = self.coming(max(self.clock.now(), when))
            pause = min([when] + [w[0] for w in waiting] + [t["leave_at"] for t in self.open.values()]) - self.clock.now()
            self.clock.sleep(min(pause, 5) if pause > 0 and not stop else 0.3)


if __name__ == "__main__":
    import MetaTrader5

    if sys.platform == "win32":
        import ctypes

        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)  # the computer does not fall asleep while this runs
    if not MetaTrader5.initialize():
        raise SystemExit(f"MetaTrader 5 did not answer: {MetaTrader5.last_error()}")
    try:
        demo = Demo(MetaTrader5, send="--demo" in sys.argv or "--test" in sys.argv)
        demo.test() if "--test" in sys.argv else demo.run()
    finally:
        MetaTrader5.shutdown()
