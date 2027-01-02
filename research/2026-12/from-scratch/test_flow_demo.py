"""Tries flow_demo.py on a pretend MetaTrader 5: prices that wander by chance, a broker's clock, and the faults of a real terminal. Nothing here is market data.

python3 test_flow_demo.py          or with pytest"""
import datetime as dt
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace as N

import numpy as np
import pandas as pd

import flow_demo
from flow_core import COST, LEGS
from flow_demo import MAGIC, NY, Demo, broker_clock

DAY, BASE = "2027-01-12", {"EURUSD": 1.1, "GBPUSD": 1.3, "AUDUSD": 0.65, "NZDUSD": 0.6, "USDJPY": 150.0, "USDCHF": 0.9, "USDCAD": 1.4, "EURJPY": 165.0, "GBPJPY": 195.0, "AUDJPY": 97.5, "CHFJPY": 167.0}
ts = lambda text: pd.Timestamp(text, tz="UTC").timestamp()


class Clock:
    def __init__(self, start):
        self.t = ts(start)

    def now(self):
        return self.t

    def sleep(self, seconds):
        self.t += seconds


class Terminal:
    TIMEFRAME_M5, TRADE_ACTION_DEAL, ORDER_TYPE_BUY, ORDER_TYPE_SELL, POSITION_TYPE_BUY, ORDER_TIME_GTC, RES_S_OK = 5, 1, 0, 1, 0, 0, 1
    ORDER_FILLING_FOK, ORDER_FILLING_IOC, ORDER_FILLING_RETURN, TRADE_RETCODE_DONE, ACCOUNT_TRADE_MODE_DEMO, SYMBOL_TRADE_MODE_FULL = 0, 1, 2, 10009, 0, 4
    DEAL_ENTRY_IN, DEAL_ENTRY_OUT, DEAL_ENTRY_OUT_BY, DEAL_REASON_SL, DEAL_REASON_SO = 0, 1, 3, 4, 6

    def __init__(self, clock, zone="America/New_York", hours=7, opens=17, late=None):
        self.clock, self.zone, self.hours, self.sent, self.held, self.deals, self.answers = clock, zone, hours, [], {}, [], []
        self.login, self.mode, self.connected, self.mute, self.error, self.quiet, self.ticket = 7, 0, True, False, (1, "Success"), set(), 100
        self.spread, self.old, self.until, self.history, self.coming = 2e-5, (), 0.0, lambda deals: deals, ()  # an old list of positions until some moment, what the history shows, orders on their way
        t = np.arange(ts("2025-09-01"), ts("2027-02-01"), 300).astype(np.int64)
        ny = pd.DatetimeIndex(pd.to_datetime(t, unit="s", utc=True)).tz_convert(NY)
        first, last = ny.hour + 24 * ((ny.dayofweek + 1) % 7), opens
        there = (first >= last) & (first < 17 + 24 * 5)
        if late:  # one week that begins some hours after the others
            there &= ~((t >= ts(late[0])) & (t < ts(late[0]) + late[1] * 3600))
        self.t, rng = t[there], np.random.default_rng(3)
        self.wander = {pair: np.exp(np.cumsum(rng.normal(0, 2e-4, len(self.t)))) for pair in LEGS.values()}

    def server(self, sec):
        at = pd.DatetimeIndex(pd.to_datetime(np.atleast_1d(sec), unit="s", utc=True))
        return np.atleast_1d(sec) + (at.tz_convert(self.zone).tz_localize(None) - at.tz_localize(None)).total_seconds().to_numpy() + self.hours * 3600

    def initialize(self):
        return True

    def last_error(self):
        return self.error

    def account_info(self):
        return N(trade_mode=self.mode, login=self.login, server="pretend", company="Pretend", equity=10_000.0, currency="EUR", leverage=30, trade_expert=True)

    def terminal_info(self):
        return N(trade_allowed=True, tradeapi_disabled=False, connected=self.connected, ping_last=20_000, maxbars=100_000)

    def symbols_get(self, group):
        return [N(name=group.strip("*") + ".x", trade_mode=4)]

    def symbol_select(self, name, on):
        return True

    def symbol_info(self, name):
        return N(digits=3 if "JPY" in name else 5, volume_step=0.01, volume_min=0.01, volume_max=50.0, filling_mode=2)

    def symbol_info_tick(self, name):
        last = min(self.clock.t, self.t[self.t.searchsorted(self.clock.t) - 1] + 299) - (3600 if name[:6] in self.quiet else 0)
        return N(bid=BASE[name[:6]], ask=BASE[name[:6]] * (1 + self.spread), time=int(self.server(last)[0]), time_msc=int(self.server(last)[0] * 1000))

    def copy_rates_from_pos(self, name, frame, start, count):
        k = np.arange(len(self.t))[self.t <= self.clock.t][-count:]
        out = np.zeros(len(k), [("time", "i8"), ("open", "f8")])
        out["time"], out["open"] = self.server(self.t[k]), BASE[name[:6]] * self.wander[name[:6]][k]
        return out

    def order_calc_profit(self, way, name, volume, a, b):
        return (b - a) / a * 1e5 * volume * (1 if way == 0 else -1)

    def order_send(self, asked):
        """What the next answer is: (code, share of the volume that is really traded). None as a code is an answer that got lost."""
        self.sent.append(asked | {"login": self.login, "at": self.clock.t})
        code, share = self.answers.pop(0) if self.answers else (10009, 1.0)
        volume, price = round(asked["volume"] * share, 2), asked["price"]
        if volume and "position" in asked:
            p = self.held.get(asked["position"])
            if not p or volume > p.volume:
                return N(retcode=10036, comment="closed", price=price, order=0)
            p.volume = round(p.volume - volume, 2)
            self.deal(p.ticket, 1, price, volume, 3)
            if p.volume <= 0:
                del self.held[p.ticket]
        elif volume:
            self.ticket += 1
            self.held[self.ticket] = N(ticket=self.ticket, identifier=self.ticket, symbol=asked["symbol"], type=asked["type"], volume=volume, price_open=price, magic=asked["magic"])
            self.deal(self.ticket, 0, price, volume, 3)
        return None if code is None else N(retcode=code, comment="", price=price, order=self.ticket)

    def deal(self, ticket, entry, price, volume, reason):
        self.deals.append(N(position=ticket, entry=entry, price=price, volume=volume, time_msc=int(self.server(self.clock.t)[0] * 1000), profit=0.0, commission=-3.0 * volume, swap=0.0, fee=0.0, reason=reason))

    def positions_get(self, symbol=None):
        self.error = (-10004, "No IPC connection") if self.mute else (1, "Success")
        listed = self.old if self.clock.t < self.until else self.held.values()
        return None if self.mute else tuple(N(**p.__dict__) for p in listed if symbol in (None, p.symbol))

    def positions_total(self):
        return None if self.mute else len(self.held)

    def orders_get(self, symbol):
        return self.coming

    def freeze(self, seconds):
        """From now on the list of positions is an old one."""
        self.old, self.until = [N(**p.__dict__) for p in self.held.values()], self.clock.t + seconds

    def history_deals_get(self, position):
        return self.history(tuple(d for d in self.deals if d.position == position))


def index(today):
    days = pd.bdate_range("2024-06-03", today)
    return dict(zip(days.date, 5000 * np.exp(np.cumsum(np.random.default_rng(5).normal(0, 0.01, len(days))))))


def make(start=f"{DAY} 15:00", send=True, folder=None, **clock):
    folder, c = Path(folder or tempfile.mkdtemp()), Clock(start)
    mt5 = Terminal(c, **clock)
    return mt5, c, lambda send=send: Demo(mt5, c, send, flow_demo.HERE / "plans", folder / "t.csv", folder / "o.json", index), folder


def trade(c, minutes=30, pair="EURUSD", side=1):
    return {"place": "London", "pair": pair, "side": side, "swing": 10.0, "why": "a test", "until": "later", "day": DAY, "leave_at": c.t + minutes * 60}


def rows(folder):
    return pd.read_csv(folder / "t.csv") if (folder / "t.csv").exists() else pd.DataFrame()


def until_closed(d, c, rounds=2000):
    for _ in range(rounds):
        d.exits()
        if not d.open:
            return
        c.sleep(0.3)


def test_an_order_goes_in_once_and_out_once():
    mt5, c, demo, folder = make()
    d = demo()
    d.enter(trade(c))
    assert len(mt5.held) == 1 and len(d.open) == 1 and mt5.sent[0]["sl"] < BASE["EURUSD"]
    assert not d.exits() and len(mt5.sent) == 1  # not yet
    c.sleep(1800)
    until_closed(d, c)
    assert not mt5.held and len(mt5.sent) == 2 and rows(folder)["how"].tolist() == ["clock"]


def test_only_watching_never_sends():
    mt5, c, demo, folder = make()
    demo().enter(trade(c, 0))
    before, state = len(mt5.sent), (folder / "o.json").read_text()
    d = demo(send=False)
    d.enter(trade(c, pair="USDJPY"))
    d.run(c.t + 3600)
    assert len(mt5.sent) == before and len(mt5.held) == 1 and (folder / "o.json").read_text() == state and d.order("EURUSD.x", 1, 0.1, "no")[0] is None


def test_a_real_or_another_account_gets_nothing():
    mt5, c, demo, folder = make()
    mt5.mode = 2
    try:
        demo()
        raise AssertionError("a real account was accepted")
    except SystemExit:
        mt5.mode = 0
    for change in ({"mode": 2}, {"login": 8}):
        d = demo()
        d.enter(trade(c, 0))
        ticket, before, held = max(d.open), len(mt5.sent), mt5.held
        mt5.__dict__.update(change, held={})
        try:
            d.run(c.t + 600)
            raise AssertionError("it went on with another account")
        except SystemExit:
            assert len(mt5.sent) == before and str(ticket) in json.loads((folder / "o.json").read_text())["open"] and rows(folder).empty
        mt5.__dict__.update(mode=0, login=7, held=held)
        until_closed(demo(), c)
        (folder / "t.csv").unlink()


def test_no_answer_is_not_a_closed_position():
    mt5, c, demo, folder = make()
    d = demo()
    mt5.mute = True
    assert d.enter(trade(c, 0)) == "later" and not mt5.sent  # nor is it a free place for a new one
    mt5.mute = False
    d.enter(trade(c, 0))
    mt5.mute = True
    until_closed(d, c, 50)
    assert len(d.open) == 1 and rows(folder).empty and len(mt5.sent) == 1
    d.enter(trade(c, pair="USDJPY"))
    assert len(mt5.sent) == 1  # nor does it open anything while it cannot see
    mt5.mute = False
    until_closed(d, c)
    assert not mt5.held and len(rows(folder)) == 1


def test_closed_is_what_the_deals_say():
    entry_only, part = lambda deals: tuple(d for d in deals if not d.entry), lambda deals: tuple(d for d in deals if not d.entry) + (N(**{**deals[0].__dict__, "entry": 1, "volume": 0.4 * deals[0].volume}),)
    for shown in (lambda deals: None, lambda deals: (), entry_only, part):
        mt5, c, demo, folder = make()
        d = demo()
        d.enter(trade(c, 0))
        mt5.deal(max(mt5.held), 1, 1.09, mt5.held.pop(max(mt5.held)).volume, 4)
        true, mt5.history = mt5.history, shown
        until_closed(d, c, 3000)  # fifteen minutes
        d.enter(trade(c, pair="USDJPY"))
        assert len(d.open) == 1 and rows(folder).empty and len(mt5.sent) == 1  # it stays, and nothing new begins
        mt5.history = true
        until_closed(d, c)
        d.enter(trade(c, pair="USDJPY"))
        assert rows(folder)["how"].tolist() == ["stop"] and len(mt5.sent) == 2


def test_a_terminal_that_does_not_know_its_positions_yet():
    mt5, c, demo, folder = make()
    d = demo()
    d.enter(trade(c, 0))
    held, mt5.held = mt5.held, {}
    until_closed(d, c, 1000)
    assert len(d.open) == 1 and rows(folder).empty
    mt5.held = held
    until_closed(d, c)
    assert not mt5.held and rows(folder)["how"].tolist() == ["clock"]


def test_an_old_list_of_positions_sends_no_second_exit():
    for answer in ((None, 1.0), (10008, 1.0), (10012, 1.0), (10009, 1.0)):
        mt5, c, demo, folder = make()
        d = demo()
        d.enter(trade(c, 0))
        mt5.answers = [answer]
        mt5.freeze(30)
        until_closed(d, c)
        assert not mt5.held and len(mt5.sent) == 2 and rows(folder)["how"].tolist() == ["clock"], answer
    for coming, waits in ((MAGIC, 10), (5, 2)):  # an order of ours that is still on its way is waited for, somebody else's is not
        mt5, c, demo, folder = make()
        d = demo()
        d.enter(trade(c, 0))
        mt5.answers, mt5.coming, begin = [(10008, 0.0)], (N(magic=coming),), c.t
        until_closed(d, c)
        assert len(mt5.sent) == 3 and not mt5.held and waits <= mt5.sent[-1]["at"] - begin < waits + 1


def test_an_exit_does_not_wait_forever_for_a_history_that_never_comes():
    mt5, c, demo, folder = make()
    d = demo()
    d.enter(trade(c, 0))
    mt5.answers, true, mt5.history = [(10018, 0)], mt5.history, lambda deals: None
    begin = c.t
    until_closed(d, c, 60)
    assert not mt5.held and 10 <= mt5.sent[-1]["at"] - begin < 12 and rows(folder).empty
    mt5.history = true
    until_closed(d, c)
    assert len(rows(folder)) == 1 and len(mt5.sent) == 3


def test_unclear_answers_are_never_sent_again():
    for code, share in ((10008, 1.0), (None, 1.0), (10012, 1.0), (10010, 0.4), (10012, 0.0)):
        mt5, c, demo, folder = make()
        d = demo()
        mt5.answers = [(code, share)]
        d.enter(trade(c, 0))
        assert len(mt5.sent) == 1 and len(mt5.held) == (share > 0) == len(d.open)
        if share:
            assert d.open[max(d.open)]["volume"] == mt5.held[max(mt5.held)].volume
            mt5.answers = [(10010, 0.5)]
            until_closed(d, c)
            assert not mt5.held and len(rows(folder)) == 1 and sum(x.volume for x in mt5.deals if x.entry) == sum(x.volume for x in mt5.deals if not x.entry)


def test_refusals():
    mt5, c, demo, folder = make()
    d = demo()
    mt5.answers = [(10004, 0), (10021, 0), (10009, 1.0)]
    d.enter(trade(c, 0))
    assert len(mt5.sent) == 3 and len(mt5.held) == 1
    mt5.answers = [(10018, 0)] * 30  # the market does not take it back for a while
    until_closed(d, c)
    assert not mt5.held and len(mt5.sent) == 3 + 31 and len(rows(folder)) == 1
    mt5.answers = [(10019, 0)]
    d.enter(trade(c))
    assert len(mt5.sent) == 35 and not d.open  # no money: asked once


def test_a_stop_and_a_forgotten_position():
    mt5, c, demo, folder = make()
    d = demo()
    d.enter(trade(c))
    ticket = max(mt5.held)
    c.sleep(600)
    mt5.deal(ticket, 1, 1.09, mt5.held.pop(ticket).volume, 4)
    c.sleep(1300)
    until_closed(d, c)
    out = rows(folder)
    assert out["how"].tolist() == ["stop"] and abs(out["left_at"][0] - out["entered"][0] - 600) < 1
    assert abs(out["risks"][0] - (out["money"][0] + out["commission"][0]) / 50) < 0.005  # half a percent of ten thousand is at risk
    mt5.order_send({"symbol": "USDJPY.x", "volume": 0.2, "type": 1, "price": 150.0, "magic": MAGIC})
    mt5.order_send({"symbol": "GBPUSD.x", "volume": 0.2, "type": 1, "price": 1.3, "magic": 5})  # somebody else's
    until_closed(demo(), c, 3)
    assert [p.magic for p in mt5.held.values()] == [5]


def test_the_stop_file_waits_until_all_is_closed():
    mt5, c, demo, folder = make()
    d, flow_demo.HERE = demo(), folder
    try:
        d.plans = Path(__file__).parent / "plans"
        d.enter(trade(c, 600))
        (folder / "STOP").touch()
        mt5.answers = [(10018, 0)] * 10
        begin = c.t
        d.run(c.t + 3600)
        assert not mt5.held and c.t - begin < 60 and len(mt5.sent) == 12
    finally:
        flow_demo.HERE = Path(__file__).resolve().parent


def test_the_brake():
    mt5, c, demo, folder = make()
    for lost, orders in ((14, 1), (15, 1)):  # the second one is not entered any more
        pd.DataFrame({"risks": [3.0] + [-1.0] * lost}).to_csv(folder / "t.csv", index=False)
        d = demo()
        d.enter(trade(c, 0))
        assert len([x for x in mt5.sent if "position" not in x]) == orders
        (folder / "t.csv").unlink()
        until_closed(d, c)


def test_the_clock_of_the_broker():
    for zone, hours, name in (("America/New_York", 7, "America/New_York +7"), ("Europe/Athens", 0, "Europe/Athens +0"), ("UTC", 0, "UTC +0"), ("UTC", 3, "UTC +3")):
        for late in (None, ("2025-12-28 22:00", 1), ("2026-12-27 22:00", 3)):  # a holiday week that begins late moves nothing
            mt5, c, demo, _ = make(zone=zone, hours=hours, late=late)
            server = mt5.copy_rates_from_pos("EURUSD.x", 5, 0, 95_000)["time"]
            ahead, told = broker_clock(server)
            assert told.startswith(name) and np.array_equal(server - ahead(server), mt5.t[mt5.t <= c.t][-95_000:]), (zone, hours, late, told)
    mt5, c, demo, _ = make(opens=18)
    assert demo().attempt(demo().money, pd.bdate_range(end=DAY, periods=320)) is None  # a clock that is not understood is no clock


def test_doubt_means_no_trades():
    days = pd.bdate_range(end=DAY, periods=320)
    for spoil in (lambda m, c: m.quiet.add("USDCAD"), lambda m, c: setattr(m, "t", m.t[-9000:]), lambda m, c: c.sleep(-1200)):
        mt5, c, demo, _ = make()
        d = demo()
        assert d.money(days)
        if spoil(mt5, c) is None:
            pass
        last = mt5.symbol_info_tick
        if c.t < ts(f"{DAY} 15:00"):  # this computer's clock is twenty minutes slow
            mt5.symbol_info_tick = lambda name: N(**{**last(name).__dict__, "time": last(name).time + 1200, "time_msc": last(name).time_msc + 1_200_000})
        assert d.attempt(d.money, days) is None


def test_a_computer_whose_clock_is_a_little_wrong():
    for wrong, told in ((0, False), (4, True), (-20, True)):
        mt5, c, demo, folder = make()
        true = mt5.symbol_info_tick
        mt5.symbol_info_tick = lambda name: N(**{**true(name).__dict__, "time": true(name).time + wrong, "time_msc": true(name).time_msc + 1000 * wrong})
        d = demo()
        d.money(pd.bdate_range(end=DAY, periods=320))
        assert (folder / "t.txt").exists() == told


def test_closes_and_plans():
    mt5, c, demo, folder = make()
    d, asked, plans = demo(), [], folder / "plans"
    d.index = lambda today: asked.append(today) or index(today)
    d.decide("London", pd.Timestamp(DAY)), d.decide("Frankfurt", pd.Timestamp(DAY))
    assert len(asked) == 1  # once a day
    d.shares, d.index = {}, lambda today: {k: v for k, v in index(today).items() if k < dt.date(2027, 1, 11)}
    assert d.attempt(d.decide, "London", pd.Timestamp(DAY)) is None and "yesterday's is missing" in (folder / "t.txt").read_text()
    plans.mkdir()
    old = (flow_demo.HERE / "plans" / "plan_2026-12.npz").read_bytes()
    (plans / "plan_2026-12.npz").write_bytes(old)
    true, d.plans = flow_demo.urllib.request.urlopen, plans
    try:
        for body in (old[:5000], old):  # half a file, and the file of another month
            flow_demo.urllib.request.urlopen = lambda url, timeout: N(read=lambda: body)
            assert d.plan(pd.Timestamp(DAY))["month"] == "2026-12" and not (plans / "plan_2027-01.npz").exists()
        flow_demo.urllib.request.urlopen = lambda url, timeout: N(read=(flow_demo.HERE / "plans" / "plan_2027-01.npz").read_bytes)
        assert d.plan(pd.Timestamp(DAY))["month"] == "2027-01" and (plans / "plan_2027-01.npz").exists()
    finally:
        flow_demo.urllib.request.urlopen = true


def test_a_day_from_begin_to_end():
    day = "2027-01-29"  # the last open day of a month, when the map has something to do at any prices
    mt5, c, demo, folder = make("2027-01-28 23:50")
    d, chosen = demo(), []
    decide = d.decide
    d.decide = lambda place, today: chosen.append(decide(place, today)) or chosen[-1]
    d.run(ts(f"{day} 18:30"))
    out, plan = rows(folder), pd.concat(chosen)
    assert len(chosen) == 3 and len(plan) >= 3 and not mt5.held and len(mt5.sent) == 2 * len(plan) == 2 * len(out)
    begin = plan["place"].map({"Tokyo": -9 * 3600, "Frankfurt": 0, "London": 0}) + ts(day)
    assert np.allclose(np.sort(out["left_at"]), np.sort(begin + plan["end"] * 60 + np.where((plan["place"] == "London") & (plan["end"] == 960), 120, 1)), rtol=0, atol=0.4)
    assert np.allclose(np.sort(out["entered"]), np.sort(begin + plan["start"] * 60 + 1), rtol=0, atol=0.4)


def test_an_entry_waits_two_minutes_for_an_older_position():
    for gone, entered in ((60, True), (200, False)):
        mt5, c, demo, folder = make("2027-01-29 14:50")
        d = demo()
        plan = d.decide("London", pd.Timestamp("2027-01-29")).iloc[:1]
        begin = ts("2027-01-29") + plan["start"].iloc[0] * 60 + 1
        d.decide = lambda place, today: plan
        d.enter(trade(c, 1, pair="CHFJPY"))
        old = max(mt5.held)
        c.sleep(61)
        mt5.deal(old, 1, 167.0, mt5.held.pop(old).volume, 4)
        mt5.history = lambda deals: deals if c.t > begin + gone or not deals or deals[0].position != old else deals[:1]  # its last deal shows up late
        d.run(begin + 400)
        first = [x for x in mt5.sent[1:] if "position" not in x]
        assert len(first) == entered and (not entered or gone <= first[0]["at"] - begin < gone + 6), (gone, first)


def test_a_sunday_evening():
    mt5, c, demo, folder = make("2027-01-17 22:30")
    demo().run(ts("2027-01-18 08:00"))
    told = (folder / "t.txt").read_text()
    assert not mt5.held and "candles of five minutes: EURUSD" in told and "Tokyo 18/01:" in told and "Error" not in told


def test_the_test():
    mt5, c, demo, folder = make()
    demo().test()
    assert not mt5.held and "READY" in (folder / "flow_demo_test.txt").read_text() and rows(folder).empty and len(mt5.sent) == 2
    assert "this broker fits" in (folder / "flow_demo_test.txt").read_text()
    mt5.spread = 2.5e-4
    demo().test()
    assert "TOO DEAR" in (folder / "flow_demo_test.txt").read_text() and len(mt5.sent) == 4
    mt5.connected = False
    try:
        demo().test()
        raise AssertionError("ready without a broker")
    except SystemExit:
        assert len(mt5.sent) == 4


if __name__ == "__main__":
    for name, what in [(k, v) for k, v in globals().items() if k.startswith("test_")]:
        what()
        print(f"   {name[5:].replace('_', ' ')}: ok", flush=True)
    assert set(COST) <= set(BASE)
