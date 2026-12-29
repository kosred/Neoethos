"""The trades of our bucket counted by Backtrader, with its own orders, fills and account. python3 backtrader_count.py <../bucket/ledger.csv> <m1 npz> <stop> <target> [first year] [last year]"""
import sys
import warnings

import numpy as np
import pandas as pd

from common import COST, PIP, entries, follow, minutes

warnings.filterwarnings("ignore")
import backtrader as bt  # noqa: E402


class Bucket(bt.Strategy):
    params = dict(plan=(), stop=10.0, goal=20.0, night=frozenset())

    def __init__(self):
        self.todo, self.children, self.done = list(self.p.plan), [], []

    def next_open(self):
        now = clock(self.data.datetime[0])
        if now in self.p.night:
            if self.position:
                for order in self.children:
                    self.cancel(order)
                self.close()
            return
        while self.todo and self.todo[0][0] <= now - 300_000:
            self.todo.pop(0)
        if self.todo and self.todo[0][0] <= now:
            _, side = self.todo.pop(0)
            if self.position:
                return
            price, into, out = self.data.open[0], *((self.buy, self.sell) if side > 0 else (self.sell, self.buy))
            entry = into(size=10_000, exectype=bt.Order.Market, transmit=False)
            self.children = [out(size=10_000, exectype=bt.Order.Stop, price=price - side * self.p.stop * PIP, parent=entry, transmit=False),
                             out(size=10_000, exectype=bt.Order.Limit, price=price + side * self.p.goal * PIP, parent=entry, transmit=True)]

    def notify_trade(self, trade):
        if trade.isclosed:
            self.done.append((clock(trade.dtopen), 1 if trade.long else -1, trade.pnl, trade.pnlcomm, clock(trade.dtclose)))


def clock(number):
    """Milliseconds from the day numbers of Backtrader."""
    return int(round((number - 719_163) * 1440)) * 60_000


def main(ledger, source, stop, goal, first="2016", last="2024"):
    stop, goal = float(stop), float(goal)
    at, side = entries(ledger)
    ms, O, H, L, C = minutes(source)
    london = pd.to_datetime(ms, unit="ms", utc=True).tz_convert("Europe/London")
    keep = (london.year >= int(first)) & (london.year <= int(last)) & (london.hour >= 6) & (london.hour < 22) & np.isin(ms // 86_400_000, at // 86_400_000)
    ms, O, H, L, C, night = ms[keep], O[keep], H[keep], L[keep], C[keep], ((london.hour >= 21) | (london.hour < 7))[keep]
    closing, ours, free = ms[night], [], -1
    for t, s in zip(at, side):
        i = np.searchsorted(ms, t)
        if i < len(ms) and ms[i] - t < 300_000 and i > free:
            pips, free = follow(ms, O, H, L, i, s, 0, stop, goal, closing[np.searchsorted(closing, t)])
            ours.append((ms[i], s, pips, ms[free]))
    ours = pd.DataFrame(ours, columns=["entry", "side", "pips", "exit"])
    engine = bt.Cerebro(stdstats=False, cheat_on_open=True)
    engine.broker.setcash(100_000)
    engine.broker.setcommission(commission=COST / 2 * PIP, margin=1.0, mult=1.0, stocklike=False, commtype=bt.CommInfoBase.COMM_FIXED)
    engine.adddata(bt.feeds.PandasData(dataname=pd.DataFrame({"open": O, "high": H, "low": L, "close": C}, index=pd.to_datetime(ms, unit="ms")), volume=None, openinterest=None))
    engine.addstrategy(Bucket, plan=tuple(zip(at.tolist(), side.tolist())), stop=stop, goal=goal, night=frozenset(closing.tolist()))
    theirs = pd.DataFrame(engine.run()[0].done, columns=["entry", "side", "pips", "net", "exit"])
    print(f"EURUSD {first} to {last}, stop {stop:.0f}, target {goal:.0f}, {len(ms):,} minutes")
    for name, t, net in (("our counting", ours, ours["pips"].sum() - COST * len(ours)), ("Backtrader", theirs, theirs["net"].sum())):
        print(f"   {name:13s} {len(t):,} trades, above 0 {(t['pips'] > 0).sum():,} ({(t['pips'] > 0).mean():.2%}), {t['pips'].sum():+,.0f} pips before costs, {net:+,.0f} after")
    whole = ours.merge(theirs, on=["entry", "side"], how="outer", suffixes=("", " theirs"), indicator=True)
    both = whole[whole["_merge"] == "both"]
    price, k, out = (np.searchsorted(ms, both[c]) for c in ("entry", "entry", "exit theirs"))
    price, way = O[price], both["side"].to_numpy()
    worst, best, opened = np.where(way > 0, L[k] - price, price - H[k]) / PIP, np.where(way > 0, H[k] - price, price - L[k]) / PIP, way * (O[out] - price) / PIP
    apart = ((both["pips"] - both["pips theirs"]).abs() >= 0.1) | (both["exit"] != both["exit theirs"])
    at_once, beyond = (worst <= -stop + 1e-5) | (best >= goal - 1e-5), (opened < -stop - 1e-6) | (opened > goal + 1e-6)
    print(f"   entry and side in both {len(both):,}, only ours {(whole['_merge'] == 'left_only').sum()}, only Backtrader {(whole['_merge'] == 'right_only').sum()}; account of Backtrader {engine.broker.getvalue() - 100_000:+,.0f}")
    print(f"   same exit minute and result {(~apart).sum():,}, apart {apart.sum()}: a level touched in the minute of the entry, before the orders of Backtrader are active {(apart & at_once).sum()} "
          f"(of {at_once.sum()} such trades), a minute that opened beyond the level, where Backtrader pays the opening and we the level {(apart & ~at_once & beyond).sum()}, without a reason {(apart & ~at_once & ~beyond).sum()}")


if __name__ == "__main__":
    main(*sys.argv[1:])
