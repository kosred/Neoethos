"""Published intraday pattern (Bank of Canada SWP 2021-48; Breedon & Ranaldo): the dollar rises
ahead of the Tokyo, ECB and London fixes and falls after. Windows fixed in advance, no tuning.
2025 onward is never read."""
import datetime as dt, collections
from zoneinfo import ZoneInfo
import numpy as np, pandas as pd, vortex

UTC = dt.timezone.utc
NY, TOK, BER, LON = (ZoneInfo(z) for z in ("America/New_York", "Asia/Tokyo", "Europe/Berlin", "Europe/London"))
COST = {"EURUSD": 1.0, "GBPUSD": 1.4, "AUDUSD": 1.2, "NZDUSD": 1.6, "USDJPY": 1.1, "USDCHF": 1.35, "USDCAD": 1.45}

def load(sym):
    z = np.load(f"m1_{sym}.npz")  # UTC arrays written by cache.py
    return z["ms"], z["open"], sym in ("EURUSD", "GBPUSD", "AUDUSD")

def bounds(day):
    at = lambda d, h, m, z: int(dt.datetime(d.year, d.month, d.day, h, m, tzinfo=z).timestamp() * 1000)
    prev = day - dt.timedelta(days=1)
    return [(at(prev, 17, 10, NY), at(day, 9, 55, TOK), 1),   # before Tokyo fix: long USD
            (at(day, 9, 55, TOK), at(day, 7, 0, LON), -1),    # after Tokyo fix: short USD
            (at(day, 7, 0, LON), at(day, 14, 15, BER), 1),    # before ECB fix: long USD
            (at(day, 16, 0, LON), at(day, 16, 50, NY), -1)]   # after London fix: short USD

days = [dt.date(2012, 1, 2) + dt.timedelta(i) for i in range((dt.date(2025, 1, 1) - dt.date(2012, 1, 2)).days)]
days = [d for d in days if d.weekday() < 5]
B = [bounds(d) for d in days]
NAMES = ["before Tokyo fix", "after Tokyo fix", "before ECB fix", "after London fix"]

def gotobi(d):
    """Japanese settlement days (5th, 10th, ...), moved back to Friday if on a weekend."""
    for ahead in range(3):
        x = d + dt.timedelta(ahead)
        if x.day % 5 == 0 and (ahead == 0 or all((d + dt.timedelta(i)).weekday() >= 5 for i in range(1, ahead + 1))):
            return True
    return False

rows = []
for sym in COST:
    ms, op, server = load(sym)
    pip = 0.01 if sym.endswith("JPY") else 0.0001
    usd = -1.0 if sym.endswith("USD") else 1.0  # sign of a price rise for someone long dollars
    for d, legs in zip(days, B):
        for leg, (a, b, side) in enumerate(legs):
            i, j = np.searchsorted(ms, a), np.searchsorted(ms, b)
            if i >= len(ms) or j >= len(ms) or ms[i] - a > 900000 or ms[j] - b > 900000:
                continue
            gross = side * usd * (op[j] - op[i]) / pip
            rows.append((sym, d.year, d, leg, gross, gross - COST[sym], gotobi(d)))
    print(sym, "broker time" if server else "UTC", "days from", days[0])
r = pd.DataFrame(rows, columns=["sym", "year", "date", "leg", "gross", "net", "gotobi"])
r.to_csv("fix_legs.csv", index=False)

def stats(x):
    return f"{x.gross.mean():+5.2f} {x.net.mean():+5.2f} {x.net.mean() / x.net.std() * np.sqrt(len(x)):+5.1f}"

early, late = r[r.year <= 2019], r[r.year >= 2020]
print("\npips per day: gross, net, t of net |  2012-2019 (study years)  |  2020-2024 (after the study)")
for sym in COST:
    for leg in range(4):
        print(f"{sym} {NAMES[leg]:18s} {stats(early[(early.sym == sym) & (early.leg == leg)])}   |  {stats(late[(late.sym == sym) & (late.leg == leg)])}")
print("\nall seven dollar pairs together, average per trade")
for leg in range(4):
    print(f"   {NAMES[leg]:18s} {stats(early[early.leg == leg])}   |  {stats(late[late.leg == leg])}")
daily = r.groupby(["date", "year"])[["gross", "net"]].mean().reset_index()
for label, x in (("2012-2019", daily[daily.year <= 2019]), ("2020-2024", daily[daily.year >= 2020])):
    print(f"basket {label}: gross Sharpe {x.gross.mean() / x.gross.std() * np.sqrt(252):+.2f}, net Sharpe {x.net.mean() / x.net.std() * np.sqrt(252):+.2f}")
print("\nUSDJPY before the Tokyo fix, settlement days vs other days (gross pips, net, t)")
j = r[(r.sym == "USDJPY") & (r.leg == 0)]
for label, x in (("2015-2019", j[j.year <= 2019]), ("2020-2024", j[j.year >= 2020])):
    print(f"   {label}: settlement days {stats(x[x.gotobi])}  n={x.gotobi.sum()}  |  other days {stats(x[~x.gotobi])}")
