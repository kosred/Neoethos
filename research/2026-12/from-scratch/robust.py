"""Is the fix pattern real or a data artifact? (1) dollar path over the day, (2) entry moved past the
17:00 NY rollover, where bid-only bars fake profits, (3) year by year, (4) Tokyo settlement days."""
import datetime as dt
from zoneinfo import ZoneInfo
import numpy as np, pandas as pd

UTC = dt.timezone.utc
NY, TOK, BER, LON = (ZoneInfo(z) for z in ("America/New_York", "Asia/Tokyo", "Europe/Berlin", "Europe/London"))
COST = {"EURUSD": 1.0, "GBPUSD": 1.4, "AUDUSD": 1.2, "NZDUSD": 1.6, "USDJPY": 1.1, "USDCHF": 1.35, "USDCAD": 1.45}
DATA = {}
for s in COST:
    z = np.load(f"m1_{s}.npz")
    DATA[s] = (z["ms"], z["open"])

def pip(s): return 0.01 if s.endswith("JPY") else 0.0001
def usd(s): return -1.0 if s.endswith("USD") else 1.0

def price_at(s, when):
    """Open of the first M1 bar at or after each time; NaN if more than 3 minutes late."""
    ms, op = DATA[s]
    i = np.minimum(np.searchsorted(ms, when), len(ms) - 1)
    lag = ms[i] - when
    return np.where((lag >= 0) & (lag <= 180000), op[i], np.nan)

days = [dt.date(2012, 1, 2) + dt.timedelta(i) for i in range((dt.date(2025, 1, 1) - dt.date(2012, 1, 2)).days)]
days = [d for d in days if d.weekday() < 5]
year = np.array([d.year for d in days])
at = lambda d, h, m, z: int(dt.datetime(d.year, d.month, d.day, h, m, tzinfo=z).timestamp() * 1000)

# ---- 1. average dollar path through the day, London clock, 23:00 -> 21:00
steps = np.arange(0, 22 * 60 + 1, 15)  # minutes after 23:00 London of the previous day
starts = np.array([at(d - dt.timedelta(1), 23, 0, LON) for d in days])
grid = starts[:, None] + steps[None, :] * 60000
paths = {}
for label, mask in (("2012-2019", year <= 2019), ("2020-2024", year >= 2020)):
    per_pair = []
    for s in COST:
        p = price_at(s, grid[mask])
        move = np.diff(p, axis=1) / pip(s) * usd(s)
        per_pair.append(np.nanmean(np.where(np.abs(move) < 200, move, np.nan), axis=0))
    paths[label] = np.concatenate([[0.0], np.cumsum(np.mean(per_pair, axis=0))])
clock = [f"{((23 * 60 + int(m)) // 60) % 24:02d}:{(23 * 60 + int(m)) % 60:02d}" for m in steps]
pd.DataFrame({"london": clock, **paths}).to_csv("dollar_path.csv", index=False)
a, b = paths["2012-2019"], paths["2020-2024"]
print("correlation of the two periods' 15-minute moves:", round(float(np.corrcoef(np.diff(a), np.diff(b))[0, 1]), 2))
print("london  2012-19  2020-24")
for i in range(0, len(clock), 4):
    print(f"{clock[i]}  {a[i]:+6.2f}  {b[i]:+6.2f}")

# ---- 2+3. the four trades, with the first one starting later than the rollover
def legs(first_start):
    out = []
    for d in days:
        prev = d - dt.timedelta(1)
        h, m = first_start
        out.append([at(prev, h, m, NY), at(d, 9, 55, TOK), at(d, 9, 55, TOK), at(d, 7, 0, LON),
                    at(d, 7, 0, LON), at(d, 14, 15, BER), at(d, 16, 0, LON), at(d, 16, 50, NY)])
    return np.array(out)

SIDE = [1, -1, 1, -1]
def run(first_start):
    w = legs(first_start)
    gross = np.full((len(days), 4, len(COST)), np.nan)
    for k, s in enumerate(COST):
        for j in range(4):
            x, y = price_at(s, w[:, 2 * j]), price_at(s, w[:, 2 * j + 1])
            gross[:, j, k] = SIDE[j] * usd(s) * (y - x) / pip(s)
    return gross

def summary(g, legset, mask):
    d = np.nanmean(g[mask][:, legset, :].reshape(mask.sum(), -1), axis=1)
    d = d[~np.isnan(d)]
    return d.mean(), d.mean() / d.std() * np.sqrt(252), d.mean() / d.std() * np.sqrt(len(d))

cost = np.array(list(COST.values()))
print("\nfirst trade starts at (New York) | legs | gross pips per trade, Sharpe, t")
for start in ((17, 10), (18, 0), (19, 0)):
    g = run(start)
    for name, legset in (("all four", [0, 1, 2, 3]), ("Europe only", [2, 3]), ("Tokyo pair only", [0, 1])):
        for label, mask in (("2012-19", year <= 2019), ("2020-24", year >= 2020)):
            m, sh, t = summary(g, legset, mask)
            print(f"  {start[0]:02d}:{start[1]:02d}  {name:16s} {label}: {m:+5.2f}  Sharpe {sh:+.2f}  t {t:+.1f}")
    if start == (18, 0):
        keep = g
print("\nper pair, first trade only (gross pips), by start time:")
for start in ((17, 10), (18, 0), (19, 0)):
    g = run(start)
    for label, mask in (("2012-19", year <= 2019), ("2020-24", year >= 2020)):
        print(f"  {start[0]:02d}:{start[1]:02d} {label} " + "  ".join(f"{s[:6]} {np.nanmean(g[mask, 0, k]):+5.2f}" for k, s in enumerate(COST)))

print("\nyear by year, first trade at 18:00 NY: gross | net at my assumed costs | net if cost were 0.7 pip")
for y in range(2012, 2025):
    mask = year == y
    d = keep[mask]
    print(f"  {y}: {np.nanmean(d):+5.2f} | {np.nanmean(d - cost):+5.2f} | {np.nanmean(d) - 0.7:+5.2f}")
for c in (0.3, 0.5, 0.7, 1.0):
    d = np.nanmean(keep.reshape(len(days), -1), axis=1)
    for label, mask in (("2012-19", year <= 2019), ("2020-24", year >= 2020)):
        x = d[mask] - c
        x = x[~np.isnan(x)]
        print(f"  if cost {c} pip, {label}: Sharpe {x.mean() / x.std() * np.sqrt(252):+.2f}")
np.save("legs_gross_1800.npy", keep)
np.save("legs_year.npy", year)

# ---- 4. USDJPY around the Tokyo fix, away from the rollover
def gotobi(d):
    for ahead in range(3):
        x = d + dt.timedelta(ahead)
        if x.day % 5 == 0 and (ahead == 0 or all((d + dt.timedelta(i)).weekday() >= 5 for i in range(1, ahead + 1))):
            return True
    return False

flag = np.array([gotobi(d) for d in days])
t9, t955, t11 = (np.array([at(d, h, m, TOK) for d in days]) for h, m in ((9, 0), (9, 55), (11, 0)))
up = (price_at("USDJPY", t955) - price_at("USDJPY", t9)) / 0.01
down = (price_at("USDJPY", t955) - price_at("USDJPY", t11)) / 0.01
print("\nUSDJPY, gross pips (t): buy 09:00->09:55 Tokyo | sell 09:55->11:00")
for label, mask in (("2015-19", year <= 2019), ("2020-24", year >= 2020)):
    for name, f in (("settlement days", flag), ("other days", ~flag)):
        cells = []
        for v in (up, down):
            x = v[mask & f]
            x = x[~np.isnan(x)]
            cells.append(f"{x.mean():+5.2f} (t {x.mean() / x.std() * np.sqrt(len(x)):+.1f}, n {len(x)})")
        print(f"  {label} {name:15s} " + "  |  ".join(cells))
