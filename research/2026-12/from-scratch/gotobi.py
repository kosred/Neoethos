"""Tokyo-fix trade on USDJPY settlement days: does it survive timing shifts, wider costs,
placebo clock times, and every single year? Rule fixed beforehand: buy 09:00, reverse 09:55, close 11:00 Tokyo."""
import datetime as dt
from zoneinfo import ZoneInfo
import numpy as np

TOK = ZoneInfo("Asia/Tokyo")
z = np.load("m1_USDJPY.npz")
ms, op, hi, lo, cl = z["ms"], z["open"], z["high"], z["low"], z["close"]

def price(when, col=None, late=180000):
    i = np.minimum(np.searchsorted(ms, when), len(ms) - 1)
    lag = ms[i] - when
    return np.where((lag >= 0) & (lag <= late), (op if col is None else col)[i], np.nan)

days = [dt.date(2015, 7, 1) + dt.timedelta(i) for i in range((dt.date(2025, 1, 1) - dt.date(2015, 7, 1)).days)]
days = [d for d in days if d.weekday() < 5 and not (d.month == 1 and d.day <= 3) and not (d.month == 12 and d.day == 31)]
year = np.array([d.year for d in days])
base = np.array([int(dt.datetime(d.year, d.month, d.day, tzinfo=TOK).timestamp() * 1000) for d in days])
tm = lambda h, m: base + (h * 60 + m) * 60000

def gotobi(d):
    for ahead in range(3):
        x = d + dt.timedelta(ahead)
        if x.day % 5 == 0 and (ahead == 0 or all((d + dt.timedelta(i)).weekday() >= 5 for i in range(1, ahead + 1))):
            return True
    return False

flag = np.array([gotobi(d) for d in days])

def trade(buy_at, out_at, sell_at, close_at, cost):
    up = (price(out_at) - price(buy_at)) / 0.01 - cost
    down = (price(sell_at) - price(close_at)) / 0.01 - cost
    return up, down

def line(x, per_year):
    x = x[~np.isnan(x)]
    sh = x.mean() / x.std() * np.sqrt(per_year)
    eq = np.cumsum(x)
    dd = (np.maximum.accumulate(np.concatenate([[0], eq]))[1:] - eq).max()
    return f"avg {x.mean():+5.2f} pips, total {eq[-1]:+6.0f}, worst drop {dd:4.0f}, yearly Sharpe {sh:+.2f}, t {x.mean()/x.std()*np.sqrt(len(x)):+.1f}, n {len(x)}"

per_year = flag.sum() / 9.5
up, down = trade(tm(9, 0), tm(9, 55), tm(9, 55), tm(11, 0), 1.1)
both = up + down
print(f"settlement days per year: {per_year:.0f}")
for label, mask in (("2015-19", (year <= 2019) & flag), ("2020-24", (year >= 2020) & flag)):
    print(f"{label} buy   {line(up[mask], per_year)}")
    print(f"{label} sell  {line(down[mask], per_year)}")
    print(f"{label} both  {line(both[mask], per_year)}")
print("\nyear: settlement days (net of 1.1 pip per trade) | other days")
for y in range(2015, 2025):
    a, b = both[(year == y) & flag], both[(year == y) & ~flag]
    print(f"  {y}: {np.nansum(a):+6.0f} pips | {np.nansum(b):+6.0f}")

print("\nchange the reversal minute (net avg, both trades, settlement days):  2015-19 | 2020-24")
for h, m in ((9, 45), (9, 50), (9, 53), (9, 55), (9, 57), (10, 0), (10, 5), (10, 15)):
    u, d = trade(tm(9, 0), tm(h, m), tm(h, m), tm(11, 0), 1.1)
    print(f"  {h:02d}:{m:02d}  {np.nanmean(u[(year<=2019)&flag] + d[(year<=2019)&flag]):+5.2f} | {np.nanmean(u[(year>=2020)&flag] + d[(year>=2020)&flag]):+5.2f}")
print("delayed execution (every order 1 minute late, filled at that bar's worst price):")
for label, mask in (("2015-19", (year <= 2019) & flag), ("2020-24", (year >= 2020) & flag)):
    worst_up = (price(tm(9, 56), lo) - price(tm(9, 1), hi)) / 0.01 - 1.1
    worst_down = (price(tm(9, 56), lo) - price(tm(11, 1), hi)) / 0.01 - 1.1
    print(f"  {label}: buy {np.nanmean(worst_up[mask]):+5.2f}, sell {np.nanmean(worst_down[mask]):+5.2f}")
print("higher cost per trade (both trades, net avg):")
for c in (1.1, 1.6, 2.0, 2.5):
    u, d = trade(tm(9, 0), tm(9, 55), tm(9, 55), tm(11, 0), c)
    print(f"  {c} pip: {np.nanmean(u[(year<=2019)&flag] + d[(year<=2019)&flag]):+5.2f} | {np.nanmean(u[(year>=2020)&flag] + d[(year>=2020)&flag]):+5.2f}")
print("\nplacebo: same shape at other hours (settlement days, net avg both trades)")
for shift in (-2, 2, 4, 6, 9, 12, 16):
    u, d = trade(tm(9 + shift, 0), tm(9 + shift, 55), tm(9 + shift, 55), tm(11 + shift, 0), 1.1)
    print(f"  {shift:+3d}h: {np.nanmean(u[(year<=2019)&flag] + d[(year<=2019)&flag]):+5.2f} | {np.nanmean(u[(year>=2020)&flag] + d[(year>=2020)&flag]):+5.2f}")
# Correction, added 2026-12-27: the run above has no Japanese holidays, so it also traded on days
# without a settlement. Here a settlement date that is not a Japanese business day moves to the
# business day before it (needs `pip install holidays`). Same trades and costs, nothing re-chosen.
import holidays

jp = holidays.country_holidays("JP", years=range(2015, 2026))
business = lambda d: d.weekday() < 5 and d not in jp and not (d.month == 1 and d.day <= 3) and not (d.month == 12 and d.day == 31)
settled, x = set(), days[0]
while x <= days[-1]:
    if x.day % 5 == 0:
        d = x
        while not business(d):
            d -= dt.timedelta(1)
        settled.add(d)
    x += dt.timedelta(1)
jp_flag = np.array([d in settled for d in days])
print(f"\nwith the Japanese bank calendar ({sum(d in jp for d, f in zip(days, flag) if f)} of the days above were holidays)")
for label, mask in (("2015-19", (year <= 2019) & jp_flag), ("2020-24", (year >= 2020) & jp_flag)):
    print(f"{label} buy   {line(up[mask], per_year)}")
    print(f"{label} sell  {line(down[mask], per_year)}")
    print(f"{label} both  {line(both[mask], per_year)}")
print("by year, both: " + ", ".join(f"{y} {np.nansum(both[(year == y) & jp_flag]):+.0f}" for y in range(2015, 2025)))

np.save("gotobi_daily.npy", np.where(flag, both, 0.0))
np.save("gotobi_dates.npy", np.array([d.toordinal() for d in days]))

# Pre-registered test 1 (PREREG_gotobi_postfix.md, committed before the first run of this part):
# sell 09:56, buy back 10:15 Tokyo on settlement days, against matched other business days.
short = (price(tm(9, 56)) - price(tm(10, 15))) / 0.01
open_day = np.array([business(d) for d in days])
month = np.array([d.year * 100 + d.month for d in days])
weekday = np.array([d.weekday() for d in days])
excess = np.full(len(days), np.nan)
for i in np.nonzero(jp_flag & ~np.isnan(short))[0]:
    pool = open_day & ~jp_flag & (month == month[i]) & ~np.isnan(short)
    use = pool & (weekday == weekday[i])
    use = use if use.any() else pool
    excess[i] = short[i] - short[use].mean()

def monthly_t(mask):
    m = np.array([excess[mask & (month == k)].mean() for k in np.unique(month[mask])])
    return m.mean() / m.std(ddof=1) * np.sqrt(len(m)), len(m)

print("\npre-registered test 1: sell 09:56, buy back 10:15 (pips per settlement day)")
checks = []
for label, mask in (("2015-19", year <= 2019), ("2020-24", year >= 2020), ("all", year >= 2015)):
    mask = mask & jp_flag & ~np.isnan(excess)
    t, months = monthly_t(mask)
    net = ", ".join(f"{short[mask].mean() - c:+.2f} at {c}" for c in (1.1, 1.6, 2.0))
    print(f"  {label}: n {mask.sum()}, gross {short[mask].mean():+.2f}, net {net}; "
          f"minus control {excess[mask].mean():+.2f}, monthly t {t:+.1f} ({months} months)")
    if label == "all":
        checks.append(t >= 2.0)
    else:
        checks += [short[mask].mean() - 1.1 > 0, excess[mask].mean() > 0]
print("decision:", "PASS" if all(checks) else "FAIL", f"(checks met: {sum(checks)} of {len(checks)})")
