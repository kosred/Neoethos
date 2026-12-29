"""The hour before the fix of the month end: stock funds that hedge their currency sell dollars when US stocks rose, and the price comes back when the
fix is over. See PREREG_month_hour.md. The trades at real bid and ask are in moments.py (MonthIn and MonthBack).

python3 month_hour.py years <dir of the m1 npz of cache.py> <index cache of month_end.py>   2012 to 2020, where the rule was found
python3 month_hour.py old <index cache>                                                     2003 to 2011, minute prices of another source
Needs `pip install holidays`."""
import datetime as dt
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import holidays
import numpy as np
import pandas as pd

from fix_burst import SEEN, by_week, text
from month_end import closes

PAIRS, LEAST = ["EURUSD", "GBPUSD", "AUDUSD"], 1.0  # percent that the stocks must have moved in the month
SOURCE = "https://huggingface.co/datasets/bunqi/OANDA_{0}_{0}/resolve/main/1/OANDA_{0}_{0}_1_{1}_to_{2}.parquet"


def open_days(first, last):
    """Weekdays on which the banks of London and the stock exchange of New York are both open."""
    span = range(first, last + 1)
    closed = set(holidays.country_holidays("GB", subdiv="ENG", years=span)) | set(holidays.financial_holidays("NYSE", years=span))
    days = pd.bdate_range(f"{first}-01-01", f"{last}-12-31")
    return days[[d.date() not in closed for d in days]]


def month_ends(days):
    return pd.DatetimeIndex(days.to_series().groupby([days.year, days.month]).max())


def stocks(cache, days, when, first=dt.date(2011, 12, 1), last=dt.date(2024, 12, 31)):
    """The month of the S&P 500 so far, in percent, as known on the morning of each day: yesterday's close against the close of the last month end."""
    close = pd.Series(closes(Path(cache), "^GSPC", first, last))
    close.index = pd.DatetimeIndex(close.index)
    ends = month_ends(days)
    known = lambda d: close.reindex(d, method="ffill").to_numpy()
    return (known(days[days.searchsorted(when) - 1]) / known(ends[ends.searchsorted(when) - 1]) - 1) * 100


def turn(day):
    """The first minute after the window of the fix, which was one minute wide until 13/2/2015 and five after."""
    return "16:01" if day < pd.Timestamp("2015-02-15") else "16:02"


def moves(when, change, prices, pairs=PAIRS, clocks=("15:00", "turn", "18:00")):
    """Pips in the direction of the push between each two clocks of London, one row per pair and day."""
    rows = []
    for pair in pairs:
        ms, first = prices[pair]

        def price(clock):
            t = pd.DatetimeIndex([pd.Timestamp(f"{d:%Y-%m-%d} {turn(d) if clock == 'turn' else clock}", tz="Europe/London") for d in when]).as_unit("ms").asi8
            i = np.minimum(np.searchsorted(ms, t), len(ms) - 1)
            return np.where((ms[i] >= t) & (ms[i] - t < 300_000), first[i], np.nan) * 1e4

        side, at = np.sign(change) * (-1 if pair.startswith("USD") else 1), [price(c) for c in clocks]
        rows.append(pd.DataFrame({"pair": pair, "day": when, "change": change, "cost": SEEN[pair], **{f"{a}-{b}": side * (y - x) for a, b, x, y in zip(clocks, clocks[1:], at, at[1:])}}))
    return pd.concat(rows)


def tell(name, d, legs=(("into", "15:00-turn", 1), ("back", "turn-18:00", -1))):
    said = []
    for leg, way, side in legs:
        g = d.dropna(subset=[way])
        x = side * g[way]
        said.append(f"{leg} {text(x, g['day']) if g['day'].nunique() >= 20 else f'{x.mean():+.2f}'}, won {(x > 0).mean():.0%}, after costs {(x - g['cost']).mean():+.2f}")
    print(f"   {name}: {d['day'].nunique()} month ends | " + " | ".join(said))


def years(folder, cache):
    days = open_days(2011, 2020)
    ends = month_ends(days)
    ends = ends[ends >= "2012-01-01"]
    prices = {}
    for pair in [p for p in SEEN if p != "USDJPY"]:
        z = np.load(Path(folder) / f"m1_{pair}.npz")
        ms, one = np.unique(z["ms"], return_index=True)
        prices[pair] = ms, z["open"][one]
    change = stocks(cache, days, ends)
    print("2012 to 2020, minute prices, pips per trade in the direction that the stocks of the month point to (into) and against it (back)")
    d = moves(ends, change, prices)
    large = d[d["change"].abs() >= LEAST]
    for low, high in ((0, 1), (1, 2), (2, 4), (4, 99)):
        tell(f"stocks moved {low} to {high}%", d[d["change"].abs().between(low, high, inclusive="left")])
    tell("at least 1%", large)
    for name, g in (("up", large[large["change"] > 0]), ("down", large[large["change"] < 0]), *large.groupby("pair"), *large.groupby(large["day"].dt.year)):
        tell(f"   {name}", g)
    tell("   three other pairs", moves(ends, change, prices, ["NZDUSD", "USDCHF", "USDCAD"])[lambda x: x["change"].abs() >= LEAST])
    clocks = ["12:00", "14:00", "15:00", "15:30", "15:45", "turn", "16:30", "17:00", "18:00", "20:00"]
    path = moves(ends, change, prices, clocks=clocks)[lambda x: x["change"].abs() >= LEAST]
    print("   the way: " + ", ".join(f"{a}-{b} {text(path[f'{a}-{b}'], path['day'])}" for a, b in zip(clocks, clocks[1:])))
    print("the same clock on other days, with the stocks of the month so far")
    for off in (-14, -11, -8, -5, -3, -2, -1, 1, 2, 3):
        other = days[np.clip(days.searchsorted(ends) + off, 0, len(days) - 1)][: -1 if off > 0 else None]
        # After the month end the question is the month that has just finished
        x = stocks(cache, days, other) if off < 0 else change[:-1]
        tell(f"{abs(off)} open days {'before' if off < 0 else 'after'}", moves(other, x, prices)[lambda g: g["change"].abs() >= LEAST])


def minutes(pairs, first, last, columns=("open",), sealed=True):
    """Middle prices of every minute, from the monthly files of another source than the rest of this folder: {pair: (ms, open, ...)}. Never after 2024,
    unless the one look at 2025 and 2026 that the owner approved asks for them."""
    assert last <= "2024-12" or not sealed

    def fetch(job):
        pair, month = job
        with tempfile.NamedTemporaryFile(suffix=".parquet") as f:
            if subprocess.run(["curl", "-sSfL", "--retry", "4", "-m", "300", "-o", f.name, SOURCE.format(pair, f"{month.start_time:%Y-%m-%d}", f"{month.end_time:%Y-%m-%d}")], capture_output=True).returncode:
                return pd.DataFrame({c: [] for c in ("time", *columns)})
            return pd.read_parquet(f.name, columns=["time", *columns])

    found = {}
    for pair in pairs:
        with ThreadPoolExecutor(6) as pool:
            z = pd.concat(pool.map(fetch, [(pair, m) for m in pd.period_range(first, last, freq="M")])).drop_duplicates("time").sort_values("time")
        found[pair] = z["time"].to_numpy(np.int64) * 1000, *(z[c].to_numpy() for c in columns)
    return found


def old(cache):
    days = open_days(2002, 2011)
    ends = month_ends(days)
    ends = ends[ends >= "2003-01-01"]
    d = moves(ends, stocks(cache, days, ends, dt.date(2002, 12, 1), dt.date(2012, 1, 1)), minutes(PAIRS, "2003-01", "2011-12"))
    d = d[d["change"].abs() >= LEAST].dropna()
    print("2003 to 2011, minute prices of another source, stocks moved at least 1%")
    tell("all", d)
    for name, g in (("up", d[d["change"] > 0]), ("down", d[d["change"] < 0]), *d.groupby("pair"), *d.groupby(d["day"].dt.year)):
        tell(f"   {name}", g)
    both = np.r_[d["15:00-turn"] - d["cost"], -d["turn-18:00"] - d["cost"]]
    print(f"   -> {held(both, np.r_[d['day'], d['day']])}")


def held(net, day):
    m, t = by_week(np.asarray(net), np.asarray(day))
    return f"{'HOLDS' if m > 0 and t >= 2 else 'WEAK' if m > 0 else 'DOES NOT HOLD'} (after costs {m:+.2f}, t {t:+.2f}, {len(net)} trades)"


if __name__ == "__main__":
    {"years": years, "old": old}[sys.argv[1]](*sys.argv[2:])
