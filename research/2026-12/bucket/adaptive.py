"""The same decisions with stops and targets that follow the market's own movement. See PREREG_adaptive.md.

python3 adaptive.py <H1 csv> <out.csv>   |   python3 adaptive.py report <out.csv>   |   python3 adaptive.py test"""
import sys

import numpy as np
import pandas as pd

from evaluate import by_week
from latency import DAY, entries, weekend
from replay import DECIDES, FIRST, LAST, PATHS, PIP, follow, microseconds, one_at_a_time, quotes

HOUR, BARS, TRIES = 3_600_000, 24, 6
# in units of the average H1 range of the last 24 closed bars: stop, target, trailing distance, gain that moves the stop to the entry
RULES = {"1:2, stop 1": (1, 2, 0, 0), "1:1, stop 1": (1, 1, 0, 0), "1:2, stop 0.5": (0.5, 1, 0, 0), "1:1, stop 2": (2, 2, 0, 0),
         "trailing 1": (1, 99, 1, 0), "1:2, stop 1, to entry after 1": (1, 2, 0, 1)}


def movement(bars):
    """Average range in pips of the last 24 H1 bars, by the time the last of them closed."""
    return pd.Series(((bars["high"] - bars["low"]).rolling(BARS).mean() / PIP).to_numpy(), index=(bars["timestamp_ms"] + HOUR).to_numpy())


def collect(source, target):
    unit, out = movement(pd.read_csv(source)), []
    ledger = pd.read_csv("ledger.csv")
    ledger["month"] = pd.PeriodIndex(ledger["utc"], freq="M")
    for month in pd.period_range(FIRST, LAST, freq="M"):
        us, bid, ask = quotes(month)
        for row in ledger[ledger["month"] == month].itertuples():
            side, decision, end = 1 if row.side == "long" else -1, microseconds(pd.Timestamp(row.utc, tz="UTC")), weekend(row.utc)
            i, u = entries(us, decision)[1], unit[decision // 1000]
            for name, sizes in RULES.items():
                stop, goal, trail, even = (float(x * u) for x in sizes)
                got = follow(us, bid, ask, i, end, side, stop, goal, trail, even) if i >= 0 and us[i] < end else (np.nan, 0, 0, 0, 0.0, np.nan)
                out.append((row.Index, row.bucket, row.utc, decision, name, round(stop, 2), round(got[0], 3), PATHS[got[3]], got[2]))
        print(month, len(us), flush=True)
    pd.DataFrame(out, columns=["id", "bucket", "utc", "decision_us", "rule", "stop", "pips", "path", "exit_us"]).to_csv(target, index=False, lineterminator="\n")


def report(source):
    r = pd.read_csv(source)
    print(f"unresolved {(r['path'] == 'unresolved').sum()}, no entry {(r['path'] == 'no entry').sum() // len(RULES)} decisions")
    r = r[r["path"].isin(("target", "stop", "time"))].sort_values(["decision_us", "id"])
    for bucket in ("triples_dir10", "pairs_dir10"):
        print(f"\n{bucket}")
        for name in RULES:
            g = r[(r["bucket"] == bucket) & (r["rule"] == name)]
            every = g["pips"].mean()
            g = g[one_at_a_time(g["decision_us"].to_numpy(np.int64), g["exit_us"].to_numpy(np.int64))]
            week, month = (g["decision_us"].to_numpy() // DAY + 3) // 7, pd.PeriodIndex(g["utc"], freq="M")
            print(f"   {name}: stop {g['stop'].median():.1f} pips in the middle ({g['stop'].quantile(0.05):.1f} to {g['stop'].quantile(0.95):.1f}), before commission "
                  f"{every:+.2f} all, {g['pips'].mean():+.2f} one at a time, {len(g):,} trades {g['path'].value_counts().to_dict()}")
            for fee in (0.30, DECIDES):
                net = ((g["pips"] - fee) / g["stop"]).to_numpy()  # in units of the risk, the stop
                m, t = by_week(net, week)
                growth = (1 + pd.Series(0.01 * net, index=month)).groupby(level=0).prod() - 1
                days, weeks = (pd.Series(net).groupby(x).sum() for x in (g["utc"].str[:10].to_numpy(), week))
                verdict = f" -> {'ALIVE' if m > 0 and t >= 2.7 else 'NO'}" if fee == DECIDES and bucket == "triples_dir10" else ""
                print(f"      after {fee:.2f}: {m:+.3f} of the risk per trade (t {t:+.1f}); won: trades {(net > 0).mean():.0%}, days {(days > 0).mean():.0%}, "
                      f"weeks {(weeks > 0).mean():.0%}, months {(growth > 0).mean():.0%}; at 1% risk {growth.mean():+.2%} a month, below 3% {(growth < 0.03).sum()} of {len(growth)}{verdict}")


def test():
    sec = np.arange(8) * 1_000_000
    path = lambda *pips: 1.1 + PIP * np.array(pips, float)
    got = lambda mid, *a: (lambda x: (round(x[0], 6), x[2] // 1_000_000, x[3]))(follow(sec, mid, mid, 0, 10**12, 1, *a))
    rise = path(0, 6, 12, 7, 1, -1, -11, 30)
    assert got(rise, 10.0, 20.0) == (-11.0, 6, 2)
    assert got(rise, 10.0, 20.0, 0.0, 10.0) == (-1.0, 5, 2)  # to the entry after +10, filled at the quote that breaks it
    assert got(rise, 10.0, 990.0, 10.0, 0.0) == (1.0, 4, 2)  # ten behind the best of 12 is 2, first broken at 1
    bars = pd.DataFrame({"timestamp_ms": HOUR * np.arange(30), "high": 1 + PIP * np.r_[np.full(24, 10.0), np.full(6, 34.0)], "low": 1.0})
    u = movement(bars)
    assert round(u[24 * HOUR], 6) == 10.0 and round(u[25 * HOUR], 6) == 11.0 and np.isnan(u[23 * HOUR])
    print("trailing stop, stop at the entry, movement known at the close: as they should be")


if __name__ == "__main__":
    test() if sys.argv[1] == "test" else report(sys.argv[2]) if sys.argv[1] == "report" else collect(*sys.argv[1:3])
