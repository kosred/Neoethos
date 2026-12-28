"""Does an earlier entry rescue the decisions of ledger.csv? See PREREG_latency.md.

python3 latency.py <out.csv>          fills every decision under three entries, month by month, 2020-04 to 2024-12
python3 latency.py report <out.csv>   prints the comparison
python3 latency.py test               checks the entries by hand on invented quotes"""
import sys

import numpy as np
import pandas as pd

from evaluate import by_week
from replay import (COMMISSIONS, DECIDES, FIRST, LAST, LATENCY, PATHS, SECOND, STALE, closing, follow, microseconds,
                    one_at_a_time, quotes)

ARRIVAL = SECOND // 10  # from the quote that confirms the close of the bar to the order at the broker
ARMS, EXITS = ("frozen", "standing", "next"), ((10, 10), (10, 20))
DAY = 86_400 * SECOND


def entries(us, decision):
    """The quote each entry deals at, or -1. The first quote at or after the full hour confirms that the bar is closed."""
    ready = np.searchsorted(us, decision)
    frozen = np.searchsorted(us, decision + LATENCY)
    if ready == len(us):
        return -1, -1, -1
    after = np.searchsorted(us, us[ready] + ARRIVAL, side="right")
    return tuple(int(i) if i < len(us) and us[i] - decision <= STALE else -1 for i in (frozen, after - 1, after))


def weekend(utc):
    """21:00 London, on Fridays at the latest five minutes before New York stops: known before the week begins."""
    day = pd.Timestamp(utc, tz="UTC").tz_convert("Europe/London")
    if day.dayofweek != 4:
        return closing(utc)
    return min(closing(utc), microseconds(pd.Timestamp(f"{day.date()} 16:55", tz="America/New_York")))


def collect(target):
    ledger, old = pd.read_csv("ledger.csv"), pd.read_csv("replay.csv").set_index("id")
    ledger["month"], out = pd.PeriodIndex(ledger["utc"], freq="M"), []
    for month in pd.period_range(FIRST, LAST, freq="M"):
        us, bid, ask = quotes(month)
        for row in ledger[ledger["month"] == month].itertuples():
            side, decision = 1 if row.side == "long" else -1, microseconds(pd.Timestamp(row.utc, tz="UTC"))
            spots = entries(us, decision)
            for stop, goal in EXITS:
                for arm, i, end in (("check", spots[0], closing(row.utc)), *((a, i, weekend(row.utc)) for a, i in zip(ARMS, spots))):
                    if i < 0 or us[i] >= end:
                        got = (np.nan, 0, 0, 0, 0.0, np.nan)
                    else:
                        got = follow(us, bid, ask, i, end, side, float(stop), float(goal))
                    if arm == "check":  # the published replay, number for number
                        was = old.loc[row.Index]
                        assert PATHS[got[3]] == was[f"path_{stop}_{goal}"], (row.Index, got)
                        assert got[3] == 0 or (round(got[0], 2), got[2]) == (was[f"pips_{stop}_{goal}"], was[f"exit_us_{stop}_{goal}"]), (row.Index, got)
                        continue
                    out.append((row.Index, row.bucket, row.utc, decision, f"{stop}/{goal}", arm, round(got[0], 3), PATHS[got[3]], got[1], got[2], round(got[5], 2)))
        print(month, len(us), flush=True)
    pd.DataFrame(out, columns=["id", "bucket", "utc", "decision_us", "exit", "arm", "pips", "path", "entry_us", "exit_us", "best"]).to_csv(target, index=False, lineterminator="\n")


def months(net, month):
    """One percent of the equity at risk per trade, as in replay.py."""
    growth = (1 + pd.Series(0.01 * net / (10 + DECIDES), index=month)).groupby(level=0).prod() - 1
    idle = len(pd.period_range(FIRST, LAST, freq="M").difference(growth.index))
    return f"months below 3% {(growth < 0.03).sum()}, below 0 {(growth < 0).sum()}, idle {idle}, mean {growth.mean():+.2%}"


def report(source):
    r = pd.read_csv(source)
    for bucket in ("triples_dir10", "pairs_dir10"):
        for ex in ("10/10", "10/20"):
            g = r[(r["bucket"] == bucket) & (r["exit"] == ex)]
            table = {c: g.pivot(index="id", columns="arm", values=c)[list(ARMS)] for c in ("pips", "path", "entry_us", "exit_us", "best")}
            priced = table["path"].isin(("target", "stop", "time")).all(axis=1)
            t = {c: x[priced] for c, x in table.items()}
            when = g.drop_duplicates("id").set_index("id").loc[t["pips"].index]
            decision = when["decision_us"].to_numpy(np.int64)
            week, month = (decision // DAY + 3) // 7, pd.PeriodIndex(when["utc"], freq="M")
            print(f"\n{bucket} {ex}: {priced.sum():,} decisions priced in all three, left out {(~priced).sum()}: "
                  f"{[tuple(x) for x in table['path'][~priced].to_numpy()]}")
            for arm in ARMS:
                pips = t["pips"][arm].to_numpy()
                gain, sure = by_week(pips - t["pips"]["frozen"].to_numpy(), week)
                wait = (t["entry_us"][arm].to_numpy(np.int64) - decision) / SECOND
                print(f"   {arm}: {pips.mean():+.3f} pip before commission, against frozen {gain:+.3f} (t {sure:+.1f}), entry quote at "
                      f"{np.median(wait):.2f} s (p95 {np.quantile(wait, 0.95):.2f}), paths {t['path'][arm].value_counts().to_dict()}")
                if arm != "frozen":
                    moved = pd.crosstab(t["path"]["frozen"], t["path"][arm])
                    print("      from frozen: " + ", ".join(f"{a} to {b} {n}" for a, x in moved.iterrows() for b, n in x.items() if a != b and n))
                if ex == "10/20":
                    ten = t["best"][arm] >= 10
                    print(f"      reached +10: {ten.sum():,}, and then {t['path'][arm][ten].value_counts().to_dict()}")
                alone = one_at_a_time(decision, t["exit_us"][arm].to_numpy(np.int64))
                line = "   ".join(f"{c:.2f}: {m:+.3f} (t {s:+.1f})" for c in COMMISSIONS for m, s in (by_week(pips[alone] - c, week[alone]),))
                print(f"      one at a time, {alone.sum():,} trades, after commission {line}; {months(pips[alone] - DECIDES, month[alone])}")
                if (bucket, ex, arm) == ("triples_dir10", "10/10", "standing"):
                    m, s = by_week(pips[alone] - DECIDES, week[alone])
                    print(f"      DECIDES: {m:+.3f} pips, t {s:+.2f} -> {'ALIVE' if m > 0 and s >= 2.5 else 'CLOSED'}")


def test():
    ms = SECOND // 1000
    hour = 3_600 * SECOND
    us = hour + np.array([-200, 40, 90, 139, 141, 990, 1000, 1500]) * ms
    # the quote before the hour is never used; the one at 40 ms confirms; the order arrives at 140 ms
    assert entries(us, hour) == (6, 3, 4)
    assert entries(hour + np.array([-200, 0, 100, 101]) * ms, hour) == (-1, 2, 3)  # a quote at the hour confirms, one at the arrival stands
    assert entries(hour + np.array([-1, 59_950, 61_000]) * ms, hour) == (1, 1, -1)  # later than a minute after the hour: no entry
    assert entries(hour + np.array([-1]) * ms, hour) == (-1, -1, -1)
    # a long at 1.1 + 0.1 pips: best gain 6 before the stop, and the target counts as the best when it is reached
    mid = 1.1 + 1e-4 * np.array([0, 6.2, 3, -10, 12, 12])
    at = lambda goal: follow(np.arange(6) * SECOND, mid - 1e-5, mid + 1e-5, 0, hour, 1, 10.0, goal)
    assert at(10.0)[3] == 2 and round(at(10.0)[5], 6) == 6.0 and at(5.0)[3] == 1 and at(5.0)[5] == 5.0
    # New York stops at 21:00 London while only one of the two clocks has changed, else at 22:00
    friday = lambda d: (weekend(f"{d}T10:00") - closing(f"{d}T10:00")) / SECOND / 60
    assert [friday(d) for d in ("2024-03-22", "2024-11-01", "2024-07-05", "2024-03-21")] == [-5, -5, 0, 0]
    print("confirming quote, arrival, best gain and Fridays: as they should be")


if __name__ == "__main__":
    test() if sys.argv[1] == "test" else report(sys.argv[2]) if sys.argv[1] == "report" else collect(sys.argv[1])
