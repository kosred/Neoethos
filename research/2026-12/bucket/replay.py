"""The high-confidence decisions of ledger.csv filled at real bid and ask. See PREREG_replay.md.

python3 replay.py ledger.csv <out.csv>   downloads EURUSD ticks month by month, 2020-04 to 2024-12, and fills every decision
python3 replay.py report <out.csv>       prints the result
python3 replay.py test                   checks the fills by hand on invented quotes"""
import csv
import subprocess
import sys
import tempfile
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from numba import njit

from evaluate import EXITS, by_week

SOURCE = "https://huggingface.co/datasets/expected-value/dukascopy-ticks/resolve/main"
LONDON, FIRST, LAST = ZoneInfo("Europe/London"), "2020-04", "2024-12"
SECOND = 1_000_000  # every time is a whole number of microseconds, UTC
LATENCY, STALE = SECOND, 60 * SECOND  # an entry lies 1 to 60 seconds after its decision, both included
COMMISSIONS, DECIDES = (0.30, 0.45, 0.65), 0.65  # pips for opening and closing together
PIP = 1e-4
PATHS = ("no entry", "target", "stop", "time", "unresolved")


@njit
def follow(us, bid, ask, i, end, side, stop, target, trail=0.0, even=0.0):
    """The trade opened at quote i, at the side that pays. The target fills at its price once the quote we would get
    reaches it, the stop at the quote that broke it, everything else at the first quote from `end` on. Returns pips, times
    of entry and exit, the path as in PATHS, the longest hole in the quotes in seconds and the best gain before the exit.
    Without a later quote the trade stays open: unresolved, which is not the same as no entry.
    With `trail` the stop follows the best gain at that distance, with `even` it moves to the entry after that gain."""
    price, hole, best, floor = (ask[i] if side > 0 else bid[i]), 0.0, -np.inf, -stop
    for k in range(i, len(us)):
        gain = side * ((bid[k] if side > 0 else ask[k]) - price) / PIP
        if k > i:
            hole = max(hole, (us[k] - us[k - 1]) / SECOND)
        if us[k] >= end:
            return gain, us[i], us[k], 3, hole, best
        if gain <= floor + 1e-6:
            return gain, us[i], us[k], 2, hole, best
        if gain >= target - 1e-6:
            return target, us[i], us[k], 1, hole, target
        best = max(best, gain)
        if trail > 0:
            floor = max(floor, best - trail)
        if 0 < even <= best:
            floor = max(floor, 0.0)
    return np.nan, us[i], 0, 4, hole, best


@njit
def fill(us, bid, ask, decision, end, side, stop, target):
    """Entry on the first quote at least LATENCY after the decision."""
    i = np.searchsorted(us, decision + LATENCY)
    if i >= len(us) or us[i] - decision > STALE or us[i] >= end:
        return np.nan, 0, 0, 0, 0.0
    return follow(us, bid, ask, i, end, side, stop, target)[:5]


def one_at_a_time(decision, exit):
    """What an account with a single position takes: the next decision strictly after the last exit."""
    taken, free = np.zeros(len(decision), bool), -1
    for k in range(len(decision)):
        if decision[k] > free:
            taken[k], free = True, exit[k]
    return taken


def microseconds(stamp):
    return round(stamp.timestamp()) * SECOND


def closing(utc):
    local = pd.Timestamp(utc, tz="UTC").tz_convert(LONDON)
    return microseconds(datetime(local.year, local.month, local.day, 21, tzinfo=LONDON))


def quotes(month, pair="eur_usd"):
    with tempfile.NamedTemporaryFile(suffix=".parquet") as f:
        subprocess.run(["curl", "-sSfL", "--retry", "4", "-m", "300", "-o", f.name, f"{SOURCE}/{pair}/{month.year}_{month.month:02d}.parquet"], check=True)
        ticks = pd.read_parquet(f.name, columns=["bid", "ask"])
    ticks = ticks[(ticks.bid > 0) & (ticks.ask >= ticks.bid)].sort_index(kind="stable")
    assert ticks.index[-1] < pd.Timestamp("2025-01-01")
    return ticks.index.astype("datetime64[us]").astype(np.int64).to_numpy(), ticks.bid.to_numpy(float), ticks.ask.to_numpy(float)


def collect(source, target):
    ledger = pd.read_csv(source)
    ledger["month"] = pd.PeriodIndex(ledger["utc"], freq="M")
    with open(target, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "bucket", "way", "utc", "side", "decision_us", "spread_at_entry"]
                   + [f"{k}_{a}_{b}" for a, b in EXITS for k in ("pips", "path", "entry_us", "exit_us", "hole_seconds")])
        for month in pd.period_range(FIRST, LAST, freq="M"):
            us, bid, ask = quotes(month)
            part = ledger[ledger["month"] == month]
            for row in part.itertuples():
                side, decision, end = 1 if row.side == "long" else -1, microseconds(pd.Timestamp(row.utc, tz="UTC")), closing(row.utc)
                line = []
                for stop, goal in EXITS:
                    pips, entry, leave, path, hole = fill(us, bid, ask, decision, end, side, float(stop), float(goal))
                    line += [round(pips, 2) if 0 < path < 4 else "", PATHS[path], entry or "", leave or "", round(hole, 1)]
                i = np.searchsorted(us, decision + LATENCY)
                spread = round((ask[i] - bid[i]) / PIP, 2) if line[1] != "no entry" else ""
                w.writerow([row.Index, row.bucket, row.way, row.utc, row.side, decision, spread] + line)
            print(month, len(part), len(us), flush=True)


def report(source, ledger="ledger.csv"):
    r = pd.read_csv(source).set_index("id")
    base, keys = pd.read_csv(ledger), ["bucket", "way", "utc", "side"]
    expected = base.loc[base["utc"].str[:7].between(FIRST, LAST), keys]
    if not r.index.is_unique or not r[keys].sort_index().equals(expected):
        raise ValueError("the decisions differ from the ledger: a row is missing, doubled or swapped")
    if not r["decision_us"].eq(r["utc"].map(lambda u: microseconds(pd.Timestamp(u, tz="UTC")))).all():
        raise ValueError("a decision has another time than in the ledger")
    r = r.join(base[["path_10_10"] + [f"pips_{a}_{b}" for a, b in EXITS]].add_prefix("old_"), validate="1:1")
    all_months = pd.period_range(FIRST, LAST, freq="M")
    for bucket, g in sorted(r.groupby("bucket"), key=lambda kv: kv[0] != "triples_dir10"):
        g = g.sort_values("decision_us")
        print(f"\n{bucket}: {len(g):,} decisions, spread at entry median {g['spread_at_entry'].median():.2f} pip, mean {g['spread_at_entry'].mean():.2f}")
        for a, b in EXITS:
            k = f"{a}_{b}"
            paths = g[f"path_{k}"].value_counts().to_dict()
            unresolved = paths.get("unresolved", 0)
            both = g[g[f"path_{k}"].isin(("target", "stop", "time")) & (g["old_path_10_10"] != "no price")]
            week = ((both["decision_us"] // (86_400 * SECOND) + 3) // 7).to_numpy()
            old, new = both[f"old_pips_{k}"].to_numpy(float), both[f"pips_{k}"].to_numpy(float)
            alone = one_at_a_time(both["decision_us"].to_numpy(np.int64), both[f"exit_us_{k}"].to_numpy(float).astype(np.int64))
            text = "   ".join(f"{c:.2f}: {new.mean() - c:+.2f} (t {by_week(new - c, week)[1]:+.1f}), one at a time {new[alone].mean() - c:+.2f} "
                              f"(t {by_week(new[alone] - c, week[alone])[1]:+.1f})" for c in COMMISSIONS)
            print(f"   {a}/{b}: {len(both):,} priced both ways, paths {paths}\n      old prices {old.mean():+.2f}, real quotes {new.mean():+.2f} "
                  f"(difference {old.mean() - new.mean():.2f}, spread, delay and other paths together); after commission {text}")
            if (a, b) != (10, 10):
                continue
            for what, some in (("no entry", g[f"path_{k}"] == "no entry"), ("unresolved", g[f"path_{k}"] == "unresolved"), ("no old price", g["old_path_10_10"] == "no price")):
                if some.any():
                    print(f"      {what}: {g.loc[some, 'utc'].tolist()}")
            late = [u for u, x, p in zip(both["utc"], both[f"exit_us_{k}"], both[f"path_{k}"]) if p == "time" and x - closing(u) > 300 * SECOND]
            print(f"      holes of over 5 minutes inside a trade: {(both[f'hole_seconds_{k}'] > 300).sum()}, closed more than 5 minutes after 21:00: {late}")
            net, month = new[alone] - DECIDES, pd.PeriodIndex(both["utc"][alone], freq="M")
            growth = (1 + pd.Series(0.01 * net / (a + DECIDES), index=month)).groupby(level=0).prod() - 1  # one percent at risk
            idle = [str(m) for m in all_months if m not in growth.index]
            print(f"      one at a time {alone.sum():,} trades, 1% at risk, commission {DECIDES}: {len(growth)} months with trades, without {idle}; "
                  f"below 3% {(growth < 0.03).sum()}, below 0 {(growth < 0).sum()}, mean {growth.mean():+.2%}, best {growth.max():+.1%}, worst {growth.min():+.1%}")
            m, t = by_week(net, week[alone])
            if bucket == "triples_dir10":
                verdict = "BLOCKED, a trade has no exit" if unresolved else "PASS" if m > 0 and t >= 2.5 else "FAIL"
                print(f"      DECIDES: {m:+.3f} pips, t {t:+.2f} -> {verdict}")


def test():
    at = lambda *seconds: np.array(seconds) * SECOND
    us = at(*range(0, 100, 5)).astype(np.int64)
    mid = 1.1 + PIP * np.array([0, 1, 2, 5, 9, 10.2, 3, -4, -9, -9.9, -10.3, -12, 0, 0, 0, 0, 0, 0, 0, 0])
    bid, ask = mid - 0.1 * PIP, mid + 0.1 * PIP
    got = lambda *a: (lambda r: (round(r[0], 6), r[1] / SECOND, r[2] / SECOND, r[3]))(fill(us, bid, ask, *a))
    # long at 5 s pays 1.1 + 1.1 pips; the bid is 9.0 above that at 25 s and 10.2 below at 40 s
    assert got(4 * SECOND, 99 * SECOND, 1, 10.0, 9.0) == (9.0, 5, 25, 1)
    assert got(4 * SECOND, 99 * SECOND, 1, 10.0, 10.0) == (-10.2, 5, 40, 2)
    # short at 5 s gets 1.1 + 0.9; the ask is 9.4 above that at 25 s, so a stop of 9 breaks there and fills at 9.4
    assert got(4 * SECOND, 99 * SECOND, -1, 9.0, 10.0) == (-9.4, 5, 25, 2)
    assert got(4 * SECOND, 99 * SECOND, -1, 10.0, 10.0) == (10.0, 5, 45, 1)
    assert got(4 * SECOND, 20 * SECOND, 1, 10.0, 10.0) == (7.8, 5, 20, 3)
    assert got(5 * SECOND, 99 * SECOND, 1, 50.0, 50.0)[1:] == (10, 0, 4)  # a quote at the decision itself is too early
    # the entry window: a second after the decision and a minute after it count, a millisecond outside does not
    lone = lambda gap: PATHS[fill(np.array([0, gap, 90 * SECOND]), np.ones(3), np.ones(3), 0, 80 * SECOND, 1, 10.0, 10.0)[3]]
    assert [lone(g) for g in (SECOND, 60 * SECOND, 60 * SECOND + 1000)] == ["time", "time", "no entry"]
    assert fill(np.array([0, SECOND - 1000, 5 * SECOND, 90 * SECOND]), np.ones(4), np.ones(4), 0, 80 * SECOND, 1, 10.0, 10.0)[1] == 5 * SECOND
    # a decision at 11:00 after an exit at 10:59:59, 11:00:00 and 11:00:02
    ten, eleven = 36_000 * SECOND, 39_600 * SECOND
    taken = [one_at_a_time(np.array([ten, eleven]), np.array([eleven + d * SECOND, 0]))[1] for d in (-1, 0, 2)]
    assert taken == [True, False, False]
    assert closing("2022-07-01T10:00") == microseconds(pd.Timestamp("2022-07-01T20:00Z"))
    assert closing("2022-01-03T10:00") == microseconds(pd.Timestamp("2022-01-03T21:00Z"))
    print("fills, entry window, open trades, summer time and one position at a time: as they should be")


if __name__ == "__main__":
    test() if sys.argv[1] == "test" else report(sys.argv[2]) if sys.argv[1] == "report" else collect(*sys.argv[1:3])
