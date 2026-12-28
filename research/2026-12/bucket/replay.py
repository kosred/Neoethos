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

SOURCE = "https://huggingface.co/datasets/expected-value/dukascopy-ticks/resolve/main/eur_usd"
LONDON, FIRST, LAST = ZoneInfo("Europe/London"), "2020-04", "2024-12"
LATENCY, STALE = 1.0, 60.0  # seconds from the decision to the order, and the oldest wait for a quote
COMMISSIONS, DECIDES = (0.30, 0.45, 0.65), 0.65  # pips for opening and closing together
PIP = 1e-4


@njit
def fill(sec, bid, ask, start, end, side, stop, target):
    """Entry on the first quote from `start` on, at the side that pays. The target fills at its price once the quote we
    would get reaches it, the stop at the quote that broke it, everything else at the first quote from `end` on.
    Returns pips, seconds of entry and exit, what happened (1 target, 2 stop, 3 time) and the longest hole in the quotes."""
    i = np.searchsorted(sec, start)
    if i >= len(sec) or sec[i] - start > STALE or sec[i] >= end:
        return np.nan, np.nan, np.nan, 0, 0.0
    price, hole = (ask[i] if side > 0 else bid[i]), 0.0
    for k in range(i, len(sec)):
        out = bid[k] if side > 0 else ask[k]
        gain = side * (out - price) / PIP
        if k > i:
            hole = max(hole, sec[k] - sec[k - 1])
        if sec[k] >= end:
            return gain, sec[i], sec[k], 3, hole
        if gain <= -stop + 1e-6:
            return gain, sec[i], sec[k], 2, hole
        if gain >= target - 1e-6:
            return target, sec[i], sec[k], 1, hole
    return np.nan, sec[i], np.nan, 0, hole


def closing(utc):
    local = pd.Timestamp(utc, tz="UTC").tz_convert(LONDON)
    return datetime(local.year, local.month, local.day, 21, tzinfo=LONDON).timestamp()


def quotes(month):
    with tempfile.NamedTemporaryFile(suffix=".parquet") as f:
        subprocess.run(["curl", "-sSfL", "--retry", "4", "-m", "300", "-o", f.name, f"{SOURCE}/{month.year}_{month.month:02d}.parquet"], check=True)
        ticks = pd.read_parquet(f.name, columns=["bid", "ask"])
    ticks = ticks[(ticks.bid > 0) & (ticks.ask >= ticks.bid)].sort_index(kind="stable")
    assert ticks.index[-1] < pd.Timestamp("2025-01-01")
    return ticks.index.astype("datetime64[us]").astype(np.int64).to_numpy() / 1e6, ticks.bid.to_numpy(float), ticks.ask.to_numpy(float)


def collect(source, target):
    ledger = pd.read_csv(source)
    ledger["month"] = pd.PeriodIndex(ledger["utc"], freq="M")
    with open(target, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "bucket", "way", "utc", "side", "spread_at_entry"] + [f"{k}_{a}_{b}" for a, b in EXITS for k in ("pips", "path", "minutes", "hole_seconds")])
        for month in pd.period_range(FIRST, LAST, freq="M"):
            sec, bid, ask = quotes(month)
            part = ledger[ledger["month"] == month]
            for row in part.itertuples():
                side, start, end = 1 if row.side == "long" else -1, pd.Timestamp(row.utc, tz="UTC").timestamp() + LATENCY, closing(row.utc)
                i, line = np.searchsorted(sec, start), []
                for stop, goal in EXITS:
                    pips, a, b, path, hole = fill(sec, bid, ask, start, end, side, float(stop), float(goal))
                    line += [round(pips, 2) if path else "", ("none", "target", "stop", "time")[path], round((b - a) / 60, 2) if path else "", round(hole, 1)]
                w.writerow([row.Index, row.bucket, row.way, row.utc, row.side, round((ask[i] - bid[i]) / PIP, 2) if line[1] != "none" else ""] + line)
            print(month, len(part), len(sec), flush=True)


def one_at_a_time(t, minutes):
    """The decisions an account with a single position would have taken: the next one strictly after the last exit."""
    taken, free = np.zeros(len(t), bool), -np.inf
    for k in range(len(t)):
        if t[k] > free:
            taken[k], free = True, t[k] + LATENCY / 60 + minutes[k]
    return taken


def report(source, ledger="ledger.csv"):
    r = pd.read_csv(source).set_index("id")
    r = r.join(pd.read_csv(ledger)[["path_10_10"] + [f"pips_{a}_{b}" for a, b in EXITS]].add_prefix("old_"))
    for bucket, g in sorted(r.groupby("bucket"), key=lambda kv: kv[0] != "triples_dir10"):
        g = g.sort_values("utc")
        lost = g[(g["path_10_10"] == "none") | (g["old_path_10_10"] == "no price")]
        both = g.drop(lost.index)
        when = pd.to_datetime(both["utc"])
        week = ((when - pd.Timestamp("1969-12-29")).dt.days // 7).to_numpy()
        month = when.dt.to_period("M")
        print(f"\n{bucket}: {len(both):,} decisions priced both ways, {len(lost)} not: {lost['utc'].tolist()}")
        print(f"   spread at entry: median {both['spread_at_entry'].median():.2f} pip, mean {both['spread_at_entry'].mean():.2f}; "
              f"holes of over 5 minutes inside a 10/10 trade: {(both['hole_seconds_10_10'] > 300).sum()}")
        for a, b in EXITS:
            k = f"{a}_{b}"
            old, new = both[f"old_pips_{k}"].to_numpy(float), both[f"pips_{k}"].to_numpy(float)
            alone = one_at_a_time((when.astype("int64") // 60_000_000_000).to_numpy(float) if when.dt.unit == "ns" else
                                  (when - pd.Timestamp("1970-01-01")).dt.total_seconds().to_numpy() / 60, both[f"minutes_{k}"].to_numpy(float))
            text = "   ".join(f"{c:.2f}: {new.mean() - c:+.2f} (t {by_week(new - c, week)[1]:+.1f}), one at a time {new[alone].mean() - c:+.2f} "
                              f"(t {by_week(new[alone] - c, week[alone])[1]:+.1f})" for c in COMMISSIONS)
            print(f"   {a}/{b}: old prices {old.mean():+.2f}, real quotes {new.mean():+.2f} (cost of the quotes {old.mean() - new.mean():.2f}); after commission {text}")
            if (a, b) == (10, 10):
                net = new - DECIDES
                share = pd.Series(0.01 * net[alone] / (a + DECIDES), index=month[alone])  # one percent of the account at risk
                growth = (1 + share).groupby(level=0).prod() - 1
                growth = growth.reindex(pd.period_range(FIRST, LAST, freq="M"), fill_value=0.0)
                print(f"      one at a time {alone.sum():,} trades, 1% at risk, commission {DECIDES}: months above 0 {np.mean(growth > 0):.0%}, "
                      f"at 3% or more {np.mean(growth >= 0.03):.0%}, mean {growth.mean():+.2%}, worst {growth.min():+.1%}")
                m, t = by_week(net[alone], week[alone])
                if bucket == "triples_dir10":
                    print(f"      DECIDES: {m:+.3f} pips, t {t:+.2f} -> {'PASS' if m > 0 and t >= 2.5 else 'FAIL'}")


def test():
    sec = np.arange(0, 100.0, 5)
    mid = 1.1 + PIP * np.array([0, 1, 2, 5, 9, 10.2, 3, -4, -9, -9.9, -10.3, -12, 0, 0, 0, 0, 0, 0, 0, 0])
    bid, ask = mid - 0.1 * PIP, mid + 0.1 * PIP
    # long at 5 s pays 1.1 + 1.1 pips; the bid is 9.0 above that at 25 s and 10.2 below at 40 s
    assert np.allclose(fill(sec, bid, ask, 4.0, 99.0, 1, 10.0, 9.0)[:4], (9.0, 5, 25, 1))
    assert np.allclose(fill(sec, bid, ask, 4.0, 99.0, 1, 10.0, 10.0)[:4], (-10.2, 5, 40, 2))
    # short at 5 s gets 1.1 + 0.9; the ask is 9.4 above that at 25 s, so a stop of 9 breaks there and fills at 9.4
    assert np.allclose(fill(sec, bid, ask, 4.0, 99.0, -1, 9.0, 10.0)[:4], (-9.4, 5, 25, 2))
    assert np.allclose(fill(sec, bid, ask, 4.0, 99.0, -1, 10.0, 10.0)[:4], (10.0, 5, 45, 1))
    assert np.allclose(fill(sec, bid, ask, 4.0, 20.0, 1, 10.0, 10.0)[:4], (7.8, 5, 20, 3))
    assert fill(sec, bid, ask, 200.0, 300.0, 1, 10.0, 10.0)[3] == 0 and fill(sec, bid, ask, 4.0, 5.0, 1, 10.0, 10.0)[3] == 0
    assert one_at_a_time(np.array([0.0, 30, 60, 61]), np.array([45.0, 5, 0.5, 9])).tolist() == [True, False, True, True]
    assert closing("2022-07-01T10:00") == pd.Timestamp("2022-07-01T20:00Z").timestamp()
    assert closing("2022-01-03T10:00") == pd.Timestamp("2022-01-03T21:00Z").timestamp()
    print("fills, latency, summer time and one position at a time: as they should be")


if __name__ == "__main__":
    test() if sys.argv[1] == "test" else report(sys.argv[2]) if sys.argv[1] == "report" else collect(*sys.argv[1:3])
