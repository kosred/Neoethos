"""Does a trade that is 5 pips ahead run on more often when the hour before was wide? See PREREG_after5.md.

python3 after5.py <H1 csv: timestamp_ms of the open in UTC, open, high, low, close>   |   python3 after5.py test"""
import sys

import numpy as np
import pandas as pd

from evaluate import by_week

HOUR, SESSIONS, AHEAD = 3_600_000, 20, 5.0


def shares(bars):
    """For each bar: the share of the 20 earlier bars of the same London hour, weekdays only, that were narrower. By time of close."""
    local = pd.to_datetime(bars["timestamp_ms"], unit="ms", utc=True).dt.tz_convert("Europe/London")
    b = pd.DataFrame({"closed": bars["timestamp_ms"] + HOUR, "hour": local.dt.hour, "range": bars["high"] - bars["low"]})[local.dt.dayofweek < 5]
    before = [b.groupby("hour")["range"].shift(k) for k in range(1, SESSIONS + 1)]
    narrower = sum((x < b["range"] - 1e-9).astype(float) for x in before)
    return pd.Series((narrower / SESSIONS).where(before[-1].notna()).to_numpy(), index=b["closed"].to_numpy())


def main(source):
    share, fills = shares(pd.read_csv(source)), pd.read_csv("latency.csv")
    fills["share"] = (fills["decision_us"] // 1000).map(share)
    for bucket in ("triples_dir10", "pairs_dir10"):
        for ex in ("10/10", "10/20"):
            g = fills[(fills["bucket"] == bucket) & (fills["exit"] == ex) & (fills["arm"] == "standing") & (fills["path"] != "no entry")]
            unknown, g = g["share"].isna().sum(), g[g["share"].notna()]
            ahead = g[g["best"] >= AHEAD]
            print(f"\n{bucket} {ex}: {len(g):,} decisions, {unknown} without a range, {len(ahead):,} reached +5")
            parts = {}
            for name, some in (("narrow", ahead["share"] < 1 / 3), ("middle", ahead["share"].between(1 / 3, 2 / 3)), ("wide", ahead["share"] > 2 / 3)):
                p = ahead[some]
                more, week = p["pips"].to_numpy() - AHEAD, ((p["decision_us"] // 86_400_000_000 + 3) // 7).to_numpy()
                parts[name] = more, week
                m, t = by_week(more, week)
                ends = " ".join(f"{k} {v:.1%}" for k, v in p["path"].value_counts(normalize=True).items())
                print(f"   {name}: {len(p)}, from +5 on {m:+.2f} pips (t {t:+.1f}); {ends}")
            low, high = parts["narrow"], parts["wide"]
            # one regression: 1 for wide, 0 for narrow, errors by week
            x = np.r_[np.zeros(len(low[0])), np.ones(len(high[0]))]
            y, week = np.r_[low[0], high[0]], np.r_[low[1], high[1]]
            gap, z = high[0].mean() - low[0].mean(), x - x.mean()
            left = y - np.where(x == 1, high[0].mean(), low[0].mean())
            _, w = np.unique(week, return_inverse=True)
            t = gap * (z @ z) / np.sqrt((np.bincount(w, z * left) ** 2).sum())
            verdict = f" -> {'KEEP' if gap > 0 and t >= 2 else 'DROP'}" if (bucket, ex) == ("triples_dir10", "10/10") else ""
            print(f"   wide minus narrow {gap:+.2f} pips, t {t:+.1f}{verdict}")


def test():
    start = pd.Timestamp("2024-01-01", tz="UTC").value // 1_000_000
    ms = start + HOUR * np.arange(24 * 40)
    wide = np.ones(len(ms))
    at = 24 * 35 + 9  # Monday 5 February 09:00, after 25 earlier weekdays
    wide[at] = 2
    bars = pd.DataFrame({"timestamp_ms": ms, "high": wide, "low": 0.0})
    s = shares(bars)
    assert s[ms[at] + HOUR] == 1.0 and s[ms[at + 1] + HOUR] == 0.0 and np.isnan(s[ms[24 * 25 + 9] + HOUR])
    bars.loc[at + 1:, "high"] = 50.0  # nothing later changes it
    assert shares(bars)[ms[at] + HOUR] == 1.0
    print("rank among the 20 sessions before, nothing later: as it should be")


if __name__ == "__main__":
    test() if sys.argv[1] == "test" else main(sys.argv[1])
