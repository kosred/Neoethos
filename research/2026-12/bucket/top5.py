"""The surest moments of EURUSD one by one, for a check by someone else. python3 top5.py <data dir> <months dir> <out.csv>

id is the row of ledger.csv (the same id as in replay.csv, latency.csv and adaptive.csv). limit is the 95th percentile of the vote
sizes of the six months before. The ledger holds the pairs with the `proven` votes, so a moment of pairs/all may have no id. first is what came first at the old prices: 1 for +10, -1 for -10, 2 both in one minute, 0 neither, 3 no price."""
import sys

import numpy as np
import pandas as pd

from evaluate import START, by_week, decide
from sure import load, surest


def main(data, months, out):
    z, runs, rows, month, week = load(data, months)
    ledger = pd.read_csv("ledger.csv").reset_index(names="id")
    ledger["at"] = pd.to_datetime(ledger["utc"]).astype("datetime64[ms]").astype(np.int64)
    parts = []
    for bucket, way in (("triples_dir10", "all"), ("pairs_dir10", "all"), ("pairs_dir10", "proven")):
        votes, y = np.concatenate(decide(way, bucket, runs, z)), z["y10"][rows]
        size, side, limit = np.abs(votes), np.sign(votes).astype(int), np.full(len(votes), np.nan)
        for m in range(START, len(runs)):
            before = size[(month >= m - 6) & (month < m)]
            before = before[before > 0]
            if len(before) >= 50:
                limit[month == m] = np.quantile(before, 0.95)
        q = surest(votes, month, 0.05)
        assert (q == ((size > 0) & (size >= limit))).all()
        parts.append(pd.DataFrame({"bucket": bucket, "votes": way, "at": z["at"][rows], "vote": votes, "limit": limit, "side_": side, "first": y, "priced": z["ok"][rows]})[q])
        clear = z["ok"][rows] & (np.abs(y) == 1)
        fifth = surest(votes, month, 0.2) & clear
        a, b = fifth & q, fifth & ~q
        right = (side == y).astype(float)
        x = a[fifth] - a[fifth].mean()  # one regression inside the top fifth: 1 for the top 5%, errors by week
        left = right[fifth] - np.where(a[fifth], right[a].mean(), right[b].mean())
        _, w = np.unique(week[fifth], return_inverse=True)
        gap = right[a].mean() - right[b].mean()
        t = gap * (x @ x) / np.sqrt((np.bincount(w, x * left) ** 2).sum())
        print(f"{bucket}/{way}: chosen {q.sum()}, without a price {(q & ~z['ok'][rows]).sum()}, both or neither {(q & z['ok'][rows] & ~clear).sum()}, clear {a.sum()}: "
              f"{right[a].mean():.1%} right; the rest of the top fifth {b.sum()}: {right[b].mean():.1%}; difference {100 * gap:+.1f} points (t {t:+.1f})")
    t = pd.concat(parts).merge(ledger[["id", "bucket", "at", "way", "side"]], on=["bucket", "at"], how="left", validate="m:1")
    t["utc"] = pd.to_datetime(t["at"], unit="ms").dt.strftime("%Y-%m-%dT%H:%M")
    print("not in the ledger:", t["id"].isna().sum())
    assert ((t["side"] == "long") == (t["side_"] > 0))[t["id"].notna()].all()
    t["id"] = t["id"].astype("Int64")
    t[["id", "bucket", "votes", "utc", "side_", "vote", "limit", "priced", "first"]].rename(columns={"side_": "side"}).round(9).to_csv(out, index=False, lineterminator="\n")


if __name__ == "__main__":
    main(*sys.argv[1:4])
