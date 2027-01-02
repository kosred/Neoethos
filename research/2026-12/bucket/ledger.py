"""Every high-confidence decision of the EURUSD run, one line each, and what became of it. No new search, nothing chosen.

python3 ledger.py <data dir> <months dir> <out dir>   for triples_dir10 with all votes and pairs_dir10 with proven ones"""
import csv
import sys
from pathlib import Path

import numpy as np

from evaluate import COST, EXITS, START, by_week, decide

CELLS = [("triples_dir10", "all"), ("pairs_dir10", "proven")]


def main(data, months, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    z = dict(np.load(Path(data) / "labels.npz"))
    files = sorted(Path(months).glob("20*.npz"))
    runs = [np.load(f) for f in files]
    rows = np.concatenate([r["rows"] for r in runs])
    month = np.repeat(np.arange(len(runs)), [len(r["rows"]) for r in runs])
    at, ok, y = z["at"][rows], z["ok"][rows], z["y10"][rows]
    week, day = (at // 86_400_000 + 3) // 7, at // 86_400_000
    ledger, by_month = [], []
    for name, way in CELLS:
        votes = np.concatenate(decide(way, name, runs, z))
        size, side = np.abs(votes), np.sign(votes).astype(int)
        limit = np.full(len(rows), np.inf)
        for m in range(START, len(runs)):
            before = size[(month >= m - 6) & (month < m)]
            before = before[before > 0]
            if len(before) >= 50:
                limit[month == m] = np.quantile(before, 0.8)
        q = np.flatnonzero((month >= START) & (side != 0) & (size > limit))
        no_price = q[~ok[q]]
        ledger += [[name, way, str(np.datetime64(int(at[t]), "ms"))[:16], "long" if side[t] > 0 else "short", round(float(size[t]), 5),
                    round(float(limit[t]), 5), "no price"] + [""] * len(EXITS) for t in no_price]
        q = q[ok[q]]
        s, first = side[q], y[q]
        # The prices have five decimals: whole tenths of a pip, so that exactly 1 pip is not above 1 pip.
        pay = np.round(np.where(s > 0, z["pay"][:, 0][:, rows[q]], z["pay"][:, 1][:, rows[q]]).astype(float), 1)
        path = np.where(first == 0, "time", np.where(first == 2, "both in one minute", np.where(first == s, "target", "stop")))
        ten = pay[0]
        print(f"\n{name}, {way}: {len(q):,} trades, {len(no_price)} moments without a price")
        for p in ("target", "stop", "time", "both in one minute"):
            k = path == p
            print(f"   {p:20s} {k.sum():6,}  {k.mean():6.1%}  before costs {ten[k].sum():+9.1f} pips, {ten[k].mean() if k.any() else 0:+6.2f} each, "
                  f"above costs {(ten[k] > COST).sum():,}")
        decided = np.abs(first) == 1
        right = (first[decided] == s[decided]).mean()
        print(f"   10/10 before costs {ten.mean():+.3f} = decided {decided.mean():.1%} x (2 x {right:.2%} - 1) x 10 = "
              f"{decided.mean() * (2 * right - 1) * 10:+.3f}, plus the others {ten[~decided].sum() / len(q):+.3f}")
        print("   before costs by exit, with t by week: " + ", ".join(
            f"{a}/{b} {pay[e].mean():+.2f} (t {by_week(pay[e], week[q])[1]:.1f})" for e, (a, b) in enumerate(EXITS)))
        print("   costs at which it breaks even, 10/10, 10/20, 20/20: " + ", ".join(f"{pay[e].mean():.2f}" for e in range(3)))
        per_day = np.bincount(np.unique(day[q], return_inverse=True)[1])
        opposite = sum(len(set(s[day[q] == d])) == 2 for d in np.unique(day[q]))
        print(f"   days with trades {len(per_day):,}, trades on such a day: median {np.median(per_day):.0f}, most {per_day.max()}, "
              f"days with both sides {opposite}; longs {np.mean(s > 0):.1%}")
        for m in np.unique(month[q]):
            k = month[q] == m
            by_month.append([name, way, files[m].stem, k.sum(), round((first[k & decided] == s[k & decided]).mean(), 4)]
                            + [round(float(pay[e][k].sum() - COST * k.sum()), 1) for e in range(3)])
        for i, t in enumerate(q):
            ledger.append([name, way, str(np.datetime64(int(at[t]), "ms"))[:16], "long" if s[i] > 0 else "short", round(float(size[t]), 5),
                           round(float(limit[t]), 5), path[i]] + [round(float(v), 1) for v in pay[:, i]])
        net = np.array([[r[5], r[6], r[7]] for r in by_month if r[0] == name])
        print(f"   months {len(net)}: above zero after 1 pip at 10/10 {np.mean(net[:, 0] > 0):.0%}, 10/20 {np.mean(net[:, 1] > 0):.0%}, "
              f"20/20 {np.mean(net[:, 2] > 0):.0%}")
        years = np.array([int(files[m].stem[:4]) for m in month[q]])
        print("   by year, right side and 10/10 before costs: " + ", ".join(
            f"{k}: {np.mean(first[(years == k) & decided] == s[(years == k) & decided]):.1%} {ten[years == k].mean():+.2f}" for k in np.unique(years)))
    ledger.sort(key=lambda r: (r[0] != CELLS[0][0], r[2]))
    header = ["bucket", "way", "utc", "side", "confidence", "limit", "path_10_10"] + [f"pips_{a}_{b}" for a, b in EXITS]
    for file, head, lines in (("ledger.csv", header, ledger),
                              ("months.csv", ["bucket", "way", "month", "trades", "right_side", "net_10_10", "net_10_20", "net_20_20"], by_month)):
        with open(out / file, "w", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(head)
            w.writerows(lines)


if __name__ == "__main__":
    main(*sys.argv[1:4])
