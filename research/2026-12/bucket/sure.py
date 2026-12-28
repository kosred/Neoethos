"""Is the direction right more often when the bucket is surer still? python3 sure.py <data dir> <months dir>

Same votes and same causal limits as evaluate.py (the six months before), only finer at the top. Read months, a description."""
import sys
from pathlib import Path

import numpy as np

from evaluate import START, WAYS, by_week, decide

STEPS = [1, 0.5, 0.2, 0.1, 0.05, 0.02, 0.01]


def surest(votes, month, share):
    """The moments whose vote is in the top `share` of the six months before. Nothing of the own month or later sets the limit."""
    size, out = np.abs(votes), np.zeros(len(votes), bool)
    for m in range(START, month.max() + 1):
        before = size[(month >= m - 6) & (month < m)]
        before = before[before > 0]
        if len(before) >= 50:
            out |= (month == m) & (size > 0) & (size >= np.quantile(before, 1 - share))
    return out


def load(data, months):
    """Labels, monthly runs, and for every searched moment its row, month and week."""
    z = dict(np.load(Path(data) / "labels.npz"))
    runs = [np.load(f) for f in sorted(Path(months).glob("20*.npz"))]
    rows = np.concatenate([r["rows"] for r in runs])
    month = np.repeat(np.arange(len(runs)), [len(r["rows"]) for r in runs])
    return z, runs, rows, month, (z["at"][rows] // 86_400_000 + 3) // 7


def main(data, months):
    z, runs, rows, month, week = load(data, months)
    for name, key in (("pairs_dir10", "y10"), ("triples_dir10", "y10"), ("pairs_dir20", "y20"), ("triples_dir20", "y20")):
        y = z[key][rows]
        for way in WAYS:
            votes = np.concatenate(decide(way, name, runs, z))
            side, cells = np.sign(votes), []
            for share in STEPS:
                q = surest(votes, month, share) & z["ok"][rows] & (np.abs(y) == 1)
                right, t = by_week((side[q] == y[q]) - 0.5, week[q])
                cells.append(f"top {100 * share:.0f}%: {50 + 100 * right:.1f} (n {q.sum()}, t {t:.1f})")
            print(f"{name}, {way}: " + "  ".join(cells))


if __name__ == "__main__":
    main(*sys.argv[1:3])
