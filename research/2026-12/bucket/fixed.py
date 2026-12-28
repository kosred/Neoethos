"""What if a month's bucket is left alone for ever? See PREREG_fixed.md. python3 fixed.py <data dir> <months dir>

Limits of the conditions, members, sides, weights and the cut for high confidence stay as they were in the first month. The bucket
must first give exactly the votes it gave in its own month."""
import sys
from pathlib import Path

import numpy as np

from bucket import MONTHS_BACK
from evaluate import EXITS, START, by_week
from sure import load

AGES = [(0, 0), (1, 3), (4, 6), (7, 12), (13, 24), (25, 48), (49, 107)]
FIRST = "2016-01"


def frozen(now, rise, run, name, sides, a, b):
    """The votes of one month's bucket at every moment from b on, with the limits of the window a..b."""
    votes = np.zeros(now.shape[1] - b)
    for side, trust in sides:
        members = run[f"{name}_{side}_members"]
        said = {}
        for q in np.unique(members):
            c, k = divmod(int(q), 6)
            x, r = now[c, b:], rise[c, b:]
            if k < 2:
                seen = now[c, a:b]
                seen = np.sort(seen[np.isfinite(seen)])
                limit = seen[int((0.8, 0.2)[k] * (len(seen) - 1))]
            with np.errstate(invalid="ignore"):
                yes = (x >= limit if k == 0 else x <= limit if k == 1 else x > 0 if k == 2 else x < 0 if k == 3 else r > 0 if k == 4 else r < 0)
            said[q] = yes & np.isfinite(x)
        on = np.stack([said[m[0]] & said[m[1]] & said[m[-1]] for m in members])
        votes += side * trust @ on.astype(np.uint8)
    return votes


def main(data, months):
    z, runs, rows, month, _ = load(data, months)
    names = [f.stem for f in sorted(Path(months).glob("20*.npz"))]
    now, rise = np.load(Path(data) / "now.npy", mmap_mode="r"), np.load(Path(data) / "rise.npy", mmap_mode="r")
    at, y, ok = z["at"], z["y10"], z["ok"]
    calendar, week = at.astype("datetime64[ms]").astype("datetime64[M]"), (at // 86_400_000 + 3) // 7
    for name in ("triples_dir10", "pairs_dir10"):
        saved, parts, alone = np.concatenate([r[f"{name}_votes"] for r in runs]), [], None
        for m in range(START, len(runs)):
            run, first = runs[m], np.datetime64(names[m])
            a, b = (int(np.searchsorted(calendar, first - np.timedelta64(k, "M"))) for k in (MONTHS_BACK, 0))
            p = (y[a:b] == 1).sum() / (np.abs(y[a:b]) == 1).sum()
            sides = [(s, (run[f"{name}_{s}_hits"] - p * run[f"{name}_{s}_n"]) / (run[f"{name}_{s}_n"] + 300) * s) for s in (1, -1)]
            votes = frozen(now, rise, run, name, sides, a, b)
            if not np.allclose(votes[: len(run["rows"])], run[f"{name}_votes"], rtol=0, atol=1e-9):
                raise ValueError(f"{names[m]}: the frozen bucket does not repeat its own month")
            size = np.abs(saved[(month >= m - 6) & (month < m)])
            limit = np.quantile(size[size > 0], 0.8)
            q = np.flatnonzero((np.abs(votes) > limit) & ok[b:]) + b
            age = (calendar[q] - first).astype(int)
            parts.append((q, np.sign(votes[q - b]), age))
            if names[m] == FIRST:
                alone = parts[-1]
        print(f"\n{name}: every frozen bucket gives exactly its own month again ({len(parts)} months)")
        q, side, age = (np.concatenate(x) for x in zip(*parts))
        clear = np.abs(y[q]) == 1
        for lo, hi in AGES:
            g = clear & (age >= lo) & (age <= hi)
            right, t = by_week((side[g] == y[q[g]]) - 0.5, week[q[g]])
            print(f"   {lo} to {hi} months old: {50 + 100 * right:.1f}% right (t {t:+.1f}, {g.sum():,} votes at {len(np.unique(q[g])):,} moments)")
        q, side, age = (x[alone[2] > 0] for x in alone)
        clear = np.abs(y[q]) == 1
        good = side[clear] == y[q[clear]]
        right, t = by_week(good - 0.5, week[q[clear]])
        m = calendar[q[clear]]
        balance = {k: (good[m == k].sum(), (~good[m == k]).sum()) for k in np.unique(m)}
        won, silent = sum(u > d for u, d in balance.values()), 107 - len(balance)
        verdict = f" -> {'PERSISTS' if t >= 2.5 else 'DOES NOT PERSIST'}" if name == "triples_dir10" else ""
        print(f"   the bucket of {FIRST} left alone until 2024-12: {50 + 100 * right:.1f}% right of {clear.sum():,} (t {t:+.1f}), more right than wrong in {won} of 107 months, silent in {silent}{verdict}")
        for e, (stop, goal) in enumerate(EXITS[:3]):
            gross = np.where(side > 0, z["pay"][e, 0, q], z["pay"][e, 1, q])
            net, t = by_week(gross - 1.0, week[q])
            print(f"      {stop}/{goal}: {gross.mean():+.2f} pips before costs, {net:+.2f} after 1 pip (t {t:+.1f})")


if __name__ == "__main__":
    main(*sys.argv[1:3])
