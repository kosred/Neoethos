"""What if a month's bucket is left alone for ever? See PREREG_fixed.md.

python3 fixed.py <data dir> <months dir>                               the frozen test
python3 fixed.py same <data dir> <months dir>                          the ages on the same moments
python3 fixed.py export <data dir> <months dir> <rules.csv> <hours.csv>  January 2016 for a check without prices

Limits of the conditions, members, sides, weights and the cut for high confidence stay as they were in the first month. The bucket
must first give exactly the votes it gave in its own month."""
import csv
import sys
from pathlib import Path

import numpy as np

from bucket import MONTHS_BACK
from evaluate import EXITS, START, by_week
from sure import load

AGES = [(0, 0), (1, 3), (4, 6), (7, 12), (13, 24), (25, 48), (49, 107)]
FIRST = "2016-01"


def frozen(now, rise, run, name, sides, a, b, detail=None):
    """The votes of one month's bucket at every moment from b on, with the limits of the window a..b."""
    votes = np.zeros(now.shape[1] - b)
    for side, trust in sides:
        members = run[f"{name}_{side}_members"]
        said, limits = {}, {}
        for q in np.unique(members):
            c, k = divmod(int(q), 6)
            x, r = now[c, b:], rise[c, b:]
            if k < 2:
                seen = now[c, a:b]
                seen = np.sort(seen[np.isfinite(seen)])
                limit = limits[q] = seen[int((0.8, 0.2)[k] * (len(seen) - 1))]
            with np.errstate(invalid="ignore"):
                yes = (x >= limit if k == 0 else x <= limit if k == 1 else x > 0 if k == 2 else x < 0 if k == 3 else r > 0 if k == 4 else r < 0)
            said[q] = yes & np.isfinite(x)
        on = np.stack([said[m[0]] & said[m[1]] & said[m[-1]] for m in members])
        votes += side * trust @ on.astype(np.uint8)
        if detail is not None:
            detail.append((side, members, limits, trust, on))
    return votes


def one(z, now, rise, runs, names, month, saved, name, m, detail=None):
    """The bucket of month m left alone: its votes from its own first moment on and the cut for high confidence."""
    run, first, y = runs[m], np.datetime64(names[m]), z["y10"]
    calendar = z["at"].astype("datetime64[ms]").astype("datetime64[M]")
    a, b = (int(np.searchsorted(calendar, first - np.timedelta64(k, "M"))) for k in (MONTHS_BACK, 0))
    p = (y[a:b] == 1).sum() / (np.abs(y[a:b]) == 1).sum()
    sides = [(s, (run[f"{name}_{s}_hits"] - p * run[f"{name}_{s}_n"]) / (run[f"{name}_{s}_n"] + 300) * s) for s in (1, -1)]
    votes = frozen(now, rise, run, name, sides, a, b, detail)
    if not np.allclose(votes[: len(run["rows"])], run[f"{name}_votes"], rtol=0, atol=1e-9):
        raise ValueError(f"{names[m]}: the frozen bucket does not repeat its own month")
    size = np.abs(saved[(month >= m - 6) & (month < m)])
    return run, first, votes, np.quantile(size[size > 0], 0.8), b


def main(data, months):
    z, runs, rows, month, _ = load(data, months)
    names = [f.stem for f in sorted(Path(months).glob("20*.npz"))]
    now, rise = np.load(Path(data) / "now.npy", mmap_mode="r"), np.load(Path(data) / "rise.npy", mmap_mode="r")
    at, y, ok = z["at"], z["y10"], z["ok"]
    calendar, week = at.astype("datetime64[ms]").astype("datetime64[M]"), (at // 86_400_000 + 3) // 7
    for name in ("triples_dir10", "pairs_dir10"):
        saved, parts, alone = np.concatenate([r[f"{name}_votes"] for r in runs]), [], None
        for m in range(START, len(runs)):
            _, first, votes, limit, b = one(z, now, rise, runs, names, month, saved, name, m)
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


def same_calendar(data, months):
    """Ages compared on the same moments of 2020 to 2024, where every age up to 48 months exists. One vote per moment and age group."""
    z, runs, rows, month, _ = load(data, months)
    now, rise = np.load(Path(data) / "now.npy", mmap_mode="r"), np.load(Path(data) / "rise.npy", mmap_mode="r")
    at, y = z["at"], z["y10"]
    calendar, week = at.astype("datetime64[ms]").astype("datetime64[M]"), (at // 86_400_000 + 3) // 7
    names, late = [f.stem for f in sorted(Path(months).glob("20*.npz"))], np.flatnonzero(calendar >= np.datetime64("2020-01"))
    for name in ("triples_dir10", "pairs_dir10"):
        saved = np.concatenate([r[f"{name}_votes"] for r in runs])
        total, count = np.zeros((len(AGES), len(at))), np.zeros((len(AGES), len(at)))
        for m in range(START, len(runs)):
            _, _, votes, limit, b = one(z, now, rise, runs, names, month, saved, name, m)
            q = np.flatnonzero((np.abs(votes) > limit) & z["ok"][b:]) + b
            q = q[(calendar[q] >= np.datetime64("2020-01")) & (np.abs(y[q]) == 1)]
            age = (calendar[q] - np.datetime64(names[m])).astype(int)
            for g, (lo, hi) in enumerate(AGES):
                pick = q[(age >= lo) & (age <= hi)]
                total[g, pick] += np.sign(votes[pick - b]) == y[pick]
                count[g, pick] += 1
        print(f"\n{name}, moments of 2020 to 2024 only, each moment once per age group")
        for g, (lo, hi) in enumerate(AGES[:-1]):
            q = late[count[g, late] > 0]
            right, t = by_week(total[g, q] / count[g, q] - 0.5, week[q])
            print(f"   {lo} to {hi} months old: {50 + 100 * right:.1f}% right (t {t:+.1f}, {len(q):,} moments)")
        young, old = (total[a:b].sum(0) / np.maximum(count[a:b].sum(0), 1) for a, b in ((0, 3), (4, 6)))
        both = late[(count[0:3, late].sum(0) > 0) & (count[4:6, late].sum(0) > 0)]
        gap, t = by_week(young[both] - old[both], week[both])
        print(f"   up to 6 months against 13 to 48 months at the same {len(both):,} moments: {100 * gap:+.1f} points (t {t:+.1f})")


def export(data, months, rules, hours):
    """The bucket of 2016-01 for a check without prices: its constants, and what it said at every moment to the end of 2024."""
    z, runs, rows, month, _ = load(data, months)
    now, rise = np.load(Path(data) / "now.npy", mmap_mode="r"), np.load(Path(data) / "rise.npy", mmap_mode="r")
    names, detail = [f.stem for f in sorted(Path(months).glob("20*.npz"))], []
    m, name = names.index(FIRST), "triples_dir10"
    saved = np.concatenate([r[f"{name}_votes"] for r in runs])
    _, _, votes, limit, b = one(z, now, rise, runs, names, month, saved, name, m, detail)
    own, active, lines = len(runs[m]["rows"]), [[] for _ in votes], []
    for side, members, limits, trust, on in detail:
        theirs = np.unpackbits(runs[m][f"{name}_{side}_on"], axis=1)[:, :own].astype(bool)
        if not np.array_equal(on[:, :own], theirs):
            raise ValueError("a strategy spoke at another hour than in the saved month")
        for k in range(len(members)):
            for h in np.flatnonzero(on[k]):
                active[h].append(len(lines))
            lines.append([len(lines), side, *members[k], *(repr(float(limits[q])) if q in limits else "" for q in members[k]), repr(float(trust[k]))])
    with open(rules, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["rule", "side", "a", "b", "c", "limit_a", "limit_b", "limit_c", "weight"])
        w.writerows(lines)
    high, old = np.abs(votes) > limit, np.abs(runs[m][f"{name}_votes"]) > limit
    if not np.array_equal(high[:own], old) or not np.array_equal(np.sign(votes[:own])[old], np.sign(runs[m][f"{name}_votes"])[old]):
        raise ValueError("another decision than in the saved month")
    with open(hours, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["utc", "vote", "high", "priced", "first", "rules"])
        for h, t in enumerate(z["at"][b:].astype("datetime64[ms]").astype("datetime64[m]")):
            w.writerow([t, f"{votes[h]:.12g}", int(high[h]), int(z["ok"][b + h]), z["y10"][b + h], " ".join(map(str, active[h]))])
    print(f"{FIRST}: {len(lines)} strategies, cut {limit!r}, {own} hours of the own month with the same activations and the same {old.sum()} decisions")


if __name__ == "__main__":
    {"same": same_calendar, "export": export}[sys.argv[1]](*sys.argv[2:]) if sys.argv[1] in ("same", "export") else main(*sys.argv[1:3])
