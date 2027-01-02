"""The state of the market at every full hour, and how often the votes of the finished searches were right in each. See PREREG_states.md.

python3 states.py table <pair=data dir=months dir=m1 npz> ...     first pairs up to a lone "--", then the pairs that judge
python3 states.py test"""
import sys

import numpy as np

BACK = 65  # full hours, five trading days of 13
QUIET = 60 * 13
NAMES = [f"{way}, {speed}" for way in ("with the trend", "against it", "sideways") for speed in ("lively", "quiet")]


def moved(last, unit):
    """The change of the last five trading days in usual day ranges (five units). Unknown is 0."""
    return np.nan_to_num((last - np.r_[np.full(BACK, np.nan), last[:-BACK]]) / (5 * unit))


def trend(last, unit):
    """1 up, -1 down, 0 sideways: more than one usual day range in five days."""
    move = moved(last, unit)
    return np.where(move > 1, 1, np.where(move < -1, -1, 0)).astype(np.int8)


def speed(unit):
    """The day range now over its own average of the 60 days before."""
    total = np.cumsum(np.r_[0.0, unit])
    k = np.arange(len(unit))
    a = np.maximum(k - QUIET, 0)
    return unit * np.maximum(k - a, 1) / np.where(k > a, total[k] - total[a], unit)


def table(*sources):
    from evaluate import by_week, decide
    from pair import moments
    from sure import load, surest
    groups, here = ([], []), 0
    for s in sources:
        if s == "--":
            here = 1
            continue
        pair, data, months, m1 = s.split("=")
        z, runs, rows, month, week = load(data, months)
        if "unit" in z:
            unit = z["unit"]
        else:  # EURUSD was searched with a fixed 10 pips
            m = np.load(m1)
            at, _, unit = moments(m["ms"], m["high"], m["low"])
            k = np.searchsorted(at, z["at"])
            known = (k < len(at)) & (at[np.minimum(k, len(at) - 1)] == z["at"])
            unit = np.where(known, unit[np.minimum(k, len(at) - 1)], np.nan)
        way, fast = trend(z["last"], unit)[rows], (speed(np.nan_to_num(unit, nan=1e-3)) > 1)[rows]
        for bucket in ("triples_dir10", "pairs_dir10"):
            votes, y = np.concatenate(decide("all", bucket, runs, z)), z["y10"][rows]
            side = np.sign(votes)
            cell = np.where(way == 0, 4, np.where(side == way, 0, 2)) + ~fast
            for share in (0.2, 1):
                q = surest(votes, month, share) & z["ok"][rows] & (np.abs(y) == 1)
                groups[here].append((pair, bucket, share, (side[q] == y[q]) - 0.5, week[q], cell[q]))
    chosen = None
    for bucket in ("triples_dir10", "pairs_dir10"):
        for share in (0.2, 1):
            print(f"\n{bucket}, {'top 20% of confidence' if share < 1 else 'every vote'}")
            for title, group in zip(("found on", "judged on"), groups):
                parts = [g for g in group if g[1:3] == (bucket, share)]
                right, week, cell = (np.concatenate([p[k] for p in parts]) for k in (3, 4, 5))
                line, best = [], (-9.0, None)
                for c, name in enumerate(NAMES):
                    m, t = by_week(right[cell == c], week[cell == c])
                    line.append(f"{name} {50 + 100 * m:.1f} ({(cell == c).sum():,}, t {t:+.1f})")
                    best = max(best, (t, c))
                print(f"   {title} {', '.join(p[0] for p in parts)}: " + "; ".join(line))
                if (bucket, share) == ("triples_dir10", 0.2):
                    if chosen is None:
                        chosen = best[1]
                    else:
                        m, t = by_week(right[cell == chosen], week[cell == chosen])
                        print(f"   the best state of the first pairs is \"{NAMES[chosen]}\", on the others {50 + 100 * m:.1f}% (t {t:+.1f}) -> {'HOLDS' if t >= 2 else 'DOES NOT HOLD'}")


def test():
    unit = np.full(400, 1e-3)
    last = np.r_[np.full(200, 1.0), 1 + 1e-4 * np.arange(200)]  # five units are 50 pips, 65 hours climb 65
    up = trend(last, unit)
    assert up[:251].max() == 0 and (up[260:] == 1).all() and (trend(2 - last, unit)[260:] == -1).all()
    later = last.copy()
    later[300:] = 5
    assert (trend(later, unit)[:300] == up[:300]).all()
    fast = speed(np.r_[np.full(900, 1.0), np.full(100, 2.0)]) > 1 + 1e-9
    assert not fast[:900].any() and fast[900:].all()
    print("up, down, sideways and lively, nothing later used: as they should be")


if __name__ == "__main__":
    test() if sys.argv[1] == "test" else table(*sys.argv[2:])
