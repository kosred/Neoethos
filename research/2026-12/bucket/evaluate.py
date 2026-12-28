"""Judges the monthly buckets on the months they had not seen. python3 evaluate.py <data dir> <months dir> <report dir>

Rules in PREREG.md. Three ways to decide at a moment:
  all     every active strategy of this month's bucket votes with its confidence
  top     only the active strategy with the highest confidence speaks
  proven  every strategy picked in the last 24 months that, in the months AFTER it was picked, kept being right more
          often than usual (z of at least 1 over at least 40 moments) votes with the confidence of that later record
The confidence of a moment is the size of the vote; "high" means above the 80th percentile of the six months before, so
nothing later is used. Errors are by week, because hours of one week share their moves."""
import csv
import sys
from pathlib import Path

import numpy as np

COST = 1.0
EXITS = [(10, 10), (10, 20), (20, 20), (5, 10), (8, 16), (15, 15), (10, 15)]
WAYS, START = ["all", "top", "proven"], 12  # the first year only fills the records
BUCKETS = [f"{d}_{t}" for d in ("pairs", "triples") for t in ("dir10", "dir20", "rr12")]


def by_week(x, week):
    """Mean and t when whole weeks are the independent pieces."""
    if len(x) < 30:
        return np.nan, np.nan
    m = x.mean()
    _, w = np.unique(week, return_inverse=True)
    return m, m / np.sqrt((np.bincount(w, x - m) ** 2).sum()) * len(x)


def target(name, z, rows):
    """Per side: the moments that count and those where the price did what the strategies of that side wait for."""
    if name.endswith("rr12"):
        twice = z["twice"] if "twice" in z else z["pay"][1] == 20
        return [(z["ok"][rows], z["ok"][rows] & twice[s][rows]) for s in (0, 1)]
    y = z["y20" if name.endswith("dir20") else "y10"][rows]
    return [(np.abs(y) == 1, y == sign) for sign in (1, -1)]


def same(members):
    """One spelling for a combination: sorted, repeats at the end, so that a b c and c a b share one record."""
    keys = [sorted(set(m)) for m in members.tolist()]
    return [tuple(k + [k[-1]] * (members.shape[1] - len(k))) for k in keys]


def spoken(run, members):
    """When each strategy is active in the month of `run`."""
    every = run["every"]
    out = every[members[:, 0]]
    for column in members.T[1:]:
        out = out & every[column]
    return np.unpackbits(out, axis=1)[:, : len(run["rows"])]


def decide(way, name, runs, z, *, observe=None, rolling_proven=False):
    """Positive votes indicate a rise. Preserve the frozen first-pick clock by default.

    rolling_proven is an unscored reference fix for the EURUSD pairs cross-check.
    An eligible record starts at its earliest pick still in the previous 24 months.
    """
    if rolling_proven and (name, way) != ("pairs_dir10", "proven"):
        raise ValueError("Rolling history is only defined for pairs_dir10/proven")
    votes = [np.zeros(len(r["rows"])) for r in runs]
    if way == "all":
        return [r[f"{name}_votes"] for r in runs]
    if way == "top":
        for v, r in zip(votes, runs):
            best = [np.zeros(len(v)), np.zeros(len(v))]
            for s, sign in enumerate((1, -1)):
                on = np.unpackbits(r[f"{name}_{sign}_on"], axis=1)[:, : len(v)]
                if len(on):
                    best[s] = (on * r[f"{name}_{sign}_score"][:, None]).max(0)
            v[:] = np.where(best[0] == best[1], 0, np.where(best[0] > best[1], best[0], -best[1]))
        return votes
    targets = [target(name, z, r["rows"]) for r in runs]
    for s, sign in enumerate((1, -1)):
        picks = {}  # reference mode only, per sign and canonical membership
        record = {}  # members -> [month it was first picked, moments and wins above the usual, each month since]
        for m, r in enumerate(runs):
            for key in [k for k, v in record.items() if m - v[0] > 24]:
                if rolling_proven:
                    recent = [j for j in picks.pop(key) if j >= m - 24]
                    if recent:
                        first, history = record[key]
                        record[key] = [recent[0], history[recent[0] - first:]]
                        picks[key] = recent
                        continue
                del record[key]
            if record:
                keys = np.array(list(record), np.int64)
                on = spoken(r, keys)
                past = np.array([np.sum(v[1], 0) if v[1] else (0, 0) for v in record.values()], float)
                usual = np.mean([t[s][1].sum() / t[s][0].sum() for t in targets[max(0, m - 24) : m]])
                z_later = past[:, 1] / np.sqrt(np.maximum(past[:, 0], 1) * usual * (1 - usual))
                good = (past[:, 0] >= 40) & (z_later >= 1)
                votes[m] += sign * (past[good, 1] / (past[good, 0] + 300)) @ on[good]
                if observe is not None:
                    observe(m, sign, keys[good], sign * past[good, 1] / (past[good, 0] + 300), on[good])
                base, hit = targets[m][s]
                n = on @ base.astype(float)
                gain = on @ hit.astype(float) - n * hit.sum() / max(base.sum(), 1)
                for v, a, b in zip(record.values(), n, gain):
                    v[1].append((a, b))
            selected = same(r[f"{name}_{sign}_members"])
            if rolling_proven:
                for k in set(selected):
                    picks.setdefault(k, []).append(m)
            fresh = [k for k in selected if k not in record]
            if fresh:
                on = spoken(r, np.array(fresh, np.int64))
                base, hit = targets[m][s]
                n = on @ base.astype(float)
                gain = on @ hit.astype(float) - n * hit.sum() / max(base.sum(), 1)
                for k, a, b in zip(fresh, n, gain):
                    record[k] = [m, [(a, b)]]
    return votes


def main(data, months, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    z = dict(np.load(Path(data) / "labels.npz"))
    files = sorted(Path(months).glob("20*.npz"))
    runs = [np.load(f) for f in files]
    rows = np.concatenate([r["rows"] for r in runs])
    month = np.repeat(np.arange(len(runs)), [len(r["rows"]) for r in runs])
    year = np.array([int(f.stem[:4]) for f in files])[month]
    ok, pay = z["ok"][rows], z["pay"][:, :, rows]
    cost = z["cost"][rows] if "cost" in z else np.full(len(rows), COST)
    week = (z["at"][rows] // 86_400_000 + 3) // 7
    tried = np.sum([r["tried"] for r in runs], 0)
    print(f"{len(files)} months, {files[0].stem} to {files[-1].stem}, {len(rows):,} moments, "
          f"{tried[0] / 1e9:.0f} billion pairs and {tried[1] / 1e9:.0f} billion triples tried\n")
    table = []
    for name in BUCKETS:
        y = z["y20" if name.endswith("dir20") else "y10"][rows]
        for way in WAYS:
            votes = np.concatenate(decide(way, name, runs, z))
            size, side = np.abs(votes), np.sign(votes).astype(int)
            limits = np.full((len(rows), 4), np.inf)
            for m in range(START, len(runs)):
                before = size[(month >= m - 6) & (month < m)]
                before = before[before > 0]
                if len(before) >= 50:
                    limits[month == m] = np.quantile(before, [0.2, 0.4, 0.6, 0.8])
            judged = (month >= START) & ok & (side != 0) & np.isfinite(limits[:, 3])
            fifth = (size[:, None] > limits).sum(1)
            decided = judged & (np.abs(y) == 1)
            cells = []
            for f in range(5):
                q = decided & (fifth == f)
                m, t = by_week((side[q] == y[q]) - 0.5, week[q])
                cells.append(f"{50 + 100 * m:.1f}% (n {q.sum():,}, t {t:.1f})")
                table.append([name, way, "direction", f + 1, "", q.sum(), 50 + 100 * m, t, ""])
            print(f"{name}, {way}: direction right by confidence, low to high\n   " + "  ".join(cells))
            for e, (stop, goal) in enumerate(EXITS):
                gross = np.where(side > 0, pay[e, 0], pay[e, 1])
                net = gross - cost
                q, low = judged & (fifth == 4), judged & (fifth == 0)
                if q.sum() < 30:
                    continue
                m, t = by_week(net[q], week[q])
                years = [net[q & (year == k)].sum() for k in np.unique(year[judged])]
                won = (net[q] > 0).mean()
                print(f"   stop {stop:2d} target {goal:2d}: {m:+.2f} net per trade (t {t:+.1f}), before costs {gross[q].mean():+.2f}, "
                      f"won {won:.1%}, years up {sum(v > 0 for v in years)}/{len(years)}; low confidence {net[low].mean():+.2f}")
                table.append([name, way, f"{stop}/{goal}", 5, won, q.sum(), m, t, sum(v > 0 for v in years)])
            q = judged & (fifth == 4)
            if q.sum() >= 30:
                three = np.mean([np.where(side > 0, pay[e, 0], pay[e, 1]) for e in range(3)], 0) - cost
                m, t = by_week(three[q], week[q])
                years = [three[q & (year == k)].sum() for k in np.unique(year[judged])]
                print(f"   mean of the first three exits: {m:+.2f} net (t {t:+.1f}), years up {sum(v > 0 for v in years)}/{len(years)}")
                table.append([name, way, "first three", 5, "", q.sum(), m, t, sum(v > 0 for v in years)])
        # does a strategy that fitted keep fitting?
        trust, gain, count = [], [], []
        for r in runs:
            for s, sign in enumerate((1, -1)):
                key = f"{name}_{sign}"
                on = np.unpackbits(r[f"{key}_on"], axis=1)[:, : len(r["rows"])].astype(float)
                base, hit = target(name, z, r["rows"])[s]
                rate = r[f"{key}_hits"] / r[f"{key}_n"]
                trust += list(1 - rate if sign < 0 and not name.endswith("rr12") else rate)
                n = on @ base
                gain += list(on @ hit - n * hit.sum() / max(base.sum(), 1))
                count += list(n)
        trust, gain, count = map(np.array, (trust, gain, count))
        edges = np.quantile(trust, [0, 0.2, 0.4, 0.6, 0.8, 1])
        parts = [(trust >= a) & (trust <= b) for a, b in zip(edges, edges[1:])]
        print("   one by one, hit rate while chosen -> above the usual in the next month: " +
              ", ".join(f"{trust[p].mean():.1%} -> {100 * gain[p].sum() / count[p].sum():+.1f}" for p in parts) + "\n")
    with open(out / "table.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["bucket", "way", "what", "confidence_fifth", "won", "n", "value", "t_by_week", "years_up"])
        w.writerows(table)


if __name__ == "__main__":
    main(*sys.argv[1:4])
