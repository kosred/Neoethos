"""A bucket of strategies for every month, brute force and no learning.

For each month: turn every indicator into six yes/no conditions with limits from the 36 months before it, try every
condition alone and every pair (and the best pairs with every third condition), keep the ones that fitted in EACH of the
three years, up to 100 per side that do not say the same thing twice, and let only them vote in that month.

python3 bucket.py <data dir> <out dir> [first month] [last month] [--plant] [--cross] [--states]
With --cross every pair has one condition of the last chart in columns.txt and one of the others.
With --states there are three buckets a month, filled from the hours of a climbing, a sideways and a falling market (states.py).
Writes one npz per month: votes and strategies. evaluate.py judges."""
import ctypes
import sys
import time
from pathlib import Path

import numpy as np
from numba import njit, prange

from states import trend

HERE = Path(__file__).parent
MONTHS_BACK, KEEP, PER_SIDE, MIN_N, MIN_THIRD, SAME, REUSE = 36, 20_000, 100, 150, 30, 0.5, 10
KINDS = ["high", "low", "above 0", "below 0", "rising", "falling"]
ITEM = np.dtype([("s", "f4"), ("i", "i4"), ("j", "i4")])
# label: (rows that count, hit), and the output lists used: (label, 0 above / 1 below its usual rate, vote)
TARGETS = {"dir10": [(0, 0, 1), (0, 1, -1)], "dir20": [(1, 0, 1), (1, 1, -1)], "rr12": [(2, 0, 1), (3, 0, -1)]}


def words(rows):
    return -(-rows // 512) * 8


@njit(parallel=True, cache=True)
def conditions(now, rise, slot, n_words, a, b, end):
    """Bits over the window a..b (each year padded apart), and yes/no over b..end. A condition true in under 2% or over
    60% of the window is left empty."""
    C = now.shape[0]
    bits = np.zeros((6 * C, n_words), np.uint64)
    later = np.zeros((6 * C, end - b), np.uint8)
    count = np.zeros(6 * C, np.int64)
    for c in prange(C):
        x, r = now[c, a:end], rise[c, a:end]
        seen = x[: b - a]
        seen = np.sort(seen[np.isfinite(seen)])
        if len(seen) < 0.5 * (b - a) or seen[0] == seen[-1]:
            continue
        low, high = seen[int(0.2 * (len(seen) - 1))], seen[int(0.8 * (len(seen) - 1))]
        for k in range(6):
            yes = np.zeros(end - a, np.bool_)
            for t in range(end - a):
                v = x[t]
                if not np.isfinite(v):
                    continue
                yes[t] = (v >= high, v <= low, v > 0, v < 0, r[t] > 0, r[t] < 0)[k]
            n = yes[: b - a].sum()
            if n < 0.02 * (b - a) or n > 0.6 * (b - a):
                continue
            q = 6 * c + k
            count[q] = n
            for t in range(b - a):
                if yes[t] and slot[t] >= 0:
                    s = slot[t]
                    bits[q, s >> 6] |= np.uint64(1) << np.uint64(s & 63)
            later[q] = yes[b - a:]
    return bits, later, count


def pack(mask, slot, n_words):
    out = np.zeros(n_words * 64, np.uint8)
    out[slot[mask]] = 1
    return np.packbits(out, bitorder="little").view(np.uint64)


@njit(cache=True)
def popcount(x):
    n = 0
    for v in x:
        while v:
            v &= v - np.uint64(1)
            n += 1
    return n


@njit(cache=True)
def choose(members, bits, limit, same, reuse):
    """Best first; skip what agrees with one already in on over `same` of their moments, or uses a condition too often."""
    W = bits.shape[1]
    kept, rows, sizes = [], np.zeros((limit, W), np.uint64), np.zeros(limit, np.int64)
    used = np.zeros(len(bits), np.int64)
    for q in range(len(members)):
        m = members[q]
        if used[m].max() >= reuse:
            continue
        row = bits[m[0]].copy()
        for c in m[1:]:
            row &= bits[c]
        size, ok = popcount(row), True
        for k in range(len(kept)):
            both = popcount(row & rows[k])
            if both > same * (size + sizes[k] - both):
                ok = False
                break
        if not ok:
            continue
        rows[len(kept)], sizes[len(kept)] = row, size
        for k in range(len(m)):
            if not (m[:k] == m[k]).any():
                used[m[k]] += 1
        kept.append(q)
        if len(kept) == limit:
            break
    return np.array(kept, np.int64), rows[: len(kept)]


def scan(lib, bits, cut, base, hit, rate, left=None, split=0):
    w = bits.shape[1] // 8
    out, count = np.zeros((8, KEEP), ITEM), np.zeros(8, np.int32)
    ptr = lambda x: None if x is None else x.ctypes.data_as(ctypes.c_void_p)
    tried = lib.scan(ptr(bits), len(bits), w, ptr(cut), ptr(base), ptr(hit), ptr(rate), MIN_N, MIN_THIRD, KEEP,
                     ptr(left), 0 if left is None else len(left), split, 2, ptr(out), ptr(count))
    return [out[q, : count[q]] for q in range(8)], tried


def aligned(x):
    raw = np.empty(x.nbytes + 64, np.uint8)
    start = -raw.ctypes.data % 64
    y = raw[start : start + x.nbytes].view(x.dtype).reshape(x.shape)
    y[:] = x
    return y


def search(lib, now, rise, label, edge, end, border, inside=None):
    """The bucket of one month. `inside` keeps only the hours of one state of the market: only they count in the past, only in them it votes."""
    a, b = edge[0], edge[3]
    counted = np.ones(b - a, bool) if inside is None else inside[a:b]
    size = [int(counted[edge[k] - a : edge[k + 1] - a].sum()) for k in range(3)]
    w = [words(n) for n in size]
    slot = np.full(b - a, -1)
    slot[counted] = np.concatenate([64 * sum(w[:k]) + np.arange(size[k]) for k in range(3)])
    cut = np.cumsum([0] + w).astype(np.int32) // 8
    bits, later, count = conditions(now, rise, slot, sum(w), a, b, end)
    if inside is not None:
        later[:, ~inside[b:end]] = 0
    live = np.flatnonzero(count)
    _, one = np.unique(bits[live].view(f"V{8 * bits.shape[1]}").ravel(), return_index=True)
    live = np.sort(live[one])
    every = np.packbits(later, axis=1) if inside is None else None  # all conditions in this month, for strategies picked earlier
    bits, later = aligned(bits[live]), later[live]
    base = aligned(np.stack([pack(q[a:b] & counted, slot, sum(w)) for q, _ in label]))
    hit = aligned(np.stack([pack(h[a:b] & counted, slot, sum(w)) for _, h in label]))
    third = [np.flatnonzero(counted[edge[k] - a : edge[k + 1] - a]) + edge[k] for k in range(3)]
    rate = np.array([[h[t].sum() / q[t].sum() for t in third] for q, h in label], np.float32)
    pairs, tried = scan(lib, bits, cut, base, hit, rate, split=int(np.searchsorted(live, 6 * border)))
    left = np.concatenate([np.stack([p["i"], p["j"]], 1)[:500] for p in pairs]).astype(np.int32).copy()
    triples, tried3 = scan(lib, bits, cut, base, hit, rate, left)
    result = {"tried": np.array([tried, tried3])}
    if inside is None:
        result["every"] = every
    for depth, lists in (("pairs", pairs), ("triples", triples)):
        for name, wanted in TARGETS.items():
            votes, active = np.zeros(end - b), np.zeros((2, end - b), np.int32)
            for l, below, side in wanted:
                found = lists[2 * l + below]
                members = np.stack([found["i"], found["j"]], 1).astype(np.int64)
                if depth == "triples":
                    members = np.concatenate([left[found["i"]], found["j"][:, None]], 1).astype(np.int64)
                kept, rows = choose(members, bits, PER_SIDE, SAME, REUSE)
                n = np.array([popcount(r & base[l]) for r in rows])
                h = np.array([popcount(r & hit[l]) for r in rows])
                p = label[l][1][a:b][counted].sum() / label[l][0][a:b][counted].sum()
                trust = (h - p * n) / (n + 300) * (-1 if below else 1)  # how much better than usual, held back when rare
                on = np.ones((len(kept), end - b), np.uint8)
                for column in members[kept].T:
                    on &= later[column]
                votes += side * trust @ on
                active[0 if side > 0 else 1] = on.sum(0)
                result |= {f"{depth}_{name}_{side}_members": live[members[kept]], f"{depth}_{name}_{side}_n": n,
                           f"{depth}_{name}_{side}_hits": h, f"{depth}_{name}_{side}_score": found["s"][kept],
                           f"{depth}_{name}_{side}_on": np.packbits(on, axis=1)}
            result |= {f"{depth}_{name}_votes": votes, f"{depth}_{name}_active": active}
    note = f"{len(live):,} conditions, {tried / 1e9:.2f}+{tried3 / 1e9:.2f} billion tried, worst-year z of the best {pairs[0]['s'][0]:.2f}"
    return result, note


def main(data, out, first="2015-01", last="2024-12", plant=False, cross=False, states=False):
    data, out = Path(data), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    lib = ctypes.CDLL(str(data / "scan.so"))
    lib.scan.restype = ctypes.c_int64
    z = np.load(data / "labels.npz")
    now, rise = np.load(data / "now.npy"), np.load(data / "rise.npy")
    ok, y10, y20 = z["ok"], z["y10"], z["y20"]
    charts = [c.split("|")[0] for c in (data / "columns.txt").read_text().split("\n")]
    border = charts.index(charts[-1]) if cross else 0
    twice = z["twice"] if "twice" in z else z["pay"][1] == 20  # the target at twice the stop was reached first
    label = [(np.abs(y10) == 1, y10 == 1), (np.abs(y20) == 1, y20 == 1), (ok, ok & twice[0]), (ok, ok & twice[1])]
    groups = {None: None}
    if states:
        now_is = trend(z["last"], z["unit"])
        groups = {name: now_is == value for name, value in (("up", 1), ("sideways", 0), ("down", -1))}
    if plant:  # an invented indicator, right a little more often than not, to see that the search finds it
        rng = np.random.default_rng(5)
        truth = np.where(np.abs(y10) == 1, y10, rng.choice([-1, 1], len(y10)))
        right, speaks = (0.65, 0.5) if states else (0.60, 0.15)
        said = np.where(rng.random(len(y10)) < right, truth, -truth) * (rng.random(len(y10)) < speaks)
        if states:  # right while the market climbs, just as wrong while it falls, silent sideways
            said = said * trend(z["last"], z["unit"])
        now[0], rise[0] = said, 0
    month = z["at"].astype("datetime64[ms]").astype("datetime64[M]")
    months = lambda n: np.timedelta64(n, "M")
    for m in np.arange(np.datetime64(first), np.datetime64(last) + months(1)):
        if (out / f"{m}.npz").exists():
            continue
        started = time.time()
        edge = [int(np.searchsorted(month, m - months(MONTHS_BACK - 12 * k))) for k in range(4)]
        end = int(np.searchsorted(month, m + months(1)))
        result, notes = {"rows": np.arange(edge[3], end)}, []
        for state, inside in groups.items():
            found, note = search(lib, now, rise, label, edge, end, border, inside)
            notes.append(note)
            for key, value in found.items():
                if state is None:
                    result[key] = value
                elif key.endswith("_votes"):  # every state votes only in its own hours
                    result[key] = result.get(key, 0) + value
                elif key.endswith("_members") or key == "tried":
                    result[f"{key}_{state}"] = value
        np.savez_compressed(out / f"{m}.npz", **result)
        print(f"{m}: {'; '.join(notes)}, {time.time() - started:.0f}s", flush=True)


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    main(*args, plant="--plant" in sys.argv, cross="--cross" in sys.argv, states="--states" in sys.argv)
