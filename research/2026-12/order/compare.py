"""Ariadne's screen against mine, row by row, on invented prices only.

python3 compare.py <folder with her hist85.py and path_screen.py>
"""
import sys
import time
from hashlib import sha256
from pathlib import Path
import numpy as np

sys.path[:0] = [sys.argv[1], str(Path(__file__).resolve().parent)]
import path_screen as A
import order as B


def mine(rows):
    return tuple([rows[:, 0]] + [rows[:, i] / 1e5 for i in range(1, 5)])

def compare(name, rows, shift_list, every=1):
    d = A.prepare(rows, sha256(rows.astype("<i8").tobytes()).hexdigest())
    t, ready, x, out = d
    T, even, odd, pips, busy = B.prepare(mine(rows))
    assert np.array_equal(t, T)
    r = np.isfinite(odd).all(1)
    print(name, "starts", len(t), "ready", ready.sum(), "ready agree", np.array_equal(ready, r))
    print("  largest input difference", max(np.abs(x[:, ::2] - even[r]).max(), np.abs(x[:, 1::2] - odd[r]).max()))
    has = busy >= 0
    print("  entries agree", np.array_equal(has, out[:, :, 1] > 0), "minutes", np.array_equal(busy[has], out[:, :, 1][has]),
          "net", np.array_equal(np.rint((pips[has] - 1) * 10).astype(int), out[:, :, 0][has]), "sides", has.sum(), "missing", (~has[:, 0]).sum())
    for k in shift_list:
        a = time.time(); hers = np.array(list(A.screen(d, k))); b = time.time()
        p, h = (pips, busy) if k == 0 else (B.moved(pips, k, np.nan), B.moved(busy, k, -1))
        total, trades = B.screen(t, even, odd, p, h); c = time.time()
        n = hers[:, 6].reshape(4095, 3); net = hers[:, 7].reshape(4095, 3) / 10; ok = hers[:, 8].reshape(4095, 3) > 0
        bad = (n != trades) | (np.abs(net - total) > 1e-6) | (ok != B.clears(total, trades))
        print(f"  shift {k}: {bad.sum()} of {bad.size} rows differ, passes {ok.sum()} / {B.clears(total, trades).sum()}, seconds {b-a:.0f} / {c-b:.0f}", flush=True)
        if bad.any():
            i = np.argwhere(bad)[0]; print("   first:", i, n[tuple(i)], trades[tuple(i)], net[tuple(i)], total[tuple(i)])

if __name__ == "__main__":
    # Her three days, written again from the formula in words: a repeating pattern of changes between -26 and 26.
    t0 = int(np.datetime64("2012-01-02T07:00", "m").astype(int))
    count = 62 + 2 * 1440 + 780
    price, rows = 125000, []
    for i in range(count):
        c = (i * i + 17 * i + 37 * (i // 11)) % 53 - 26
        old, price = price, price + c
        if i != 62 + 120:
            rows.append([t0 - 62 + i, old, max(old, price) + 3, min(old, price) - 2, price])
    rows = np.array(rows, np.int64)
    print("invented", sha256(rows.astype("<i8").tobytes()).hexdigest(), np.array_equal(rows, A.invented()))
    compare("three days", rows, [0])
    # Eight years of prices from a random walk with quiet spells, holes of a minute and of hours, days off, and jumps.
    rng = np.random.default_rng(20)
    t = np.arange(t0 - 480, int(np.datetime64("2019-12-31T20:59", "m").astype(int)) + 1)
    t = t[((t // 1440 + 3) % 7 < 5)]
    n = len(t)
    keep = rng.random(n) > 0.002
    for a in rng.integers(0, n, 300):
        keep[a : a + rng.integers(5, 900)] = False
    for a in rng.integers(0, n // 1440, 20):
        keep[a * 1440 : (a + 1) * 1440] = False
    busy = np.repeat(rng.choice([0.0, 2.0, 6.0, 15.0], n // 30 + 1, p=[0.05, 0.35, 0.4, 0.2]), 30)[:n]
    step = np.rint(rng.normal(size=(n, 4)) * busy[:, None]).astype(np.int64)
    step[rng.integers(0, n, 400), 0] += rng.integers(-150, 150, 400)
    path = 125000 + np.cumsum(step.ravel()).reshape(n, 4)
    path = 80000 + np.abs((path - 80000) % 120000 - 60000)  # folded into a believable range
    rows = np.column_stack([t, path[:, 0], path.max(1), path.min(1), path[:, 3]])[keep]
    rows = rows[(rows[:, 0] >= t0 - 480)]
    compare("eight years", rows, [0] + A.offsets()[:2].tolist())
    print("same shifts", np.array_equal(A.offsets(), B.shifts(418)))
