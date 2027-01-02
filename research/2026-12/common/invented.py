"""Invented EURUSD minutes for checking code. No real price in here."""
import numpy as np


def rough(seed, first="2011-12-26", last="2019-12-31T20:59", hole=0.002):
    """A random walk in tenths of a pip with quiet spells, holes of a minute and of hours, days off, and jumps.
    Rows are UTC minute, open, high, low, close."""
    rng = np.random.default_rng(seed)
    t = np.arange(*[int(np.datetime64(x, "m").astype(int)) for x in (first, last)])
    t = t[((t // 1440 + 3) % 7 < 5)]
    n = len(t)
    keep = rng.random(n) > hole
    for a in rng.integers(0, n, 300):
        keep[a : a + rng.integers(5, 900)] = False
    for a in rng.integers(0, n // 1440, 20):
        keep[a * 1440 : (a + 1) * 1440] = False
    busy = np.repeat(rng.choice([0.0, 2.0, 6.0, 15.0], n // 30 + 1, p=[0.05, 0.35, 0.4, 0.2]), 30)[:n]
    step = np.rint(rng.normal(size=(n, 4)) * busy[:, None]).astype(np.int64)
    step[rng.integers(0, n, 400), 0] += rng.integers(-150, 150, 400)
    path = 125000 + np.cumsum(step.ravel()).reshape(n, 4)
    path = 80000 + np.abs((path - 80000) % 120000 - 60000)  # folded into a believable range
    return np.column_stack([t, path[:, 0], path.max(1), path.min(1), path[:, 3]])[keep]
