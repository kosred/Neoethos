"""PR #62, review 6524651636 and comment 8134222271. Rejection only.

Run path_screen.py with no arguments for synthetic checks. No file reader.
After independent audit only, supply separated 2012-19 minute arrays to
prepare, then write every row from screen(data) as CSV. Rows are in mask
order, bits low to high by window then volatility, timing, reversal.
Never pool feeds. Intersect passing (mask, top_pct) keys. If none, stop.
For a nonempty intersection only, refit screen(data, shift) on both feeds
for each shift in offsets(). Compare intersection sizes, counting ties
against us. This deliberately in-sample screen cannot establish an edge.
"""
from datetime import date
from hashlib import sha256
from itertools import takewhile

import numpy as np

from hist85 import schedule, settle

WINDOWS = (5, 15, 30, 60)
WEEK = 5 * 52
TOP = (10, 5, 2)
MASKS = range(1, 4096)
FIELDS = ("mask", "top_pct", "cutoff", "selected", "missing", "overlap",
          "trades", "net_tenths", "passes")


def offsets():
    # 417 full London weeks plus Monday and Tuesday. Pad the final 3 days.
    return np.random.default_rng(1).choice(np.arange(8, 418-8+1), 200, replace=False)


def as_ticks(prices):
    """Round raw EURUSD prices before differencing, nearest 0.1 pip."""
    if not np.all(np.isfinite(prices) & (prices > 0) & (prices < 100)):
        raise ValueError("invalid EURUSD price")
    return np.rint(prices * 100000).astype(np.int64)


def group(r):
    """One row per window of integer changes, oldest first. Even/odd pairs."""
    travel = np.abs(r).sum(1).clip(min=1)
    energy = (r*r).sum(1)
    n = r.shape[1]
    # Integer weights divided by n-1 implement linspace(-1, 1, n).
    w = 2*np.arange(n) - (n-1)
    turns = (r[:, :-1] * r[:, 1:]) < 0
    return np.column_stack((
        np.sqrt(energy/n)/10, (r*np.abs(r)).sum(1)/energy.clip(min=1),
        (np.abs(r) @ w)/((n-1)*travel), (r @ w)/((n-1)*travel),
        turns.mean(1), (np.diff(r, axis=1)*turns).sum(1)/travel,
    ))


def features(bars, times):
    m = bars[:, 0]
    start = m.searchsorted(times-62)
    end = np.minimum(start+60, len(m)-1)
    ready = (end == start+60) & (m[end] == times-2)
    # Strictly increasing integer minute stamps guarantee continuity.
    closes = bars[start[ready, None] + np.arange(61), 4]
    r = np.diff(closes, axis=1)
    return ready, np.column_stack([group(r[:, -w:]) for w in WINDOWS])


def payoffs(bars, grid):
    """Full grid, including entries without ready features. Delay 0 = missing."""
    m = bars[:, 0]
    out = np.zeros((len(grid), 2, 2), dtype=np.int64)
    for i, j in enumerate(m.searchsorted(grid[:, 0])):
        t, span = map(int, grid[i, :2])
        if j == len(m) or m[j] != t:
            continue
        rows = bars[j:j+span].tolist()
        for side, sign in enumerate((1, -1)):
            gross, _, _, _, release = settle(rows, t, span, sign, rows[0][1])
            if gross is None:
                raise ValueError(f"unresolved position at {t}")
            out[i, side] = gross-10, release-t
    return out


def prepare(bars, expected_hash):
    """Integer UTC minute and OHLC ticks, sorted, unique, physically bounded."""
    if bars.dtype != np.int64 or bars.ndim != 2 or bars.shape[1] != 5 or not len(bars):
        raise ValueError("expected int64 [minute, open, high, low, close]")
    lo, hi = np.array(["2012-01-01", "2020-01-01"], dtype="datetime64[m]").astype(int)
    m = bars[:, 0]
    if not (lo <= m[0] <= m[-1] < hi and np.all(m[1:] > m[:-1])):
        raise ValueError("invalid dates or order")
    px = bars[:, 1:]
    if (np.any(px <= 0) or np.any(px >= 10000000)
            or np.any(px.max(1) != bars[:, 2]) or np.any(px.min(1) != bars[:, 3])):
        raise ValueError("invalid OHLC")
    digest = sha256(bars.astype("<i8", copy=False).tobytes(order="C")).hexdigest()
    if digest != expected_hash:
        raise ValueError(f"check input hash {digest}")
    stop = date(2020, 1, 1).toordinal()
    grid = np.array(list(takewhile(lambda s: s[2] < stop, schedule())))
    ready, x = features(bars, grid[:, 0])
    return grid[:, 0], ready, x, payoffs(bars, grid)


def labels(y, ready, shift):
    # Shift labels and release delays, never the predictor or its availability.
    padded = np.pad(y, ((0, -len(y) % WEEK), (0, 0), (0, 0)))
    return np.roll(padded, int(shift)*WEEK, axis=0)[:len(y)][ready]


def fit(x, y):
    valid = (y[:, :, 1] > 0).all(1)
    n = valid.sum()
    if not n:
        raise ValueError("no complete labels")
    net = y[valid, :, 0] / 10
    base = net.mean(1)
    diff = (net[:, 0] - net[:, 1])/2
    even, odd = x[:, ::2], x[:, 1::2]
    even = even - even[valid].mean(0)
    design = []
    for a, target in ((even, base-base.mean()), (odd, diff)):
        scale = np.sqrt(np.mean(a[valid]**2, axis=0))
        z = a / np.where(scale > 0, scale, 1.)
        v = z[valid]
        design.append((z, v.T @ v + 0.1*n*np.eye(v.shape[1]), v.T @ target))
    return base.mean(), design


def predict(model, mask):
    intercept, design = model
    cols = np.flatnonzero(mask & (1 << np.arange(12)))
    def score(z, gram, rhs):
        return z[:, cols] @ np.linalg.solve(gram[np.ix_(cols, cols)], rhs[cols])
    mean, direction = (score(*part) for part in design)
    return intercept + mean + np.abs(direction), direction


def execute(t, y, rank, direction, cut):
    signal = (rank > cut) & (direction != 0)
    side = (direction < 0).astype(int)
    net, delay = y[np.arange(len(t)), side].T
    ids = np.flatnonzero(signal & (delay > 0))
    missing = int(signal.sum()) - len(ids)
    until, trades, total = -1, 0, 0
    for i in ids:
        if t[i] >= until:
            until = t[i] + delay[i]
            trades += 1
            total += int(net[i])
    passed = total >= 8800 and 10*total >= 67*trades
    return len(ids)+missing, missing, len(ids)-trades, trades, total, int(passed)


def screen(data, shift=0):
    times, ready, x, outcomes = data
    t = times[ready]
    y = labels(outcomes, ready, shift)
    model = fit(x, y)
    for mask in MASKS:
        rank, direction = predict(model, mask)
        cuts = np.percentile(rank, [90, 95, 98], method="linear")
        for pct, cut in zip(TOP, cuts):
            yield (mask, pct, float(cut), *execute(t, y, rank, direction, cut))


def joint(left, right):
    def passing(rows):
        keys = set()
        for mask in MASKS:
            for pct in TOP:
                row = next(rows, None)
                if row is None or row[:2] != (mask, pct) or row[-1] not in (0, 1):
                    raise ValueError("incomplete or misordered results")
                if row[-1]:
                    keys.add((mask, pct))
        if next(rows, None) is not None:
            raise ValueError("extra results")
        return keys
    return passing(iter(left)) & passing(iter(right))


def shift_p(observed, counts):
    if observed <= 0 or len(counts) != 200:
        raise ValueError("stop at zero or supply all 200 paired counts")
    return (1 + sum(n >= observed for n in counts))/201


def invented():
    """Deterministic 3-day comparison vector, no randomness or file access."""
    t0 = int(np.datetime64("2012-01-02T07:00", "m").astype(int))
    minutes = np.arange(t0-62, t0+2*1440+780, dtype=np.int64)
    i = minutes - minutes[0]
    change = ((i*i + 17*i + 37*(i//11)) % 53) - 26
    close = 125000 + np.cumsum(change)
    op = close - change
    rows = np.column_stack((minutes, op, np.maximum(op, close)+3,
                            np.minimum(op, close)-2, close))
    return rows[minutes != t0+120]


def tests():
    if not __debug__:
        raise RuntimeError("fixtures need assertions")
    a = [1, 1, -1, 0, 0]
    b = [1, 1, 0, 0, -1]
    result = group(10*np.array([a, b, [-v for v in a], [0]*5]))
    expected = [[np.sqrt(.6), 1/3, -.5, -.5, .25, -2/3],
                [np.sqrt(.6), 1/3, -1/6, -5/6, 0, 0],
                [np.sqrt(.6), -1/3, -.5, .5, .25, 2/3], [0]*6]
    np.testing.assert_allclose(result, expected, atol=1e-14)
    assert as_ticks(np.array([1.1010099999, 1.1010100001])).tolist() == [110101]*2
    shifts = offsets()
    assert len(set(shifts)) == 200 and shifts.min() >= 8 and shifts.max() <= 410
    rows = invented()
    digest = sha256(rows.astype("<i8").tobytes()).hexdigest()
    data = prepare(rows, digest)
    times, ready, x, outcomes = data
    assert len(times) == 108524 and ready[8] and not outcomes[8].any()
    assert not ready[9] and outcomes[9].any()
    assert not ready[12] and ready[13]
    assert np.all(outcomes[0, :, 1] > 0)
    shifted = labels(outcomes, np.ones_like(ready), 8)
    np.testing.assert_array_equal(shifted[8*WEEK:9*WEEK], outcomes[:WEEK])
    assert not shifted[:8*WEEK].any()
    for bad in (rows[::-1], rows[:1]+np.array([10**7,0,0,0,0])):
        try:
            prepare(bad, sha256(bad.astype("<i8").tobytes()).hexdigest())
        except ValueError:
            pass
        else:
            raise AssertionError("invalid input accepted")
    # Change every close after the last allowed one for the very first slot.
    alt = rows.copy()
    alt[61:, 1:] += 30
    _, check = features(alt, times[:1])
    np.testing.assert_array_equal(check[0], x[0])
    y = labels(outcomes, ready, 0)
    model = fit(x, y)
    valid = (y[:, :, 1] > 0).all(1)
    assert valid.sum() == len(x)-1
    # Compare normal equations with a separate augmented least squares fit.
    for mask in (1, 7, 1365, 4095):
        cols = [i for i in range(12) if mask & (1 << i)]
        rank, direction = predict(model, mask)
        v = y[valid, :, 0] / 10
        for bit, target, actual in (
                (0, v.mean(1), rank-np.abs(direction)),
                (1, (v[:, 0]-v[:, 1])/2, direction)):
            z = x[:, bit::2][:, cols]
            intercept = 0 if bit else target.mean()
            if not bit:
                z = z-z[valid].mean(0)
            z /= np.sqrt((z[valid]**2).mean(0))
            mat = np.vstack((z[valid], np.sqrt(.1*len(v))*np.eye(len(cols))))
            rhs = np.r_[target-intercept, np.zeros(len(cols))]
            ref = np.linalg.lstsq(mat, rhs, rcond=None)[0]
            np.testing.assert_allclose(actual, intercept+z@ref, atol=1e-11)
        print("mask", mask, "first rank and side score", rank[0], direction[0])
    mirror = x.copy()
    mirror[:, 1::2] *= -1
    other = predict(fit(mirror, y[:, ::-1]), 4095)
    np.testing.assert_allclose(other[0], rank, atol=1e-12)
    np.testing.assert_allclose(other[1], -direction, atol=1e-12)
    # First trade blocks slot 1, slot 2 enters exactly on release. Slot 3
    # missing, slot 4 tied direction, slot 5 tied cutoff.
    ledger = np.tile([[70, 30], [-60, 2]], (6, 1, 1))
    ledger[3] = 0
    assert execute(15*np.arange(6), ledger, np.array([1]*5+[0]),
                   np.array([1, 1, -1, 1, 0, 1]), 0) == (4, 1, 1, 2, 10, 0)
    # Exact inclusive net and average thresholds in integer tenths.
    def gate(n, total):
        stream = np.zeros((n, 2, 2), dtype=np.int64)
        stream[:, :, 1] = 1
        stream[:, 0, 0] = total//n
        stream[:total % n, 0, 0] += 1
        return execute(np.arange(n), stream, np.ones(n), np.ones(n), 0)[-1]
    assert gate(1000, 8800) and not gate(1000, 8799)
    assert gate(1400, 9380) and not gate(1400, 9379)
    assert shift_p(1, [1]*9+[0]*191) <= .05 < shift_p(1, [1]*10+[0]*190)
    rows_out = list(screen(data))
    assert len(rows_out) == 12285 and joint(rows_out, rows_out) == set()
    simulated = rows_out.copy()
    simulated[0] = (*simulated[0][:-1], 1)
    assert joint(simulated, simulated) == {(1, 10)}
    assert not joint(simulated, rows_out)
    for row in rows_out:
        assert row[3] == sum(row[4:7])
    np.testing.assert_allclose([rank[0], direction[0]],
                               [-0.48894316965732343, 0.9978316047780307], atol=1e-11, rtol=0)
    assert [row[3:] for row in rows_out[-3:]] == [
        (16, 1, 0, 15, 920, 0), (8, 1, 0, 7, 490, 0), (4, 0, 0, 4, 280, 0)]
    print("invented", digest, "ready", len(x), "complete", valid.sum())
    print("last three rows", rows_out[-3:])
    print("synthetic checks passed")


if __name__ == "__main__":
    tests()
