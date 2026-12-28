"""Does the order of the moves inside an hour say anything? Rejection screen agreed in PR #62, 2012-2019 only.
My own features, fits and shifts, written before reading Ariadne's.

python3 order.py test                                 synthetic checks only
python3 order.py run <m1 file ending in 2019> <out>   the screen on one feed, once
python3 order.py both <out> <other out>               configurations that clear on both feeds
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from numba import njit

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "precursors"))
import precursors as P

WINDOWS, CUTS = (5, 15, 30, 60), (0.90, 0.95, 0.98)
LEAST_TOTAL, LEAST_EACH = 880.0, 0.67
TIED = 1e-9  # pips: closer than this is the same score, whatever the last digit says
SLOTS, SHIFTS, APART = 5 * 52, 200, 8


@njit
def play(score, tilt, cut, t, pips, busy):
    """Net pips and trades with one position at a time, over the starts above `cut`. Column 0 is a long, 1 a short."""
    total, trades, free = 0.0, 0, -1
    for i in range(len(t)):
        side = 0 if tilt[i] > 0 else 1
        if score[i] > cut + TIED and abs(tilt[i]) > TIED and busy[i, side] >= 0 and t[i] >= free:
            total += pips[i, side] - 1
            trades += 1
            free = t[i] + busy[i, side]
    return total, trades


def six(r):
    """The three pairs of one window. Rows of changes in tenths of a pip, oldest first."""
    r = r.astype(float)
    size, w = np.abs(r), np.linspace(-1, 1, r.shape[1])
    walked, square = size.sum(1), (r * r).sum(1)
    over = lambda x, y: np.divide(x, y, out=np.zeros(len(r)), where=y > 0)
    turn = r[:, 1:] * r[:, :-1] < 0
    even = [np.sqrt(square / r.shape[1]) / 10, over(size @ w, walked), turn.mean(1)]
    odd = [over((r * size).sum(1), square), over(r @ w, walked), over(((r[:, 1:] - r[:, :-1]) * turn).sum(1), walked)]
    return np.array(even).T, np.array(odd).T


def inputs(minute, close, t):
    """Twelve even and twelve odd inputs per start, pair k of window v at column 3 v + k. NaN without 61 unbroken bars."""
    at = np.searchsorted(minute, t - 2)
    ready = (at >= 60) & (at < len(minute))
    at = np.where(ready, at, 60)
    ready &= (minute[at] == t - 2) & (minute[at - 60] == t - 62)
    even, odd = np.full((len(t), 12), np.nan), np.full((len(t), 12), np.nan)
    for part in np.array_split(np.flatnonzero(ready), 40):
        change = np.diff(close[at[part][:, None] + np.arange(-60, 1)], axis=1)
        for v, n in enumerate(WINDOWS):
            even[part, 3 * v : 3 * v + 3], odd[part, 3 * v : 3 * v + 3] = six(change[:, 60 - n :])
    return even, odd


def screen(t, even, odd, pips, busy):
    """Net pips and trades of the 4,095 subsets at the three cutoffs. `busy` is the minutes a trade lasts, -1 without an entry."""
    ready = np.isfinite(odd).all(1)
    assert np.isfinite(pips[ready & (busy >= 0).all(1)]).all(), "a trade never closed"
    use = ready & (busy >= 0).all(1)
    e = (even - even[use].mean(0)) / even[use].std(0)
    z = odd / np.sqrt((odd[use] ** 2).mean(0))
    mean, half = pips[use].mean(1), (pips[use, 0] - pips[use, 1]) / 2
    more = 0.1 * use.sum() * np.eye(12)
    ee, zz = e[use].T @ e[use] + more, z[use].T @ z[use] + more
    em, zh = e[use].T @ (mean - mean.mean()), z[use].T @ half
    e, z, clock, pips, busy = e[ready], z[ready], t[ready], pips[ready], busy[ready]
    total, trades = np.zeros((4095, len(CUTS))), np.zeros((4095, len(CUTS)), int)
    for s in range(1, 4096):
        k = np.flatnonzero(s >> np.arange(12) & 1)
        tilt = z[:, k] @ np.linalg.solve(zz[np.ix_(k, k)], zh[k])
        score = mean.mean() + e[:, k] @ np.linalg.solve(ee[np.ix_(k, k)], em[k]) + np.abs(tilt)
        for j, cut in enumerate(np.quantile(score, CUTS)):
            total[s - 1, j], trades[s - 1, j] = play(score, tilt, cut, clock, pips, busy)
    return total, trades


def clears(total, trades):
    return (trades > 0) & (total >= LEAST_TOTAL) & (total >= LEAST_EACH * trades)


def shifts(weeks):
    """Different whole weeks, wrapped around, none closer than eight to where it began."""
    return np.random.default_rng(1).choice(np.arange(APART, weeks - APART + 1), SHIFTS, replace=False)


def moved(x, k, missing):
    """What followed each start `k` weeks earlier in the file. The last week is filled up with starts without a price,
    so every slot keeps its hour and weekday."""
    whole = np.full((-(-len(x) // SLOTS) * SLOTS, 2), missing, x.dtype)
    whole[: len(x)] = x
    return np.roll(whole, k * SLOTS, 0)[: len(x)]


def prepare(m):
    assert m[0][-1] < int(pd.Timestamp("2020-01-01").timestamp() // 60), "this file goes past 2019"
    t, end, _, _ = P.starts("2012-01-02", "2019-12-31")
    points = [np.rint(x * 1e5) for x in m[1:]]
    price = [x / 1e5 for x in points]
    even, odd = inputs(m[0], points[3], t)
    sides = [P.outcomes(m[0], price[0], price, t, end, s) for s in (1, -1)]
    pips = np.column_stack([x[0] for x in sides])
    busy = np.column_stack([np.where(x[1] == P.NONE, -1, np.where(x[4] < 0, 10**9, x[4] - t)) for x in sides])
    return t, even, odd, pips, busy


def look(name, total, trades):
    each = total / np.maximum(trades, 1)
    print(f"{name}: {clears(total, trades).sum()} of {total.size} clear {LEAST_TOTAL:.0f} pips and {LEAST_EACH} each")
    for j, cut in enumerate(CUTS):
        a, b = total[:, j].argmax(), each[:, j].argmax()
        print(f"  top {1 - cut:.0%}: best total {total[a, j]:+.0f} pips in {trades[a, j]} trades ({each[a, j]:+.2f} each), best each {each[b, j]:+.2f} in {trades[b, j]} trades, middle subset {np.median(each[:, j]):+.2f}")


def run(m, out=None, null=0):
    t, even, odd, pips, busy = prepare(m)
    ready = np.isfinite(odd).all(1)
    print(f"{len(t)} scheduled starts, {ready.sum()} with history, {np.sum(ready & (busy[:, 0] < 0))} of them without a price at the entry")
    found = [screen(t, even, odd, pips, busy)]
    look("as it was", *found[0])
    for k in shifts(-(-len(t) // SLOTS))[:null]:
        found.append(screen(t, even, odd, moved(pips, k, np.nan), moved(busy, k, -1)))
    if null:
        print("shifted by whole weeks:", [int(clears(*x).sum()) for x in found[1:]])
    if out:
        np.savez(out, total=np.array([x[0] for x in found]), trades=np.array([x[1] for x in found]))
    return found


def both(a, b):
    a, b = np.load(a), np.load(b)
    count = (clears(a["total"], a["trades"]) & clears(b["total"], b["trades"])).sum((1, 2))
    print(f"{count[0]} configurations clear on both feeds")
    if len(count) > 1:
        print(f"at least as many in {np.sum(count[1:] >= count[0])} of {len(count) - 1} shifts, p {(1 + np.sum(count[1:] >= count[0])) / len(count):.3f}")


def test():
    for r, wanted in {
        (1, 1, -1, 0, 0): (0.7746, 0.3333, -0.5, -0.5, 0.25, -0.6667), (1, 1, 0, 0, -1): (0.7746, 0.3333, -0.1667, -0.8333, 0, 0),
        (-1, -1, 1, 0, 0): (0.7746, -0.3333, -0.5, 0.5, 0.25, 0.6667), (0, 0, 0, 0, 0): (0, 0, 0, 0, 0, 0),
    }.items():
        even, odd = six(10 * np.array([r]))
        got = [even[0, 0], odd[0, 0], even[0, 1], odd[0, 1], even[0, 2], odd[0, 2]]
        assert np.allclose(got, wanted, atol=5e-5), (r, got)
    # Hourly walks of prices on the 0.1 pip grid, 2012 to 2019.
    whole = P.invented(3)
    cut = whole[0] < int(pd.Timestamp("2020-01-01").timestamp() // 60)
    m = tuple([whole[0][cut]] + [np.round(x[cut], 5) for x in whole[1:]])
    t, even, odd, pips, busy = prepare(m)
    ready = np.isfinite(odd).all(1)
    top = 2.2
    e2, o2 = prepare((m[0], top - m[1], top - m[3], top - m[2], top - m[4]))[1:3]
    assert np.allclose(even[ready], e2[ready]) and np.allclose(odd[ready], -o2[ready])
    # Nothing after the last used bar may matter: change every later price and look at one start.
    i = np.flatnonzero(ready)[5000]
    late = m[0] > t[i] - 2
    other = tuple([m[0]] + [np.where(late, np.round(x * 1.01, 5), x) for x in m[1:]])
    e3, o3 = inputs(m[0], np.rint(other[4] * 1e5), t[: i + 1])
    assert np.allclose(e3[i], even[i], rtol=1e-12) and np.allclose(o3[i], odd[i], rtol=1e-12)  # sums over another batch round differently
    # The fast player against a plain one, on a random score.
    rng = np.random.default_rng(4)
    score, tilt = rng.random(len(t)), rng.normal(size=len(t))
    flat = P.one_at_a_time(t, np.where(tilt > 0, t + busy[:, 0], t + busy[:, 1]), (score > 0.9) & (busy[:, 0] >= 0))
    slow = np.where(tilt > 0, pips[:, 0], pips[:, 1])[flat] - 1
    total, trades = play(score, tilt, 0.9, t, pips, busy)
    assert play(np.array([1.0, 1, 1 + 1e-15, 2]), np.array([1.0, 1, 1, 1e-17]), 1.0, np.arange(4), np.ones((4, 2)), np.zeros((4, 2), int)) == (0, 0)
    assert trades == flat.sum() and abs(total - slow.sum()) < 1e-6
    # Direct ridge of one subset against the shared sums.
    use, k = ready & (busy >= 0).all(1), [1, 6, 11]
    x = odd[use][:, k] / np.sqrt((odd[use][:, k] ** 2).mean(0))
    big = np.vstack([x, np.sqrt(0.1 * use.sum()) * np.eye(3)])
    beta = np.linalg.lstsq(big, np.r_[(pips[use, 0] - pips[use, 1]) / 2, 0, 0, 0], rcond=None)[0]
    sums = np.linalg.solve(x.T @ x + 0.1 * use.sum() * np.eye(3), x.T @ ((pips[use, 0] - pips[use, 1]) / 2))
    assert np.allclose(beta, sums)
    print("fixtures, mirror, later prices, player and ridge: as they should be")
    print("#### no pattern")
    run(m, null=2)
    # A stalled burst turns, an accelerating one goes on: later prices move with the timing of direction in the last 15 minutes.
    push = np.zeros(len(m[0]))
    at = np.searchsorted(m[0], t[ready])
    np.add.at(push, (at[:, None] + np.arange(15)).ravel().clip(max=len(push) - 1), np.repeat(odd[ready, 4] * 6.0 * 1e-4 / 15, 15))
    drift = np.cumsum(push)
    print("#### planted: up to 6 pips more in the next 15 minutes, by the timing of direction")
    run(tuple([m[0]] + [np.round(x + drift, 5) for x in m[1:]]))


if __name__ == "__main__":
    if sys.argv[1] == "test":
        test()
    elif sys.argv[1] == "both":
        both(*sys.argv[2:4])
    else:
        z = np.load(sys.argv[2])
        run((z["ms"] // 60_000, z["open"], z["high"], z["low"], z["close"]), sys.argv[3])
