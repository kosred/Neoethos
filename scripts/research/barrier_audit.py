"""Descriptive EURUSD barrier audit for #62. No file or network access.

For a verified, pre-2025-only M1 Bid cache and frozen tree signs, use
    long, short = session_paths(m1, starts[since * SLOTS:], 15 * hold)
    print(split(long, short, side))
in place of the fixed-length diagnostic in eight_pips.py (a5b743f1).
Keep the unconditional UTC block study separate. No pricing, netting,
or reconstruction of delayed fills. Session eligibility remains upstream.
Run directly for synthetic checks and bounds on the published aggregates.
"""

import numpy as np

WIN, LOSS, LATE, TIE, GONE, GAP = range(6)
NAMES = ("target", "stop", "timeout", "tie", "no_open", "gap")
PENDING = -1
SLOTS = 52


def session_paths(m1, starts, span, goal=8, stop=5):
    """Observe [start, min(start + span, 20:00 London)) on a 07:00 grid.

    m1 is a tuple of sorted unique UTC epoch minutes, opens, highs and lows.
    starts are ordered by London day, then by quarter. Each decision requires
    an exact open. Gaps censor only sides whose race is still unresolved.
    """
    minute, op, hi, lo = map(np.asarray, m1)
    grid = np.asarray(starts).reshape(-1, SLOTS)
    if span not in (15, 60, 240) or goal <= 0 or stop <= 0:
        raise ValueError("invalid horizon or barriers")
    if not len(minute) or minute.ndim != 1 or not np.all(minute[1:] > minute[:-1]):
        raise ValueError("expected sorted unique minutes")
    if any(v.shape != minute.shape for v in (op, hi, lo)):
        raise ValueError("mismatched price arrays")
    if not np.all(np.diff(grid, axis=1) == 15):
        raise ValueError("expected all 52 London quarter starts per day")
    out = np.full((2, grid.size), PENDING, dtype=np.int8)
    for offset in range(0, grid.size, 2048):
        batch = grid.ravel()[offset:offset + 2048]
        index = np.arange(offset, offset + len(batch))
        horizon = np.minimum(span, 15 * (SLOTS - index % SLOTS))
        k = np.searchsorted(minute, batch)
        for t in range(int(horizon.max())):
            # Only inspect rows for races that remain open.
            active = (t < horizon) & (out[:, index] == PENDING).any(axis=0)
            if not active.any():
                break
            j = index[active]
            base = k[active]
            row = np.minimum(base + t, len(minute) - 1)
            valid = (minute[row] == batch[active] + t) & np.isfinite(op[row])
            valid &= (lo[row] <= op[row]) & (op[row] <= hi[row])
            valid &= np.isfinite(hi[row]) & np.isfinite(lo[row])
            entry = op[np.minimum(base, len(minute) - 1)]
            up = np.rint((hi[row] - entry) * 1e6)
            down = np.rint((entry - lo[row]) * 1e6)
            for s, (good, bad) in enumerate(((up, down), (down, up))):
                hit, stopped = good >= goal * 100, bad >= stop * 100
                status = np.select(
                    [~valid, hit & stopped, hit, stopped, t + 1 == horizon[active]],
                    [GAP if t else GONE, TIE, WIN, LOSS, LATE], default=PENDING,
                )
                out[s, j] = np.where(out[s, j] == PENDING, status, out[s, j])
    return out.reshape(2, *grid.shape)


def split(long, short, side):
    """Pair outcomes on identical signs and preserve all denominator counts."""
    if long.shape != short.shape or long.shape != side.shape or not np.isin(side, [-1, 0, 1]).all():
        raise ValueError("unaligned decisions")
    chosen = np.where(side > 0, long, short)
    opposite = np.where(side > 0, short, long)
    result = {}
    for name, a, mask in (("chosen", chosen, side != 0), ("opposite", opposite, side != 0),
                          ("flat_long", long, side == 0), ("flat_short", short, side == 0)):
        result[name] = dict(zip(NAMES, np.bincount(a[mask], minlength=6).tolist()))
    return result


def ceiling(n, loss_tenths, cost=1.0):
    """Optimistic pips per isolated 8/5 signal. Count every non-stop as +8.

    loss_tenths is a percent rounded to one decimal, e.g. 545 for 54.5%.
    Conservatively admit the lower rounding endpoint. No price improvement.
    """
    stops = (n * (2 * loss_tenths - 1) + 1999) // 2000
    return stops, 8 - cost - 13 * stops / n


def check():
    grid = np.arange(0, 780, 15)
    minute = np.arange(1020)
    op = np.ones(len(minute))
    hi, lo = op.copy(), op.copy()
    hi[780:] += 0.0008
    for span in (15, 60, 240):
        assert np.all(session_paths((minute, op, hi, lo), grid, span) == LATE)
    hi[779] += 0.0008
    hi[30] += 0.0008
    lo[30] -= 0.0008
    lo[45] -= 0.0005
    keep = ~np.isin(minute, [0, 17, 46])
    prices = tuple(x[keep] for x in (minute, op, hi, lo))
    a, b = session_paths(prices, grid, 15)
    assert a[0, :4].tolist() == [GONE, GAP, TIE, LOSS]
    assert b[0, :4].tolist() == [GONE, GAP, TIE, GAP]
    assert (a[0, -1], b[0, -1]) == (WIN, LOSS)
    side = np.zeros_like(a)
    side[0, [0, 1, 2, 3, 51]] = [1, -1, 1, -1, 1]
    result = split(a, b, side)
    assert list(result["chosen"].values()) == [1, 0, 0, 1, 1, 2]
    assert result["opposite"]["stop"] == 2 and result["flat_long"]["timeout"] == 47
    for n, rounded in ((33107, 545), (96103, 602)):
        stops, bound = ceiling(n, rounded)
        assert bound < 0 and round(stops / n * 100, 1) == rounded / 10
        print(f"{n} signals, at least {stops} stops, at most {bound:.6f} pips per signal")


if __name__ == "__main__":
    check()
