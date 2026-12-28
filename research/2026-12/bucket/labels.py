"""Decision moments and what the price did next. EURUSD, every full hour 07:00-19:00 in London, Monday to Friday, 2012-2024.

Entry is the first price of that minute, everything ends at 21:00 London of the same day.
y10, y20: which came first, +d or -d pips (1, -1), 2 both in one minute, 0 neither, 3 no price at the start.
pay[exit][side][row]: pips before costs for a long (0) and a short (1) with that stop and target; if stop and target lie
in one minute the stop counts. python3 labels.py <m1 npz: ms, open, high, low, close> <out dir>"""
import sys
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
from numba import njit

LONDON = ZoneInfo("Europe/London")
EXITS = [(10, 10), (10, 20), (20, 20), (5, 10), (8, 16), (15, 15), (10, 15)]  # stop, target
SEALED = 1_735_689_600_000


@njit
def first(i, j, ok, O, H, L, d):
    out = np.zeros(len(i), np.int8)
    for k in range(len(i)):
        if not ok[k]:
            out[k] = 3
            continue
        for m in range(i[k], j[k]):
            up, down = H[m] >= O[i[k]] + d - 1e-9, L[m] <= O[i[k]] - d + 1e-9
            if up or down:
                out[k] = 2 if up and down else (1 if up else -1)
                break
    return out


@njit
def trades(i, j, ok, O, H, L, C, stop, target):
    out, reached = np.zeros((2, len(i)), np.float32), np.zeros((2, len(i)), np.bool_)
    for k in range(len(i)):
        if not ok[k]:
            continue
        p = O[i[k]]
        for side in range(2):
            sign = 1 if side == 0 else -1
            result = sign * (C[j[k] - 1] - p) / 1e-4
            for m in range(i[k], j[k]):
                worst, best = (L[m], H[m]) if side == 0 else (H[m], L[m])
                if sign * (worst - p) <= -stop * 1e-4 + 1e-9:
                    result = -stop
                    break
                if sign * (best - p) >= target * 1e-4 - 1e-9:
                    result, reached[side, k] = target, True
                    break
            out[side, k] = result
    return out, reached


def main(source, out):
    z = np.load(source)
    ms, O, H, L, C = [z[k] for k in ("ms", "open", "high", "low", "close")]
    assert ms[-1] < SEALED
    at, end, day = [], [], datetime(2012, 1, 2)
    while day < datetime(2025, 1, 1):
        if day.weekday() < 5:
            stamp = lambda hour: int(datetime(day.year, day.month, day.day, hour, tzinfo=LONDON).timestamp() * 1000)
            at += [stamp(h) for h in range(7, 20)]
            end += [stamp(21)] * 13
        day += timedelta(days=1)
    at, end = np.array(at), np.array(end)
    i, j = np.searchsorted(ms, at), np.searchsorted(ms, end)
    ok = (i < len(ms)) & (j > i)
    ok[ok] &= ms[i[ok]] - at[ok] < 5 * 60_000
    # last price known at the decision, whatever comes after it
    before = np.maximum(i, 1) - 1
    last = np.where((i > 0) & (at - ms[before] < 60 * 60_000), C[before], np.nan)
    pay = np.stack([trades(i, j, ok, O, H, L, C, float(s), float(t))[0] for s, t in EXITS])
    np.savez(f"{out}/labels.npz", at=at, ok=ok, last=last, pay=pay, **{f"y{d}": first(i, j, ok, O, H, L, d * 1e-4) for d in (10, 20)})


if __name__ == "__main__":
    main(*sys.argv[1:3])
