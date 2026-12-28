"""Does a library give the same average facts as the whole-number count? Invented prices only. Needs TA-Lib.

python3 talib_signs.py
"""
import numpy as np
import talib
import count as C

WAYS = {
    "prices": (1e5, 0.0),
    "prices, closer than 1e-9 is flat": (1e5, 1e-9),
    "whole ticks": (1.0, 0.0),
}


def average_facts(minute, close, t, scale, flat, restart=True):
    """Signs and gaps of close against TA-Lib's average at the bar that ended a minute before each start."""
    price = close / scale
    cuts = np.flatnonzero(np.diff(minute) != 1) + 1 if restart else []
    at = np.searchsorted(minute, t.ravel() - 2)
    here = (at < len(minute)) & (minute[np.minimum(at, len(minute) - 1)] == t.ravel() - 2)
    at, out, gone = np.minimum(at, len(minute) - 1), [], []
    for w in C.WINDOWS:
        far = price - np.concatenate([talib.SMA(part, timeperiod=w) if len(part) >= w else np.full(len(part), np.nan) for part in np.split(price, cuts)])
        missing = ~here | np.isnan(far[at])
        out.append(np.where(missing | (np.abs(far[at]) <= flat), 0, np.sign(np.nan_to_num(far[at]))).astype(int).reshape(t.shape))
        gone.append(missing.reshape(t.shape))
    return np.stack(out, 2), np.stack(gone, 2)


def main():
    print("TA-Lib", talib.__version__, talib.__ta_version__.decode())
    for seed in (31, 32):
        rows = C.rough(seed)
        minute, close = rows[:, 0], rows[:, 4].astype(float)
        _, t, x, missing = C.signs(rows)
        mine, gone = x[:, :, :4], missing[:, :, :4]
        member = lambda s: np.where((s[:, :, 0] == -x[:, :, 9]) & (s[:, :, 2] == -x[:, :, 9]), x[:, :, 9], 0)
        print(f"{t.size} starts, {np.sum(mine == 0) - gone.sum()} exact ties, {np.sum(member(mine) != 0)} starts of rule 19703 and its mirror")
        for name, way in WAYS.items():
            theirs, empty = average_facts(minute, close, t, *way)
            wrong = theirs != mine
            print(f"  {name:33s} gaps equal {np.array_equal(empty, gone)}, signs that differ {wrong.sum((0, 1))}, all of them ties {not (wrong & (mine != 0)).any()}, 19703 differs at {np.sum(member(theirs) != member(mine))}")
        # A tie must turn with the smallest change of the last close, either way.
        tie = np.argwhere((mine == 0) & ~gone)[:: max(1, np.sum((mine == 0) & ~gone) // 500)]
        for d, s, j in tie:
            w, k = C.WINDOWS[j], np.searchsorted(minute, t[d, s] - 2)
            for step in (1, -1):
                part = close[k - w + 1 : k + 1].copy()
                part[-1] += step
                assert np.sign(part[-1] - talib.SMA(part, timeperiod=w)[-1]) == step
        print(f"  {len(tie)} ties turn with one tick, either way")


if __name__ == "__main__":
    main()
