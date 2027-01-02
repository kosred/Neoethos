"""Bars, moments and labels of a forex pair, so that the rest of the folder runs on it.

python3 pair.py <m1 npz of ../from-scratch/cache.py> <data dir> <size of a pip: 0.0001 or 0.01> <dollar first: 0 or 1> <usual spread in pips> [charts]

A pair in yen is divided by 100, so that a pip is 0.0001 for the engine and for every script here. Moments and the end of the day are those
of EURUSD. One unit is a fifth of the average range from 07:00 to 21:00 London of the 14 sessions before. The cost is the usual
spread and 6.5 dollars a lot, which is 0.65 pip where a pip of a lot is worth 10 dollars."""
import sys
from pathlib import Path

import numpy as np

from labels import SEALED, days, label, write_bars


def moments(ms, H, L):
    """The full hours of every day with prices, its end, and the unit known before that day."""
    at, end, unit, ranges = [], [], [], []
    for hours, close in days():
        i, j = np.searchsorted(ms, [hours[0], close])
        if j > i:
            if len(ranges) >= 14:
                at += hours
                end += [close] * len(hours)
                unit += [np.mean(ranges[-14:]) / 5] * len(hours)
            ranges.append(H[i:j].max() - L[i:j].min())
    return map(np.array, (at, end, unit))


def main(source, out, pip, dollar_first, spread, *charts):
    z, out, scale = np.load(source), Path(out), float(pip) / 1e-4
    ms, first = np.unique(z["ms"], return_index=True)
    assert ms[-1] < SEALED
    O, H, L, C = [z[k][first] / scale for k in ("open", "high", "low", "close")]
    write_bars(ms, O, H, L, C, z["volume"][first], out, Path(source).stem, charts or ("M3", "M5", "M15", "H1"))
    at, end, unit = moments(ms, H, L)
    i, found = label(ms, O, H, L, C, at, end, unit)
    price = O[np.minimum(i, len(O) - 1)]
    fee = 0.65 * (price if int(dollar_first) else np.ones(len(at)))
    np.savez(out / "labels.npz", at=at, unit=unit, fee=fee, cost=fee + float(spread), **found)
    years = at.astype("datetime64[ms]").astype("datetime64[Y]")
    print(f"{len(at):,} moments from {at[0].astype('datetime64[ms]')}, no price {np.sum(~found['ok'])}, decided {np.mean(np.abs(found['y10'][found['ok']]) == 1):.3f}")
    print("unit in pips and cost in units by year", {str(y): (round(float(np.median(unit[q]) * 1e4), 1), round(float(np.median((fee[q] + float(spread)) / unit[q] / 1e4)), 3))
                                                      for y in np.unique(years) for q in (years == y,)})


if __name__ == "__main__":
    main(*sys.argv[1:])
