"""Ariadne's 16/8 direction check (PR #62, review 6524107482) on our own EURUSD
minutes. Her recipe, unchanged. Descriptive: these years are already used.

python3 sixteen_pips.py <folder with m1_*.npz>
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
import eight_pips
from eight_pips import LATE, LOSS, WIN, in_parts
from library import tstat

eight_pips.GOAL, eight_pips.STOP = 16, 8
COST, WINDOWS = 1.0, (1, 5, 15, 30, 60)


def facts(op, high, low, close, at, clock, skip):
    """Bars that ended `skip` minutes before the entry or earlier."""
    columns = [clock.hour, clock.minute, clock.dayofweek]
    for w in WINDOWS:
        bars = at[:, None] - skip - np.arange(1, w + 1)
        top, bottom, last = high[bars].max(1), low[bars].min(1), close[bars[:, 0]]
        size = top - bottom
        columns += [(last - op[bars[:, -1]]) * 1e4, size * 1e4, np.divide(last - bottom, size, out=np.zeros(len(at)), where=size > 0)]
    return np.column_stack(columns)


def main():
    z = np.load(Path(sys.argv[1]) / "m1_EURUSD.npz")
    minute = z["ms"] // 60_000
    op, high, low, close = (z[k] for k in ("open", "high", "low", "close"))
    for skip in (1, 0):
        print(f"-- last bar used ends {skip} minutes before the entry")
        for span in (15, 60, 240):
            at = np.flatnonzero((minute % span == 0) & (np.arange(len(minute)) >= 61))
            at = at[minute[at - 61] == minute[at] - 61]
            clock = pd.to_datetime(minute[at] * 60, unit="s", utc=True).tz_convert("Europe/London")
            of_day = clock.hour * 60 + clock.minute
            inside = (clock.dayofweek < 5) & (of_day >= 7 * 60) & (of_day + span <= 20 * 60)
            at, clock = at[inside], clock[inside]
            ends = in_parts((minute, op, high, low), minute[at], span)
            tail = np.minimum(at + span - 1, len(minute) - 1)
            drift = (close[tail] - op[at]) * 1e4
            pay = np.where(ends == WIN, 16.0, np.where(ends == LOSS, -8.0, np.array([drift, -drift]))) - COST
            priced = ends <= LATE
            x, year = facts(op, high, low, close, at, clock, skip), np.asarray(clock.year)
            guess = np.full(pay.shape, np.nan)
            for y in range(2016, 2025):
                for s in (0, 1):
                    old = (year < y) & priced[s]
                    model = HistGradientBoostingRegressor(max_iter=40, learning_rate=0.07, max_leaf_nodes=7, min_samples_leaf=100, early_stopping=False, random_state=62)
                    guess[s, year == y] = model.fit(x[old], pay[s, old]).predict(x[year == y])
            side, rows = np.nan_to_num(guess, nan=-1).argmax(0), np.arange(len(at))
            took = (np.nan_to_num(guess, nan=-1).max(0) > 0) & priced[side, rows]
            got, how = pay[side, rows][took], ends[side, rows][took]
            other = pay[1 - side, rows][took & priced[1 - side, rows]]
            by_day = pd.Series(got).groupby(clock[took].date).sum().to_numpy()
            early = year[took] < 2020
            print(
                f"{span:3d}m: {took.sum()} trades, {np.sum(how == WIN)} goal, {np.sum(how == LOSS)} stop, {np.sum(how == LATE)} time | net {got.sum():+.1f} pips, {got.mean():+.2f} each (t by day {tstat(by_day):+.2f}), "
                f"2016-19 {got[early].sum():+.1f}, 2020-24 {got[~early].sum():+.1f} | the opposite trades {other.sum():+.1f}\n"
                f"      by year " + " ".join(f"{y}:{got[year[took] == y].sum():+.0f}" for y in range(2016, 2025))
            )


if __name__ == "__main__":
    main()
