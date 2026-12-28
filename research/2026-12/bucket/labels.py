"""Decision moments and what the price did next. EURUSD, every full hour 07:00-19:00 in London, Monday to Friday, 2012-2024.

Entry is the first price of that minute, everything ends at 21:00 London of the same day.
y10, y20: which came first, +d or -d pips (1, -1), 2 both in one minute, 0 neither, 3 no price at the start.
pay[exit][side][row]: pips before costs for a long (0) and a short (1) with that stop and target; if stop and target lie
in one minute the stop counts. python3 labels.py <m1 npz: ms, open, high, low, close> <out dir>"""
import hashlib
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from numba import njit

LONDON = ZoneInfo("Europe/London")
EXITS = [(10, 10), (10, 20), (20, 20), (5, 10), (8, 16), (15, 15), (10, 15)]  # stop, target
SEALED = 1_735_689_600_000
WIDTH = {"M3": 3, "M5": 5, "M15": 15, "H1": 60, "H4": 240, "D1": 1440}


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


def new_york(ms):
    """Milliseconds of a clock on which the trading day of New York (17:00 to 17:00) runs from midnight to midnight."""
    hours, where = np.unique(ms // 3_600_000, return_inverse=True)
    local = pd.to_datetime(hours * 3_600_000, unit="ms", utc=True).tz_convert("America/New_York").tz_localize(None)
    return (local.astype("datetime64[ms]").astype(np.int64).to_numpy() + 7 * 3_600_000)[where] + ms % 3_600_000


def write_bars(ms, O, H, L, C, volume, out, note, charts=("M3", "M5", "M15", "H1")):
    """The bars the engine reads, H4 and D1 from 17:00 New York on. One is left out when it and the two before it did not move: some indicators divide by the range."""
    out, files = Path(out) / "csv", {}
    out.mkdir(parents=True, exist_ok=True)
    for tf in charts:
        width = WIDTH[tf] * 60_000
        clock = new_york(ms) if tf in ("H4", "D1") else ms
        a = np.flatnonzero(np.r_[True, np.diff(clock // width) != 0])
        start = ms[a] - clock[a] % width
        z = np.r_[a[1:], len(ms)] - 1
        table = np.column_stack([O[a], np.maximum.reduceat(H, a), np.minimum.reduceat(L, a), C[z], np.add.reduceat(volume, a)])
        still = (table[:, 1] == table[:, 2]) & (table[:, 0] == np.r_[np.nan, table[:-1, 3]])
        drop = still & np.r_[False, still[:-1]] & np.r_[False, False, still[:-2]]
        start, table = start[~drop], table[~drop]
        print(f"{tf}: {len(start):,} bars, {drop.sum()} left out while the price stood still")
        text = "timestamp_ms,open,high,low,close,volume\n" + "".join(
            f"{t},{o:.8f},{h:.8f},{l:.8f},{c:.8f},{v:.1f}\n" for t, (o, h, l, c, v) in zip(start, table))
        (out / f"{tf}.csv").write_text(text)
        files[tf] = {"csv_sha256": hashlib.sha256(text.encode()).hexdigest()}
    (out / "manifest.json").write_text(json.dumps({"symbol": "EURUSD", "note": note, "files": files}))


def starts(ms, C, at, end):
    """First and last minute of each moment, whether it has a price, and the last price known at the decision."""
    i, j = np.searchsorted(ms, at), np.searchsorted(ms, end)
    ok = (i < len(ms)) & (j > i)
    ok[ok] &= ms[i[ok]] - at[ok] < 5 * 60_000
    before = np.maximum(i, 1) - 1
    return i, j, ok, np.where((i > 0) & (at - ms[before] < 60 * 60_000), C[before], np.nan)


def label(ms, O, H, L, C, at, end, unit):
    """What the price did next, with unit[k] in the place of 10 pips."""
    i, j, ok, last = starts(ms, C, at, end)
    y = {k: np.zeros(len(at), np.int8) for k in ("y10", "y20")}
    pay, twice = np.zeros((len(EXITS), 2, len(at)), np.float32), np.zeros((2, len(at)), bool)
    for k in range(len(at)):
        one = (i[k : k + 1], j[k : k + 1], ok[k : k + 1], O, H, L)
        y["y10"][k], y["y20"][k] = first(*one, unit[k])[0], first(*one, 2 * unit[k])[0]
        for e, (stop, goal) in enumerate(EXITS):
            stop, goal = stop / 10 * unit[k] * 1e4, goal / 10 * unit[k] * 1e4
            result, reached = trades(*one, C, stop, goal)
            pay[e, :, k] = result[:, 0]
            if e == 1:
                twice[:, k] = reached[:, 0]
    return i, dict(ok=ok, last=last, pay=pay, twice=twice, **y)


def days():
    """Every weekday of 2012 to 2024: the full hours 07:00 to 19:00 in London and 21:00, when everything ends."""
    day = datetime(2012, 1, 2)
    while day < datetime(2025, 1, 1):
        if day.weekday() < 5:
            stamp = lambda hour: int(datetime(day.year, day.month, day.day, hour, tzinfo=LONDON).timestamp() * 1000)
            yield [stamp(h) for h in range(7, 20)], stamp(21)
        day += timedelta(days=1)


def main(source, out):
    z = np.load(source)
    ms, O, H, L, C = [z[k] for k in ("ms", "open", "high", "low", "close")]
    assert ms[-1] < SEALED
    at, end = map(np.array, zip(*((t, close) for hours, close in days() for t in hours)))
    i, j, ok, last = starts(ms, C, at, end)
    pay = np.stack([trades(i, j, ok, O, H, L, C, float(s), float(t))[0] for s, t in EXITS])
    np.savez(f"{out}/labels.npz", at=at, ok=ok, last=last, pay=pay, **{f"y{d}": first(i, j, ok, O, H, L, d * 1e-4) for d in (10, 20)})


if __name__ == "__main__":
    main(*sys.argv[1:3])
