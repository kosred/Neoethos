"""The same moments, labels and bars for the Nasdaq future, so that the rest of the folder runs unchanged on it.

python3 nasdaq.py <dir with the yearly parquet files> switch.csv ../band/sessions.csv <data dir>

switch.csv (from switch.py): for each contract switch its minute and its step, how far the future moved away from the CFD on
the same index, median of the 120 common minutes after the switch against the 120 before. So the size of a step is known
two traded hours after it. The minute itself was found afterwards. A trader knows it from the exchange's calendar.

Prices are chained at the contract switches (later prices are divided by the measured step, so nothing earlier changes)
and handed to the engine as logarithms: a difference of 0.0001 is one basis point at any index level. A bar is left out
when it and the two before it did not move at all: some indicators divide by the recent range.
Moments: every half hour 10:00 to 15:00 New York on regular sessions, everything ends at the close (13:00 on half days).
One unit d is a fifth of the average range of the last 14 sessions, known before today. Stops and targets are the seven
of EURUSD with d for 10 pips. Results are in basis points, a round trip costs 1.5 index points."""
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from labels import EXITS, first, trades

NEW_YORK, POINTS = ZoneInfo("America/New_York"), 1.5
WIDTH = {"M3": 3, "M5": 5, "M15": 15, "H1": 60}


def stamp(day, clock):
    return int(datetime.fromisoformat(f"{day} {clock}").replace(tzinfo=NEW_YORK).timestamp() * 1000)


def main(raw, switches, sessions, out):
    out = Path(out)
    bars = pd.concat([pd.read_parquet(f) for f in [Path(raw) / f"NQ_1min_{y}.parquet" for y in range(2015, 2025)] if f.exists()])
    bars = bars.sort_values("timestamp", kind="stable").drop_duplicates("timestamp")
    ms = bars["timestamp"].to_numpy().astype("datetime64[ms]").astype(np.int64)
    assert ms[-1] < 1_735_689_600_000 and (np.diff(ms) > 0).all()
    chain = np.ones(len(ms))
    for _, s in pd.read_csv(switches).iterrows():
        day, clock = s["switch_ny"].split()[1:]
        chain[ms >= stamp(day, clock)] /= 1 + s["step_bp"] / 1e4
    index = bars["open"].to_numpy()  # what a trade at the start of the minute pays
    O, H, L, C = [np.log(bars[k].to_numpy() * chain) for k in ("open", "high", "low", "close")]
    volume = bars["volume"].to_numpy().astype(float)
    (out / "csv").mkdir(parents=True, exist_ok=True)
    files = {}
    for tf, minutes in WIDTH.items():
        start = ms // (minutes * 60_000)
        a = np.flatnonzero(np.r_[True, np.diff(start) != 0])
        z = np.r_[a[1:], len(ms)] - 1
        table = np.column_stack([O[a], np.maximum.reduceat(H, a), np.minimum.reduceat(L, a), C[z], np.add.reduceat(volume, a)])
        still = (table[:, 1] == table[:, 2]) & (table[:, 0] == np.r_[np.nan, table[:-1, 3]])
        drop = still & np.r_[False, still[:-1]] & np.r_[False, False, still[:-2]]
        a, table = a[~drop], table[~drop]
        print(f"{tf}: {len(a):,} bars, {drop.sum()} left out while the price stood still")
        text = "timestamp_ms,open,high,low,close,volume\n" + "".join(
            f"{t},{o:.8f},{h:.8f},{l:.8f},{c:.8f},{v:.1f}\n" for t, (o, h, l, c, v) in zip(start[a] * minutes * 60_000, table))
        (out / f"csv/{tf}.csv").write_text(text)
        files[tf] = {"csv_sha256": hashlib.sha256(text.encode()).hexdigest()}
    (out / "csv/manifest.json").write_text(json.dumps({"symbol": "EURUSD", "note": "Nasdaq future, log prices", "files": files}))
    at, end, unit, ranges = [], [], [], []
    for _, s in pd.read_csv(sessions).iterrows():
        opens, closes = stamp(s["session"], "09:30"), stamp(s["session"], s["closes"])
        i, j = np.searchsorted(ms, [opens, closes])
        if len(ranges) >= 14 and j > i:
            for half in range(1, 12):
                t = opens + half * 30 * 60_000
                if t < closes:
                    at.append(t), end.append(closes), unit.append(np.mean(ranges[-14:]) / 5)
        if j > i:
            ranges.append(H[i:j].max() - L[i:j].min())
    at, end, unit = map(np.array, (at, end, unit))
    i, j = np.searchsorted(ms, at), np.searchsorted(ms, end)
    ok = (i < len(ms)) & (j > i)
    ok[ok] &= ms[i[ok]] - at[ok] < 5 * 60_000
    before = np.maximum(i, 1) - 1
    last = np.where((i > 0) & (at - ms[before] < 60 * 60_000), C[before], np.nan)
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
    cost = POINTS / index[np.minimum(i, len(index) - 1)] * 1e4
    np.savez(out / "labels.npz", at=at, ok=ok, last=last, pay=pay, twice=twice, cost=cost, unit=unit, **y)
    decided = {k: np.mean(np.abs(v[ok]) == 1).round(3) for k, v in y.items()}
    years = at.astype("datetime64[ms]").astype("datetime64[Y]")
    print(f"{len(at):,} moments, no price {np.sum(~ok)}, unit in basis points by year",
          {str(k): round(float(np.median(unit[years == k]) * 1e4), 1) for k in np.unique(years)})
    print("decided", decided, "cost in basis points by year", {str(k): round(float(np.median(cost[years == k])), 2) for k in np.unique(years)})


if __name__ == "__main__":
    main(*sys.argv[1:5])
