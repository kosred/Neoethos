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
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from labels import label, write_bars

NEW_YORK, POINTS = ZoneInfo("America/New_York"), 1.5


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
    write_bars(ms, O, H, L, C, volume, out, "Nasdaq future, log prices")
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
    i, found = label(ms, O, H, L, C, at, end, unit)
    cost = POINTS / index[np.minimum(i, len(index) - 1)] * 1e4
    np.savez(out / "labels.npz", at=at, cost=cost, unit=unit, **found)
    ok = found["ok"]
    decided = {k: np.mean(np.abs(found[k][ok]) == 1).round(3) for k in ("y10", "y20")}
    years = at.astype("datetime64[ms]").astype("datetime64[Y]")
    print(f"{len(at):,} moments, no price {np.sum(~ok)}, unit in basis points by year",
          {str(k): round(float(np.median(unit[years == k]) * 1e4), 1) for k in np.unique(years)})
    print("decided", decided, "cost in basis points by year", {str(k): round(float(np.median(cost[years == k])), 2) for k in np.unique(years)})


if __name__ == "__main__":
    main(*sys.argv[1:5])
