"""Other ways out of the map's trades: break even, trailing stops, targets, half the position, half the time. Same entries, same size of the position, every real quote of 2016 to 2024,
results in the first risk (the distance of the stop that the map uses) after commission. Tried after the final look, on the open years only; nothing of it is in the map.

python3 flow_exits.py <folder of flow_map.py with trades.csv> <rows.csv.gz>"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from fix_burst import by_week
from flow_map import DAYS, FEE, STOP, read


def ways(r, sec, way, spread, whole):
    """What each way out gives. A stop is filled at the first quote beyond it, a target at its own price."""
    if not whole or len(way) < 3:
        return None
    risk = STOP * r["swing"]
    way, fee, last = way / risk, FEE[r["pair"][:3]] / risk, len(way) - 1
    first = lambda hit: int(hit.argmax()) if hit.any() else last
    peak = np.maximum.accumulate(np.r_[0.0, way[:-1]])
    end = first(way <= -1)
    as_is, half = way[end], np.searchsorted(sec, (r["from"] + r["to"]) / 2)
    out = {"as it is": as_is, "no stop": way[last]} | {f"stop {x:g} times as far": way[first(way <= -x)] for x in (0.5, 0.75, 1.5)}
    then = min(np.searchsorted(sec, sec[min(half, last)] + 1), last)  # one second to notice and to act
    for name, true in (("losing", way[min(half, last)] < fee), ("losing half a risk", way[min(half, last)] < fee - 0.5), ("winning", way[min(half, last)] > fee)):
        out[f"half time, out when {name}"] = way[min(end, then)] if true and end > half else as_is  # a stop within that second comes first
    for x in (0.5, 1):
        out[f"break even after {x:g}"] = way[first(way <= np.where(peak >= x, fee, -1))]
        out[f"trailing {x:g}"] = way[first(way <= np.maximum(peak - x, -1))]
    for x in (0.5, 1, 2):
        there = way[: end + 1].max() >= x
        out[f"target {x:g}"] = x if there else as_is
        out[f"half off at {x:g}"] = (x + as_is) / 2 if there else as_is
    return {name: value - fee for name, value in out.items()}


def main(folder, target):
    t = pd.read_csv(Path(folder) / "trades.csv", parse_dates=["day"])
    d = read(t, ways)
    names = list(d.columns[d.columns.get_loc("as it is") :])
    d[["place", "pair", "day", "start", "end", "side", *names]].to_csv(target, index=False, float_format="%.3f")
    week = ((d["day"] - DAYS[0]).dt.days // 7).to_numpy()
    print(f"{len(d)} trades, in first risks after spread and commission")
    for name in names:
        said = []
        for a, b in ((2016, 2020), (2021, 2024)):
            k = d["day"].dt.year.between(a, b).to_numpy()
            x, was = d.loc[k, name].to_numpy(), d.loc[k, "as it is"].to_numpy()
            daily = pd.Series(x).groupby(d.loc[k, "day"].to_numpy()).sum().reindex(DAYS[(DAYS.year >= a) & (DAYS.year <= b)], fill_value=0.0)
            text = "" if name == "as it is" else f", {(x - was).mean():+.3f} against as it is (t {by_week(x - was, week[k])[1]:+.1f})"
            said.append(f"{a}-{b}: {x.mean():+.3f} (t {by_week(x, week[k])[1]:+.1f}), won {(x > 0).mean():.0%}, a winner {x[x > 0].mean() / -x[x <= 0].mean():.2f} times a loser, Sharpe {daily.mean() / daily.std() * np.sqrt(260):.2f}{text}")
        print(f"   {name}: " + " | ".join(said))


if __name__ == "__main__":
    main(*sys.argv[1:])
