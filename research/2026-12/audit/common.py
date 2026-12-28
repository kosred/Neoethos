"""What the checks share: our table of indicators with the candles behind it, the minute prices, and a trade followed minute by minute."""
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

PIP, COST = 1e-4, 0.95  # spread 0.30 and commission 0.65
WIDTH = {"M3": 3, "M5": 5, "M15": 15, "H1": 60}
WAYS = ("fixed", "break even at the first +stop", "half at +stop, the rest to break even", "trailing at the distance of the stop")


class Table:
    """The table of ../bucket/features.py: one row per column, one value per decision moment."""

    def __init__(self, data):
        self.data = Path(data)
        z = np.load(self.data / "labels.npz")
        self.at, self.last, self.first = z["at"], z["last"], z["y10"]
        self.row = {name: i for i, name in enumerate((self.data / "columns.txt").read_text().split("\n"))}
        self.now = np.load(self.data / "now.npy", mmap_mode="r")
        self.levels = {int(x) for x in (self.data / "levels.txt").read_text().split()}

    def candles(self, tf):
        """Open, high, low, close, volume, their start, and for every moment the last candle that has closed."""
        u = pd.read_csv(self.data / f"csv/{tf}.csv")
        start = u["timestamp_ms"].to_numpy()
        return [u[c].to_numpy(float) for c in ("open", "high", "low", "close", "volume")], start, np.searchsorted(start, self.at - WIDTH[tf] * 60_000, side="right") - 1

    def ours(self, name):
        return np.array(self.now[self.row[name]])


def minutes(source):
    m = np.load(source)
    ms, first = np.unique(m["ms"], return_index=True)
    return ms, *(m[k][first] for k in ("open", "high", "low", "close"))


def entries(ledger):
    """The hours at which the bucket spoke on EURUSD, and its side."""
    t = pd.read_csv(ledger)
    t = t[(t["bucket"] == "triples_dir10") & (t["way"] == "all")]
    at = pd.to_datetime(t["utc"]).astype("datetime64[ms]").astype("int64").to_numpy()
    order = np.argsort(at)
    return at[order], np.where(t["side"] == "long", 1, -1)[order]


@njit
def follow(ms, O, H, L, i, side, way, stop, goal, until):
    """Pips before costs and the minute of the exit. The stop counts when stop and target lie in one minute."""
    p, floor, got, part, best, k = O[i], -stop, 0.0, 1.0, 0.0, i
    while k < len(ms) and ms[k] < until:
        low, high = ((L[k] - p) / PIP, (H[k] - p) / PIP) if side > 0 else ((p - H[k]) / PIP, (p - L[k]) / PIP)
        if low <= floor + 1e-5:
            return got + part * floor, k
        if way != 3 and high >= goal - 1e-5:
            return got + part * goal, k
        if high >= stop and part == 1.0:
            if way == 1:
                floor = max(floor, 0.0)
            if way == 2:
                got, part, floor = 0.5 * stop, 0.5, 0.0
        if way == 3:
            best = max(best, high)
            floor = max(floor, best - stop)
        k += 1
    k = min(k, len(ms) - 1)
    return got + part * side * (O[k] - p) / PIP, k
