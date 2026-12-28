"""Top-down as traders teach it: direction from D1, H4 and H1, entry on M5 or M15, stop behind the pullback. See PREREG.md.

python3 topdown.py theory <dir with m1_PAIR.npz> <out dir>   is the direction right more often when more indicators agree?
python3 topdown.py trades <dir> <out dir>                    every rule of the table, chosen on 2012-2018, judged on 2019-2024
python3 topdown.py test"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bucket"))
from evaluate import by_week
from labels import first, starts
from pair import moments

from indicators import NAMES, rsi, votes

# usual spread in pips; the commission is 6.5 dollars a lot
SPREAD = {"EURUSD": 0.3, "GBPUSD": 0.5, "AUDUSD": 0.4, "NZDUSD": 0.6, "USDJPY": 0.4, "USDCHF": 0.5, "USDCAD": 0.5}
BIAS, JUDGED = ("D1", "H4", "H1"), 1_546_300_800_000  # judged from 2019-01-01
STEPS = [0, 0.2, 0.4, 0.6, 0.8, 0.9, 1.01]
HOUR, DAY = 3_600_000, 86_400_000
AGREE, REWARD, HOLD, ENTRY = (0.5, 0.7, 0.9), (2.0, 3.0, 5.0), ("day", "week"), ("M5", "M15")
PULLBACK, MINOR, OVERSOLD = 12, 3, 40.0
SWAP = 0.5  # pips a night, always against us


def load(folder, pair):
    z, scale = np.load(Path(folder) / f"m1_{pair}.npz"), 100 if pair.endswith("JPY") else 1
    ms, k = np.unique(z["ms"], return_index=True)
    assert ms[-1] < 1_735_689_600_000
    return (ms, *(z[n][k] / scale for n in ("open", "high", "low", "close")))


def new_york(ms):
    """Milliseconds of a clock on which the trading day of New York (17:00 to 17:00) runs from midnight to midnight."""
    hours, where = np.unique(ms // HOUR, return_inverse=True)
    local = pd.to_datetime(hours * HOUR, unit="ms", utc=True).tz_convert("America/New_York").tz_localize(None)
    return (local.astype("datetime64[ms]").astype(np.int64).to_numpy() + 7 * HOUR)[where] + ms % HOUR


def bars(tf, ms, O, H, L, C):
    """High, low, close and the minute from which the bar is known: the first one of the next bar."""
    clock = new_york(ms) if tf in ("D1", "H4") else ms
    width = {"D1": DAY, "H4": 4 * HOUR, "H1": HOUR, "M15": HOUR // 4, "M5": HOUR // 12}[tf]
    a = np.flatnonzero(np.r_[True, np.diff(clock // width) != 0])
    return np.maximum.reduceat(H, a)[:-1], np.minimum.reduceat(L, a)[:-1], C[a[1:] - 1], ms[a[1:]]


def bias(data):
    """The votes of the three high charts and when each of them is known."""
    out = {}
    for tf in BIAS:
        h, l, c, known = bars(tf, *data)
        out[tf] = votes(h, l, c), known
    return out


def agreement(high, at):
    """At each time: (up votes minus down votes) / 33, and 0 when the day and the four hours do not point the same way."""
    sums = []
    for tf in BIAS:
        v, known = high[tf]
        k = np.searchsorted(known, at, side="right") - 1
        sums.append(np.where(k >= 0, v[:, np.maximum(k, 0)].sum(0), np.nan))
    total = sum(sums) / (len(NAMES) * len(BIAS))
    return total, np.where(np.sign(sums[0]) == np.sign(sums[1]), total, 0.0)


def theory(folder, out):
    table = []
    for pair in SPREAD:
        data = load(folder, pair)
        ms, O, H, L, C = data
        at, end, unit = moments(ms, H, L)
        keep = (at % DAY >= 0) & np.isin(pd.to_datetime(at, unit="ms", utc=True).tz_convert("Europe/London").hour, range(7, 18))
        at, end, unit = at[keep], end[keep], unit[keep]
        i, j, ok, _ = starts(ms, C, at, end)
        total, _ = agreement(bias(data), at)
        both = [np.concatenate([first(i[k : k + 1], j[k : k + 1], ok[k : k + 1], O, H, L, n * unit[k]) for k in range(len(at))]) for n in (1, 2)]
        table.append(pd.DataFrame({"pair": pair, "at": at, "total": total, "one": both[0], "two": both[1]}))
        print(pair, len(at), flush=True)
    t = pd.concat(table).dropna()
    t["week"], t["size"], t["side"] = (t["at"] // DAY + 3) // 7, t["total"].abs(), np.sign(t["total"])
    t.to_parquet(Path(out) / "theory.parquet")
    for name in ("one", "two"):
        print(f"\nfirst of + or - {name} unit{'s' if name == 'two' else ''}: how often the side of the majority is right")
        for label, part in [("all pairs", t), ("to 2018", t[t["at"] < JUDGED]), ("from 2019", t[t["at"] >= JUDGED])] + list(t.groupby("pair")):
            cells = []
            for lo, hi in zip(STEPS, STEPS[1:]):
                q = part[(part["size"] >= lo) & (part["size"] < hi) & (part[name].abs() == 1) & (part["side"] != 0)]
                m, s = by_week((q["side"] == q[name]).to_numpy() - 0.5, q["week"].to_numpy())
                cells.append(f"{100 * lo:.0f}%+: {50 + 100 * m:.1f} (n {len(q):,}, t {s:+.1f})")
            print(f"   {label}: " + "  ".join(cells))


@njit
def follow(ms, O, H, L, C, i, end, side, stop, target):
    """From the open of minute i. Both in one minute counts as the stop. Returns pips and the minute after the end."""
    p = O[i]
    for k in range(i, len(ms)):
        if ms[k] >= end:
            return side * (O[k] - p) / 1e-4, k
        if side * ((L[k] if side > 0 else H[k]) - p) <= -stop + 1e-9:
            gap = side * (O[k] - p)
            return min(gap, -stop) / 1e-4, k + 1
        if side * ((H[k] if side > 0 else L[k]) - p) >= target - 1e-9:
            return target / 1e-4, k + 1
    return side * (C[-1] - p) / 1e-4, len(ms)


def candidates(tf, data, high):
    """Every trigger of the small chart: the pullback is behind it, the close breaks the minor high (or low). Known times only."""
    h, l, c, known = bars(tf, *data)
    r, s = rsi(c), pd.Series
    top, bottom = s(h).shift(1).rolling(MINOR).max().to_numpy(), s(l).shift(1).rolling(MINOR).min().to_numpy()
    low, peak = s(l).rolling(PULLBACK).min().to_numpy(), s(h).rolling(PULLBACK).max().to_numpy()
    up = (c > top) & (s(r).rolling(PULLBACK).min().to_numpy() < OVERSOLD)
    down = (c < bottom) & (s(r).rolling(PULLBACK).max().to_numpy() > 100 - OVERSOLD)
    q = np.flatnonzero(up | down)
    _, strict = agreement(high, known[q])
    side = np.where(up[q], 1, -1)
    good = np.sign(strict) == side
    q, side, strict = q[good], side[good], np.abs(strict[good])
    return known[q], side, np.where(side > 0, low[q] - 1e-4, peak[q] + 1e-4), strict


def trades(folder, out):
    rows = []
    for pair in SPREAD:
        data = load(folder, pair)
        ms, O, H, L, C = data
        high, frames = bias(data), {}
        days = pd.DataFrame(dict(zip(("at", "end", "unit"), moments(ms, H, L)))).drop_duplicates("end")
        for tf in ENTRY:
            t, side, level, strict = candidates(tf, data, high)
            local = pd.to_datetime(t, unit="ms", utc=True).tz_convert("Europe/London")
            d = np.searchsorted(days["end"].to_numpy(), t, side="right")
            good = np.isin(local.hour, range(7, 17)) & (local.dayofweek < 5) & (d < len(days) - 5)
            t, side, level, strict, d = (x[good] for x in (t, side, level, strict, d))
            i = np.searchsorted(ms, t)
            stop, unit = side * (O[i] - level), days["unit"].to_numpy()[d]
            good = (stop >= 0.3 * unit) & (stop <= 2 * unit) & (ms[i] - t < 5 * 60_000)
            frames[tf] = [x[good] for x in (i, side, stop, strict, d)]
        fee = lambda p: SPREAD[pair] + 0.65 * (p if pair.startswith("USD") else 1)
        ends = days["end"].to_numpy()
        for tf in ENTRY:
            for hold in HOLD:
                for reward in REWARD:
                    for need in AGREE:
                        free = 0
                        for i, side, stop, strict, d in zip(*frames[tf]):
                            if i < free or strict < need:
                                continue
                            pips, free = follow(ms, O, H, L, C, i, ends[d + (4 if hold == "week" else 0)], side, stop, reward * stop)
                            nights = np.searchsorted(ends, ms[min(free, len(ms) - 1)]) - d
                            rows.append((pair, tf, hold, reward, need, ms[i], side, stop / 1e-4, pips, pips - fee(O[i]) - SWAP * nights))
        print(pair, {tf: len(f[0]) for tf, f in frames.items()}, flush=True)
    pd.DataFrame(rows, columns=["pair", "entry", "hold", "reward", "agree", "at", "side", "stop", "pips", "net"]).to_parquet(Path(out) / "trades.parquet")
    report(Path(out) / "trades.parquet")


def line(g):
    r = (g["net"] / g["stop"]).to_numpy()
    m, t = by_week(r, ((g["at"] // DAY + 3) // 7).to_numpy())
    week = pd.Series(r).groupby(((g["at"] // DAY + 3) // 7).to_numpy()).sum()
    return m, t, (f"{len(g):,} trades, stop {g['stop'].median():.0f} pips, won {(r > 0).mean():.1%} (needs {r[r <= 0].mean() / (r[r <= 0].mean() - r[r > 0].mean()):.1%}), "
                  f"before costs {(g['pips'] / g['stop']).mean():+.3f}, after {m:+.3f} of the risk (t {t:+.1f}), best week {week.max():+.1f}, worst {week.min():+.1f} risks")


def report(source):
    r = pd.read_parquet(source)
    keys, best = ["entry", "hold", "reward", "agree"], (-9.0, None)
    for cell, g in r[r["at"] < JUDGED].groupby(keys):
        m, t, text = line(g)
        print(f"2012-2018 {cell}: {text}")
        best = max(best, (t, cell))
    print(f"\nchosen on 2012-2018: {best[1]}")
    later = r[r["at"] >= JUDGED]
    for cell, g in later.groupby(keys):
        m, t, text = line(g)
        verdict = f" -> {'PASS' if m > 0 and t >= 2 else 'FAIL'}" if cell == best[1] else ""
        print(f"2019-2024 {cell}: {text}{verdict}")
    g = later[(later[keys] == list(best[1])).all(axis=1)]
    for pair, p in g.groupby("pair"):
        print(f"   {pair}: {line(p)[2]}")


def test():
    n = 60
    ms = np.arange(n) * 60_000
    O = 1 + 1e-4 * np.r_[np.arange(30.0), 29 - np.arange(30.0)]
    H, L = O + 1e-4, O - 1e-4
    got = lambda *a: (lambda x: (round(x[0], 6), x[1]))(follow(ms, O, H, L, O, *a))
    assert got(0, 10**9, 1, 5e-4, 10e-4) == (10.0, 10)  # the high of minute 9 is 10 above the entry
    assert got(40, 10**9, 1, 5e-4, 10e-4) == (-5.0, 45) and got(40, 10**9, -1, 5e-4, 10e-4) == (10.0, 50)
    assert got(0, 5 * 60_000, 1, 50e-4, 50e-4) == (5.0, 5)
    # the New York day changes at 21:00 UTC in summer and at 22:00 in winter, H4 bars start at 17:00 New York
    for day, hour in (("2024-07-02", 21), ("2024-01-02", 22)):
        t = pd.Timestamp(f"{day}T{hour}:00Z").value // 1_000_000
        assert (new_york(np.array([t, t - 60_000])) // DAY)[0] - (new_york(np.array([t - 60_000]))[0] // DAY) == 1 and new_york(np.array([t]))[0] % (4 * HOUR) == 0
    # what comes later changes no trigger, no agreement and no stop
    rng = np.random.default_rng(3)
    m = 400 * 1440
    ms = 1_600_000_000_000 // 60_000 * 60_000 + np.arange(m) * 60_000
    C = 1.1 + np.cumsum(rng.normal(0, 0.6e-4, m))
    O = np.r_[C[0], C[:-1]]
    H, L = np.maximum(O, C) + 2e-5, np.minimum(O, C) - 2e-5
    whole, cut = (ms, O, H, L, C), m - 5000
    part = tuple(x[:cut] for x in whole)
    a, b = candidates("M5", whole, bias(whole)), candidates("M5", part, bias(part))
    k = len(b[0])
    assert k > 500 and all(np.array_equal(x[:k], y) for x, y in zip(a, b)) and (a[0][k:] >= ms[cut - 1]).all()
    print(f"fills, New York day, {k:,} triggers untouched by later prices: as they should be")


if __name__ == "__main__":
    {"theory": theory, "trades": trades}[sys.argv[1]](*sys.argv[2:4]) if sys.argv[1] != "test" else test()
