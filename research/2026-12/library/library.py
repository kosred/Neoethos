"""A library of intraday rules that switch on and off by themselves (PREREG_library.md).

python3 library.py <folder with m1_*.npz of cache.py> [pair ...]
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

COST = {"EURUSD": 1.0, "GBPUSD": 1.4, "AUDUSD": 1.2, "NZDUSD": 1.6, "USDJPY": 1.1, "USDCHF": 1.35, "USDCAD": 1.45}
WINDOWS, HOLDS, TLIMIT, TRADES = (10, 40, 160), (1, 4, 16), 2.0, 20
SLOTS, QUARTER, CHEAP, SHIFTS = 52, 900_000, 0.6, 40


def conditions(b):
    """Yes/no facts known at the close of each 15-minute bar."""
    o, h, l, c = b.open, b.high, b.low, b.close
    step = c.diff()
    vol = step.rolling(480, 240).std()
    out = {}

    def bands(name, x, edges):
        edges = [-np.inf, *edges, np.inf]
        for k in range(len(edges) - 1):
            out[f"{name}_{k}"] = (x >= edges[k]) & (x < edges[k + 1])

    for n in (1, 2, 4, 8, 16, 32, 96):
        bands(f"move{n}", (c - c.shift(n)) / (vol * n**0.5), [-1, 0, 1])
    for n in (8, 32, 96, 480):
        top, low = h.rolling(n).max(), l.rolling(n).min()
        bands(f"place{n}", (c - low) / (top - low).replace(0, np.nan), [0.2, 0.8])
    for n in (14, 42):
        up = step.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
        down = (-step.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
        bands(f"rsi{n}", 100 * up / (up + down).replace(0, np.nan), [30, 50, 70])
    for n in (20, 80, 320):
        bands(f"mean{n}", (c - c.ewm(span=n, adjust=False).mean()) / (vol * n**0.5), [-0.5, 0, 0.5])
    bands("calm", step.rolling(16).std() / vol, [0.7, 1.3])
    bands("calmer", step.rolling(96).std() / step.rolling(960, 480).std(), [0.7, 1.3])
    size = (h - l).replace(0, np.nan)
    out["body_up"], out["body_down"] = (c - o) / size > 0.6, (o - c) / size > 0.6
    out["doji"] = (c - o).abs() / size < 0.2
    out["wick_up"] = (h - np.maximum(o, c)) / size > 0.5
    out["wick_down"] = (np.minimum(o, c) - l) / size > 0.5
    end = b.index + pd.Timedelta(minutes=15)
    local = end.tz_localize("UTC").tz_convert("Europe/London")
    for x in range(7, 20):
        out[f"hour{x}"] = pd.Series(local.hour == x, b.index)
    for x in range(5):
        out[f"day{x}"] = pd.Series(local.dayofweek == x, b.index)
    # Days run on London time, and a bar belongs to the day it opens in.
    opened = b.index.tz_localize("UTC").tz_convert("Europe/London")
    day = pd.Series(opened.date, b.index)
    daily = pd.DataFrame({"h": h.groupby(day).max(), "l": l.groupby(day).min(), "o": o.groupby(day).first(), "c": c.groupby(day).last()})
    old = daily.shift(1)
    prior = {k: day.map(old[k]).astype(float) for k in old}
    since = c - day.map(daily["o"]).astype(float)
    out["yesterday_up"], out["yesterday_down"] = prior["c"] > prior["o"], prior["c"] < prior["o"]
    out["today_up"], out["today_down"] = since > 4 * vol, since < -4 * vol
    out["over_high"], out["under_low"] = c > prior["h"], c < prior["l"]
    asia = pd.Series(opened.hour < 7, b.index)
    top = h.where(asia).groupby(day).transform("max").where(~asia)
    low = l.where(asia).groupby(day).transform("min").where(~asia)
    out["asia_over"], out["asia_under"] = c > top, c < low
    out["asia_inside"] = (c <= top) & (c >= low)
    gap = pd.DataFrame({"up": l > h.shift(2), "down": h < l.shift(2)})
    out["fvg_up"], out["fvg_down"] = gap.up.rolling(8).max() > 0, gap.down.rolling(8).max() > 0
    broke = pd.DataFrame({"up": c > h.shift(1).rolling(20).max(), "down": c < l.shift(1).rolling(20).min()})
    out["break_up"], out["break_down"] = broke.up.rolling(4).max() > 0, broke.down.rolling(4).max() > 0
    out["three_up"] = (step > 0) & (step.shift(1) > 0) & (step.shift(2) > 0)
    out["three_down"] = (step < 0) & (step.shift(1) < 0) & (step.shift(2) < 0)
    return list(out), np.stack([np.asarray(v.fillna(False), bool) for v in out.values()], 1)


def sessions(folder, pair):
    """Days x 52 decisions x facts, and the 53 prices each day trades at, in pips."""
    z = np.load(Path(folder) / f"m1_{pair}.npz")
    ms = z["ms"]
    first = np.r_[True, ms[1:] // QUARTER != ms[:-1] // QUARTER]
    at = np.nonzero(first)[0]
    last = np.r_[at[1:], len(ms)] - 1
    bars = pd.DataFrame(
        {"open": z["open"][at], "high": np.maximum.reduceat(z["high"], at), "low": np.minimum.reduceat(z["low"], at), "close": z["close"][last]},
        index=pd.to_datetime(ms[at] // QUARTER * QUARTER, unit="ms"),
    )
    names, facts = conditions(bars)
    starts = ms[at] // QUARTER * QUARTER
    pip = 0.01 if "JPY" in pair else 0.0001
    days, book, price = [], [], []
    for day in pd.date_range("2012-01-02", "2024-12-31", freq="B"):
        seven = int((day + pd.Timedelta(hours=7)).tz_localize("Europe/London").timestamp() * 1000)
        when = seven + QUARTER * np.arange(SLOTS + 1)
        i = np.searchsorted(ms, when)
        k = np.searchsorted(starts, when[:-1] - QUARTER)
        if i[-1] >= len(ms) or (ms[i] - when > 600_000).any() or (starts[np.minimum(k, len(starts) - 1)] != when[:-1] - QUARTER).any():
            continue
        days.append(day)
        book.append(facts[k])
        price.append(z["open"][i] / pip)
    return names, np.array(days, "datetime64[D]"), np.array(book), np.array(price)


def scores(book, price):
    """Gross pips and trades of every pair of facts, per day and holding time."""
    days, _, facts = book.shape
    gross = np.zeros((len(HOLDS), days, facts, facts), np.float32)
    count = np.zeros((days, facts, facts), np.float32)
    for d in range(days):
        f = book[d].astype(np.float32)
        count[d] = f.T @ f
        for a, hold in enumerate(HOLDS):
            out = price[d][np.minimum(np.arange(SLOTS) + hold, SLOTS)] - price[d][:SLOTS]
            gross[a, d] = f.T @ (f * out[:, None].astype(np.float32))
    return gross, count


def switched_on(gross, count, cost, window):
    """+1 long, -1 short, 0 asleep, per day, from the `window` days before it."""
    holds, days, facts, _ = gross.shape
    on = np.zeros(gross.shape, np.int8)
    upper = np.triu(np.ones((facts, facts), bool))
    for a in range(holds):
        s = {k: np.zeros((facts, facts)) for k in ("g", "n", "gg", "gn", "nn")}
        for d in range(days):
            if d >= window:
                enough = upper & (s["n"] >= TRADES)
                for side in (1, -1):
                    mean = (side * s["g"] - cost * s["n"]) / window
                    square = (s["gg"] - 2 * side * cost * s["gn"] + cost**2 * s["nn"]) / window
                    spread = np.sqrt(np.maximum(square - mean**2, 1e-9) / (window - 1))
                    on[a, d][enough & (mean > TLIMIT * spread)] = side
            for sign, e in ((1, d), (-1, d - window)):
                if e >= 0:
                    g, n = gross[a, e].astype(float), count[e].astype(float)
                    s["g"] += sign * g
                    s["n"] += sign * n
                    s["gg"] += sign * g * g
                    s["gn"] += sign * g * n
                    s["nn"] += sign * n * n
    return on


def positions(book, on):
    """The average vote of the rules that are on, one net position per bar."""
    days = book.shape[0]
    out = np.zeros((days, SLOTS))
    for d in range(days):
        votes, voters = np.zeros(SLOTS), np.zeros(SLOTS)
        f = book[d].astype(np.float32)
        for a, hold in enumerate(HOLDS):
            if on[a, d].any():
                w = on[a, d].astype(np.float32)
                now, all_ = ((f @ w) * f).sum(1), ((f @ np.abs(w)) * f).sum(1)
                window = np.tril(np.ones((SLOTS, SLOTS))) - np.tril(np.ones((SLOTS, SLOTS)), -hold)
                votes += window @ now
                voters += window @ all_
        out[d] = np.divide(votes, voters, out=np.zeros(SLOTS), where=voters > 0.5)
    return out


def money(position, price, cost):
    gross = (position * np.diff(price, axis=1)).sum(1)
    turns = np.abs(np.diff(np.pad(position, ((0, 0), (1, 1))), axis=1)).sum(1) / 2
    return gross, gross - cost * turns, turns


def tstat(x):
    e = x - x.mean()
    var = (e @ e + 2 * sum((1 - k / 5) * (e[k:] @ e[:-k]) for k in range(1, 5))) / len(e)
    return x.mean() / np.sqrt(var / len(e)) if var > 0 else 0.0


def report(label, position, price, cost, since):
    gross, net, turns = (x[since:] for x in money(position, price, cost))
    half = len(net) // 2
    each = gross.sum() / max(turns.sum(), 1e-9)
    cheap = gross - CHEAP * cost * turns
    print(
        f"{label:22s} gross {gross.mean():+6.2f} pips a day (t {tstat(gross):+5.2f}), {each:+5.2f} per full trade against a cost of {cost:.2f} | "
        f"net {net.mean():+6.2f} (t {tstat(net):+6.2f}), halves {net[:half].mean():+6.2f} {net[half:].mean():+6.2f} | cheap {cheap.mean():+6.2f} (t {tstat(cheap):+6.2f}) | "
        f"{turns.mean():4.1f} trades a day"
    )
    return gross, net


def study(pair, names, book, price, shifts=SHIFTS):
    cost, days = COST[pair], len(book)
    gross, count = scores(book, price)
    since = 520  # two years for STATIC, the same start for all
    rng = np.random.default_rng(1)
    total = switched_on(gross[:, :since], count[:since], cost, since - 1)[:, -1]
    fixed = np.repeat(total[:, None], days, 1)
    report(f"{pair} STATIC {int((total != 0).sum())}", positions(book, fixed), price, cost, since)
    for window in WINDOWS:
        on = switched_on(gross, count, cost, window)
        awake = (on != 0).sum((0, 2, 3))[since:]
        # Do the rules that are on earn before costs on their next day?
        own = (on * gross).sum((0, 2, 3))[since:].sum() / max((np.abs(on) * count[None]).sum((0, 2, 3))[since:].sum(), 1)
        position = positions(book, on)
        g, net = report(f"{pair} LIBRARY W={window}", position, price, cost, since)
        late = []
        for shift in rng.integers(200, min(1500, days // 2), shifts):
            _, x, _ = money(positions(book, np.roll(on, shift, 1)), price, cost)
            late.append(x[since:].mean())
        beats = np.mean(np.array(late) < net.mean()) if late else np.nan
        half = len(net) // 2
        ok = tstat(net) >= 2.9 and net[:half].mean() > 0 and net[half:].mean() > 0 and beats >= 0.95
        print(f"{'':22s} awake {awake.mean():.0f} rules a day (0 on {np.mean(awake == 0):.0%} of days), {own:+.3f} pips per signal next day, beats {beats:.0%} of the shifted lists -> {'PASS' if ok else 'FAIL'}")


def planted(book, price, names, pips=3.0):
    """Every bar where one rule fires moves its way by `pips`, 120 days on, 120 off."""
    a, b = names.index("move4_0"), names.index("place32_0")
    price = price.copy()
    for d in range(len(book)):
        if (d // 120) % 2 == 0:
            price[d, 1:] += np.cumsum((book[d][:, a] & book[d][:, b]) * pips)
    return price


def main():
    pairs = sys.argv[2:] or list(COST)
    for pair in pairs:
        names, days, book, price = sessions(sys.argv[1], pair)
        rules = len(names) * (len(names) + 1) // 2 * 2 * len(HOLDS)
        print(f"== {pair}: {len(days)} days {days[0]} to {days[-1]}, {len(names)} facts, {rules} rules", flush=True)
        if pair == "EURUSD":
            cut = len(book) // 2
            other = price.copy()
            other[cut:] += np.random.default_rng(5).normal(0, 9, other[cut:].shape).cumsum(1)
            same = []
            for window in WINDOWS:
                old, new = (positions(book, switched_on(*scores(book, p), COST[pair], window)) for p in (price, other))
                same.append(np.array_equal(old[: cut + 1], new[: cut + 1]))
            print("no position up to the change moves:", same)
            print("-- planted signal, to see that the test can see")
            study(pair, names, book, planted(book, price, names), shifts=5)
            print("-- real prices")
        study(pair, names, book, price)


if __name__ == "__main__":
    main()
