"""Break even, a part taken early, a trailing stop: what they do for the entries of our bucket, for the same hours with a coin, and for an invented signal.

python3 look_after.py <../bucket/ledger.csv> <m1 npz>    EURUSD, stop 10, target 20, 0.95 pip a round trip, one position at a time. The years were seen before."""
import sys

import numpy as np
import pandas as pd

from common import COST, WAYS, entries, follow, minutes


def account(ms, O, H, L, at, end, side, way):
    """Net pips of the trades that a single position leaves room for, and when they began."""
    free, net, began = -1, [], []
    for t, stop_at, s in zip(at, end, side):
        i = np.searchsorted(ms, t)
        if i < len(ms) and ms[i] - t < 300_000 and i > free:
            pips, free = follow(ms, O, H, L, i, s, way, 10.0, 20.0, stop_at)
            net.append(pips - COST)
            began.append(t)
    return np.array(net), np.array(began)


def show(name, runs):
    net = np.concatenate([n for n, _ in runs])
    clustered = ""
    if len(runs) == 1:
        week = (runs[0][1] // 86_400_000 + 3) // 7
        g = pd.Series(net).groupby(week).agg(["sum", "count"])
        clustered = f" (t {net.mean() / (np.sqrt(((g['sum'] - net.mean() * g['count']) ** 2).sum()) / len(net)):+.1f})"
    worst, months = [], []
    for n, at in runs:
        money = np.cumprod(1 + 0.01 * n / 10)
        worst.append((1 - money / np.maximum.accumulate(money)).max())
        months.append(pd.Series(1 + 0.01 * n / 10).groupby(pd.to_datetime(at, unit="ms").to_period("M")).prod().mean() - 1)
    print(f"   {name:62s} {len(net) / len(runs):6.0f} trades, above 0 {np.mean(net > 0):5.1%}, {net.mean():+.2f} pip each{clustered}; at 1% risk {np.mean(months):+.1%} a month, deepest fall {np.mean(worst):.0%}")


def main(ledger, source):
    ms, O, H, L, _ = minutes(source)
    at, side = entries(ledger)
    london = pd.to_datetime(at, unit="ms", utc=True).tz_convert("Europe/London")
    night = (london.normalize() + pd.Timedelta(hours=21)).as_unit("ms").asi8
    rng = np.random.default_rng(1)
    for name, end in (("until 21:00 London", night), ("two hours at most", np.minimum(night, at + 120 * 60_000))):
        print(f"the hours of the bucket, {name}")
        for way, label in enumerate(WAYS):
            show(f"bucket, {label}", [account(ms, O, H, L, at, end, side, way)])
            show(f"coin, {label}", [account(ms, O, H, L, at, end, rng.choice([-1, 1], len(at)), way) for _ in range(20)])
    print("an invented signal: every hour 08:00 to 16:00 London 2019 to 2024, one in four, two hours at most; it names the better side in so many cases")
    clock = pd.to_datetime(ms, unit="ms", utc=True).tz_convert("Europe/London")
    at = ms[(clock.year >= 2019) & (clock.hour >= 8) & (clock.hour < 17) & (clock.minute == 0) & (clock.dayofweek < 5)]
    start = np.searchsorted(ms, at)
    end = at + 120 * 60_000
    long, short = (np.array([follow(ms, O, H, L, i, s, 0, 10.0, 20.0, e)[0] for i, e in zip(start, end)]) for s in (1, -1))
    better = np.where(long >= short, 1, -1)
    for right in (0.50, 0.55, 0.60, 0.65):
        told = [np.where(rng.random(len(at)) < right, better, -better) for _ in range(12)]
        for way, label in enumerate(WAYS):
            show(f"right {right:.0%}, {label}", [account(ms, O, H, L, at[k % 4 :: 4], end[k % 4 :: 4], s[k % 4 :: 4], way) for k, s in enumerate(told)])


if __name__ == "__main__":
    main(*sys.argv[1:3])
