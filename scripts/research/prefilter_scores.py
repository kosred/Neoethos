"""Which score lets the prefilter find a planted column? Invented prices and invented columns only.

python3 scripts/research/prefilter_scores.py [first round] [rounds]

One window of 7,430 hourly rows, as Stage 1 has on EURUSD H1 2019-2024 less one holding time. Prices are a random walk,
the labels are first passages (stop 1 ATR, target 2 ATR, 35 bars), one for each direction. 3,440 useless columns: a third
change every hour, a third every 4 hours, a third every 24. Their memory runs from 1 to 200 of their own bars, and their
first value comes anywhere up to 96% into the window, as with indicators of long periods. One planted column at a time:
the return of the next 24 hours (oracle), white noise with a correlation of 0.1 or 0.05 to it, and white noise alone.

  now      absolute correlation, what the prefilter ranks by
  month    the same after taking the mean of each month out of both series
  rows     correlation times the root of the rows it rests on
  overlap  correlation over its error when both series repeat themselves, up to the length of a trade
  shift    correlation against those of the labels moved by whole weeks
"""

import sys

import numpy as np

ROWS, COLUMNS, HOLD, KEPT, WEEK, MONTH = 7430, 3440, 35, 251, 120, 520
SCORES = ("now", "month", "rows", "overlap", "shift")


def market(rng):
    """Labels for longs and shorts, and the standardized return of the next 24 hours."""
    path = np.cumsum(rng.normal(0, 1, ROWS + HOLD + 1))
    ahead = np.lib.stride_tricks.sliding_window_view(path, HOLD + 1)[:ROWS]
    move, atr, out = ahead[:, 1:] - ahead[:, :1], 2.0, []
    for side in (move, -move):
        win, loss = [np.where(hit.any(1), hit.argmax(1), 999) for hit in (side >= 2 * atr, side <= -atr)]
        out.append(np.where(win < loss, 1.0, np.where(loss < win, -1.0, 0.0)))
    later = path[24 : ROWS + 24] - path[:ROWS]
    return out, (later - later.mean()) / later.std()


def useless(rng):
    x, start, bar = np.empty((COLUMNS, ROWS)), np.empty(COLUMNS, int), np.empty(COLUMNS, int)
    for c in range(COLUMNS):
        bar[c] = (1, 4, 24)[c % 3]
        own, keep = ROWS // bar[c] + 2, np.exp(-1 / 200 ** rng.random())
        value = rng.normal(size=own)
        for k in range(1, own):
            value[k] = keep * value[k - 1] + np.sqrt(1 - keep * keep) * value[k]
        x[c] = np.repeat(value, bar[c])[:ROWS]
        start[c] = min(int(3 * 100 ** rng.random() * bar[c]), int(0.96 * ROWS))
    return x, start, bar


def correlation(x, y):
    x, y = x - x.mean(), y - y.mean()
    return abs((x * y).sum()) / np.sqrt((x * x).sum() * (y * y).sum() + 1e-12)


def echoes(x):
    """Autocorrelation from lag 1 up to the length of a trade."""
    x = x - x.mean()
    return np.array([(x[k:] * x[:-k]).sum() for k in range(1, HOLD)]) / (x * x).sum()


def score(column, start, labels):
    x, n = column[start:], ROWS - start
    ys = [y[start:] for y in labels]
    month = np.arange(ROWS)[start:] // MONTH
    size = np.maximum(np.bincount(month), 1)
    inside = lambda z: z - (np.bincount(month, z) / size)[month]
    plain = max(correlation(x, y) for y in ys)
    fade, own = 1 - np.arange(1, HOLD) / HOLD, echoes(x)
    error = [np.sqrt(max(1 + 2 * (fade * own * echoes(y)).sum(), 1) / n) for y in ys]
    moved = [max(correlation(x, np.roll(y, k)[start:]) for y in labels) for k in range(WEEK, ROWS // WEEK * WEEK, WEEK)]
    return (
        plain,
        max(correlation(inside(x), inside(y)) for y in ys),
        plain * np.sqrt(n),
        max(correlation(x, y) / e for y, e in zip(ys, error)),
        (plain - np.mean(moved)) / np.std(moved),
    )


def main(first=0, rounds=1):
    ranks, short, daily = [], [], []
    for seed in range(first, first + rounds):
        rng = np.random.default_rng(1000 + seed)
        labels, later = market(rng)
        x, start, bar = useless(rng)
        noise = rng.normal(size=ROWS)
        planted = {"oracle": later, "0.1": 0.1 * later + np.sqrt(0.99) * noise, "0.05": 0.05 * later + np.sqrt(0.9975) * noise, "noise": noise}
        all_scores = np.array([score(c, s, labels) for c, s in zip(x, start)])
        ranks.append([1 + (all_scores > score(c, 0, labels)).sum(0) for c in planted.values()])
        kept = np.argsort(-all_scores, axis=0)[:KEPT]
        short.append((ROWS - start[kept] < 0.1 * ROWS).mean(0))
        daily.append((bar[kept] == 24).mean(0))
        print(seed, dict(zip(SCORES, np.array(ranks[-1]).T.tolist())), flush=True)
    ranks = np.array(ranks)
    print(f"rank of each planted column among {COLUMNS:,} useless ones, and rounds of {rounds} in which it stays in {KEPT} places")
    for k, name in enumerate(SCORES):
        cells = "  ".join(f"{p} {int(np.median(ranks[:, j, k]))} ({(ranks[:, j, k] <= KEPT).sum()})" for j, p in enumerate(planted))
        print(f"  {name:8s} {cells}  kept: daily {np.mean(daily, 0)[k]:.0%}, with under a tenth of the rows {np.mean(short, 0)[k]:.1%}")


if __name__ == "__main__":
    main(*map(int, sys.argv[1:3]))
