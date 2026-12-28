"""Eleven textbook indicators written from their definitions, nothing from the engine. Each says +1 (up), -1 (down) or 0.

Every value at bar k uses the bars up to k and no later one (`python3 indicators.py` checks it)."""
import numpy as np
import pandas as pd
from numba import njit

NAMES = ["above EMA 20", "above EMA 50", "above EMA 200", "EMA 20 above 50", "MACD above signal", "RSI above 50", "stochastic above 50",
         "DI+ above DI-", "above the cloud", "supertrend", "last swing broken"]


@njit
def ema(x, n):
    out, a = np.empty(len(x)), 2.0 / (n + 1)
    out[0] = x[0]
    for k in range(1, len(x)):
        out[k] = out[k - 1] + a * (x[k] - out[k - 1])
    return out


@njit
def wilder(x, n):
    out = np.empty(len(x))
    out[0] = x[0]
    for k in range(1, len(x)):
        out[k] = out[k - 1] + (x[k] - out[k - 1]) / n
    return out


def true_range(h, l, c):
    before = np.r_[c[0], c[:-1]]
    return np.maximum(h, before) - np.minimum(l, before)


def rsi(c, n=14):
    d = np.diff(c, prepend=c[0])
    up, down = wilder(np.maximum(d, 0), n), wilder(np.maximum(-d, 0), n)
    return 100 * up / np.maximum(up + down, 1e-12)


@njit
def supertrend(h, l, c, atr, times=3.0):
    out, up, down, way = np.zeros(len(c)), -np.inf, np.inf, 1.0
    for k in range(len(c)):
        mid = (h[k] + l[k]) / 2
        low, high = mid - times * atr[k], mid + times * atr[k]
        if k and c[k - 1] > up:
            low = max(low, up)
        if k and c[k - 1] < down:
            high = min(high, down)
        if way > 0 and k and c[k] < up:
            way = -1.0
        elif way < 0 and k and c[k] > down:
            way = 1.0
        up, down, out[k] = low, high, way
    return out


@njit
def swings(h, l, c, wing=2):
    """The side of the last break: the close beyond the last confirmed swing. A swing is confirmed `wing` bars after it."""
    out, top, bottom, way = np.zeros(len(c)), np.nan, np.nan, 0.0
    for k in range(len(c)):
        m = k - wing
        if m >= wing:
            if h[m] == h[m - wing : k + 1].max():
                top = h[m]
            if l[m] == l[m - wing : k + 1].min():
                bottom = l[m]
        if c[k] > top:
            way = 1.0
        elif c[k] < bottom:
            way = -1.0
        out[k] = way
    return out


def votes(h, l, c):
    high = lambda n: pd.Series(h).rolling(n).max().to_numpy()
    low = lambda n: pd.Series(l).rolling(n).min().to_numpy()
    e20, e50, e200 = ema(c, 20), ema(c, 50), ema(c, 200)
    macd = ema(c, 12) - ema(c, 26)
    k = pd.Series(100 * (c - low(14)) / np.maximum(high(14) - low(14), 1e-12)).rolling(3).mean().to_numpy()
    up, down = np.diff(h, prepend=h[0]), -np.diff(l, prepend=l[0])
    plus = wilder(np.where((up > down) & (up > 0), up, 0.0), 14)
    minus = wilder(np.where((down > up) & (down > 0), down, 0.0), 14)
    middle = lambda n: (high(n) + low(n)) / 2
    shift = lambda x: np.r_[np.full(26, np.nan), x[:-26]]  # today's cloud was drawn 26 bars ago
    a, b = shift((middle(9) + middle(26)) / 2), shift(middle(52))
    cloud = (c > np.maximum(a, b)).astype(float) - (c < np.minimum(a, b))
    out = np.stack([np.sign(c - e20), np.sign(c - e50), np.sign(c - e200), np.sign(e20 - e50), np.sign(macd - ema(macd, 9)), np.sign(rsi(c) - 50),
                    np.sign(k - 50), np.sign(plus - minus), cloud, supertrend(h, l, c, wilder(true_range(h, l, c), 10)), swings(h, l, c)])
    out[:, :200] = np.nan
    return out


if __name__ == "__main__":
    rng = np.random.default_rng(1)
    c = 1 + np.cumsum(rng.normal(0, 1e-4, 3000))
    h, l = c + np.abs(rng.normal(0, 1e-4, 3000)), c - np.abs(rng.normal(0, 1e-4, 3000))
    whole = votes(h, l, c)
    for cut in (700, 1500, 2999):
        assert np.array_equal(whole[:, :cut], votes(h[:cut], l[:cut], c[:cut]), equal_nan=True), "a later bar changes an earlier vote"
    rising = np.linspace(1, 2, 400) + 0.003 * np.sin(np.arange(400))  # a climb with small waves: everything says up, only the MACD hovers
    for sign, line in ((1, rising), (-1, 3 - rising)):
        said = np.delete(votes(line + 0.0005, line - 0.0005, line), 4, 0)[:, 250:]
        assert (said == sign).all(), [n for n, x in zip(np.delete(NAMES, 4), said) if (x != sign).any()]
    # against a second way to compute them
    s = pd.Series(c)
    assert np.allclose(ema(c, 20), s.ewm(span=20, adjust=False).mean())
    d = s.diff().fillna(0)
    u, w = (d.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean(), (-d.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean())
    assert np.allclose(rsi(c)[50:], (100 - 100 / (1 + u / w))[50:])
    print("no look ahead, a steady climb gives one answer, EMA and RSI as pandas computes them")
