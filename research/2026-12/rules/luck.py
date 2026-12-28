"""How good does the best of 531,440 IF rules look by luck alone? Invented prices only, for the design in PR #62.

Twelve yes/no facts, from closes that end a minute before the start: for 5, 15, 30 and 60 changes, close above the
average of the window, close above where the window began (the same as a simple RSI above 50), more travel in its later half.
A rule asks each fact to be true, false or ignores it. python3 luck.py
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "precursors"))
import precursors as P

W = (5, 15, 30, 60)
SLOT = 49  # 07:00 to 19:00, whole hours only

def facts(m, t):
    c = np.rint(m[4] * 1e5); at = np.searchsorted(m[0], t - 2)
    r = np.diff(c[at[:, None] + np.arange(-60, 1)], axis=1); out = []
    for w in W:
        x = r[:, -w:]; closes = np.cumsum(x, 1)
        out += [closes[:, -1] - closes.mean(1), x.sum(1), np.abs(x[:, w - w // 2:]).sum(1) - np.abs(x[:, : w // 2]).sum(1)]
    return np.array(out).T

def fold(a):
    a = a.reshape((2,) * 12)
    for k in range(12):
        a = np.concatenate([a, a.sum(k, keepdims=True)], k)
    return a.ravel()

size = sum(np.arange(3**12) // 3**k % 3 < 2 for k in range(12))
rows = []
for seed in range(4):
    whole = P.invented(100 + seed); cut = whole[0] < int(pd.Timestamp("2020-01-01").timestamp() // 60)
    m = tuple([whole[0][cut]] + [np.round(x[cut], 5) for x in whole[1:]])
    t, end, _, _ = P.starts("2012-01-02", "2019-12-31")
    price = m[1:]
    up, down = [P.outcomes(m[0], price[0], price, t, end, s)[1] == P.WIN for s in (1, -1)]
    full = np.tile(np.arange(52) < SLOT, len(t) // 52)
    f = facts(m, t); tie = (f == 0)
    code = (f > 0) @ (1 << np.arange(12))
    ok = full
    if seed == 0:
        print("starts", ok.sum(), "with a move", (up | down)[ok].mean().round(3), "both", (up & down).sum(), "flat facts", tie[ok].mean(0).round(3))
        print("average and RSI facts agree", np.array([((f[ok, 3 * k] > 0) == (f[ok, 3 * k + 1] > 0)).mean() for k in range(4)]).round(3))
        n = fold(np.bincount(code[ok], minlength=4096).astype(float)); e = fold(np.bincount(code[ok], (up | down)[ok], 4096))
        print("rules with at least 50/100/200/400/800/1600 moves", [int((e >= k).sum()) for k in (50, 100, 200, 400, 800, 1600)], "of which 1-3 facts", [int(((e >= k) & (size <= 3)).sum()) for k in (50, 100, 200, 400, 800, 1600)])
    side = np.where(ok, up.astype(float) - down, 0); move = np.where(ok, up.astype(float) + down, 0)
    pad = lambda x: np.r_[x, np.zeros(-len(x) % 260)]
    s, v = pad(side), pad(move)
    for k in range(8, 411):
        q = np.roll(s, k * 260)[: len(t)][ok]; w = np.roll(v, k * 260)[: len(t)][ok]
        d, e = fold(np.bincount(code[ok], q, 4096)), fold(np.bincount(code[ok], w, 4096))
        z = np.abs(d) / np.sqrt(np.maximum(e, 1)); share = .5 + np.abs(d) / np.maximum(e, 1) / 2
        rows.append([z[(e >= g) & lim].max() for lim in (size > 0, (size > 0) & (size <= 3)) for g in (50, 100, 200, 400, 800, 1600)]
                    + [share[(e >= g) & lim].max() for lim in (size > 0, (size > 0) & (size <= 3)) for g in (50, 100, 200, 400, 800, 1600)])
rows = np.array(rows); q = np.quantile(rows, .95, axis=0)
for i, name in enumerate(("all rules, z", "1-3 facts, z", "all rules, share", "1-3 facts, share")):
    print(f"{name:18s} 95% of the best by luck, at least 50/100/200/400/800/1600 moves:", q[6 * i : 6 * i + 6].round(3))
