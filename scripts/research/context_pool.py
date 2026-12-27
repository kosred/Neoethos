"""Synthetic tests of a context-indexed intraday strategy pool for #62.

Run with Python 3 and NumPy. No external files or market data. The context
key must be observable BEFORE entry. The unit test uses the current signal
identity. The stress test uses a simulated pre-entry volatility bin.
Decisions see only completed earlier sessions. Update all rules at close,
including dormant rules. Revisit all currently firing rules at every slot.
A score is a screening heuristic, not evidence of statistical significance.
"""
from collections import deque
from time import perf_counter_ns

import numpy as np


class Pool:
    """Cache per-rule net scores for the last W completed days per key."""

    def __init__(self, size, w=10):
        self.size = size
        self.w = w
        self.history = {}
        self.scores = {}
        self.empty = np.zeros(size)
        self.last = {}

    def close(self, day, key, net, count):
        # One daily row per context. Every shadow fill has settled by close.
        if (day <= self.last.get(key, -1) or net.shape != (self.size,)
                or count.shape != net.shape):
            raise ValueError("expect one chronological session of settled results")
        if not np.isfinite(net).all() or not np.isfinite(count).all() or (count < 0).any():
            raise ValueError("invalid shadow ledger")
        self.last[key] = day
        rows = self.history.setdefault(key, deque(maxlen=self.w))
        rows.append((net.copy(), count.copy()))
        if len(rows) == self.w:
            x, n = map(np.stack, zip(*rows))
            se = np.sqrt(np.maximum(x.var(0), 1e-9) / (self.w - 1))
            t = x.mean(0) / se
            self.scores[key] = np.where((n.sum(0) >= 20) & (t > 2), t, 0.)

    def select(self, key, signals):
        # One vector of signed current signals. Abstain on no support.
        if (signals.shape != (self.size,) or not np.isfinite(signals).all()
                or np.abs(signals).max() > 1):
            raise ValueError("expect a finite signed vote per rule in [-1, 1]")
        score = self.scores.get(key, self.empty)
        ids = np.flatnonzero((score > 0) & (signals != 0))
        if not len(ids):
            return 0., ids
        # Order for inspection only. No permanent elite or capacity boost.
        ranked = ids[np.argsort(-score[ids], kind="stable")]
        return float(signals[ranked].mean()), ranked


def run(signals, moves, keys, start, cost=1.):
    """Fixed 1-slot trades with flat gaps. Cost per full round trip."""
    days, slots, size = signals.shape
    assert (days, slots) == moves.shape and days == len(keys)
    if keys.ndim == 1:
        keys = np.broadcast_to(keys[:, None], moves.shape)
    assert keys.shape == moves.shape
    pool = Pool(size)
    positions = np.zeros((days, slots))
    for day, (s, r, k) in enumerate(zip(signals, moves, keys)):
        if day >= start:
            for j in range(slots):
                positions[day, j] = pool.select(k[j], s[j])[0]
        shadow = s * r[:, None] - np.abs(s) * cost
        for context in np.unique(k):
            ix = k == context
            pool.close(day, context, shadow[ix].sum(0), np.abs(s[ix]).sum(0))
    rt = np.abs(positions)
    pnl = positions * moves - cost * rt
    assert rt.max() <= 1
    return positions, pnl.sum(), rt.sum()


def recurring():
    # Identical opportunities and payoff to shifted_control.py at 336548c0.
    # Slots represent disjoint round trips. Neither period nor day number
    # goes into select(). The first observed signal identifies the key.
    start = 1680
    day = np.arange(start + 3600)
    s = np.zeros((len(day), 6, 2))
    for j in range(6):
        i = day[j < 4 + 2*(day % 2)]
        s[i, j, (i // 120) % 2] = 1
    key = s[:, 0].argmax(1)
    r = np.full(s.shape[:2], 2.)
    recent, a, ra = run(s, r, np.zeros(len(day), int), start)
    match, b, rb = run(s, r, key, start)
    static = s[start:].sum(2)
    np.testing.assert_array_equal(match[start:], static)
    missed = (static - recent[start:]).reshape(30, 120, 6).sum(2)
    np.testing.assert_array_equal(missed[:, :4], np.tile([4, 6, 4, 6], (30, 1)))
    assert not missed[:, 4:].any()
    assert a == ra == 17400 and b == rb == static.sum() == 18000
    print("recurring net pips recent, context, static", a, b, static.sum())


def panel(seed):
    # 256 distinct parity functions of nine pre-entry binary features,
    # each paired with its inverse. Each round trip uses the same market move.
    rng = np.random.default_rng(seed)
    days, slots = 360, 8
    features = rng.integers(0, 512, (days, slots))
    parity = np.array([1 - 2 * (i.bit_count() % 2) for i in range(512)])
    base = parity[features[:, :, None] & np.arange(1, 257)]
    s = np.concatenate((base, -base), axis=2).astype(np.int8)
    assert np.unique(s.reshape(-1, 512), axis=1).shape[1] == 512
    vol = rng.choice([1., 3.], (days, slots))
    key = (vol > 2).astype(int)
    fake = rng.integers(0, 2, (days, slots))
    # Construct an intentionally strong context effect and a no-signal twin.
    noise = rng.choice([-3., 3.], (days, slots))
    edge = 2. * s[:, :, 0] * (1 - 2*key)
    return s, key, fake, noise, edge


def stress():
    results = []
    for seed in range(62, 74):
        s, key, fake, noise, edge = panel(seed)
        start = 120
        regimes = (np.zeros(len(s), int), key, fake)
        row = []
        # Repeated ten-session reversals break the assumed mapping.
        flip = (1 - 2*((np.arange(len(s)) // 10) % 2))[:, None]
        for r in (noise + edge, noise, noise + edge * flip):
            for k in regimes:
                p, net, rt = run(s, r, k, start)
                row.append((net, rt))
                if seed == 62:
                    altered = r.copy()
                    altered[200:] *= -1
                    alt = run(s, altered, k, start)[0]
                    np.testing.assert_array_equal(p[:201], alt[:201])
        results.append(row)
    for name, result in zip(("planted recent", "planted match", "planted fake",
                             "null recent", "null match", "null fake",
                             "flip recent", "flip match", "flip fake"),
                            np.array(results).transpose(1, 0, 2)):
        print(name, "median net and RT", np.median(result, axis=0).round(2),
              "positive runs", (result[:, 0] > 0).sum(), "/12")


def cross_check():
    """Compare cached decisions to recomputing the last ten matching days."""
    s, k, _, noise, edge = panel(62)
    r = noise + edge
    p, _, _ = run(s, r, k, 120)
    for d in (120, 171, 230, 359):
        for j, context in enumerate(k[d]):
            days = [t for t in range(d) if context in k[t]][-10:]
            net, count = [], 0
            for t in days:
                ix = k[t] == context
                count += ix.sum()
                net.append((s[t, ix] * r[t, ix, None] - 1).sum(0))
            se = np.maximum(np.std(net, axis=0, ddof=1) / np.sqrt(10),
                            np.sqrt(1e-9 / 9))
            ok = (count >= 20) & (np.mean(net, axis=0) > 2 * se)
            want = s[d, j, ok].mean() if ok.any() else 0
            np.testing.assert_allclose(p[d, j], want)


def checks_and_speed():
    pool = Pool(512)
    signals = np.where(np.arange(512) % 3, 1, -1)
    gain = np.arange(512, dtype=float) / 512 + 1
    for d in range(10):
        assert not len(pool.select(0, signals)[1])
        pool.close(d, 0, gain + d % 2, np.full(512, 2))
    assert pool.select(0, signals)[1].tolist() == list(range(511, -1, -1))
    assert pool.select(1, signals)[0] == 0
    assert pool.select(0, -signals)[0] == -pool.select(0, signals)[0]
    assert not len(pool.select(0, np.zeros(512))[1])
    for d in range(10, 20):
        pool.close(d, 0, -gain, np.full(512, 2))
    assert not len(pool.select(0, signals)[1])
    for d in range(20, 30):
        pool.close(d, 0, gain + d % 2, np.full(512, 2))
    assert len(pool.select(0, signals)[1]) == 512
    # All pass, varied score order. In-memory lookup, filter, rank and vote.
    rng = np.random.default_rng(62)
    pool.scores[0] = rng.permutation(pool.scores[0])
    timing = []
    for _ in range(10100):
        begin = perf_counter_ns()
        pool.select(0, signals)
        timing.append(perf_counter_ns() - begin)
    print("512 rules, 10k calls, median/p95 microseconds",
          np.percentile(timing[100:], [50, 95]) / 1000)


if __name__ == "__main__":
    recurring()
    cross_check()
    stress()
    checks_and_speed()
