"""Independent synthetic timing control for PR #62, protocol 6fd60534.

Pure synthetic daily shadow scores, no files, prices, broker or external IO.
Two recurring long rules. One signal every other 15-minute interval, four
or six signals on an opportunity day. A is available for 120 days, then B
for 120 days, repeat. Both ALWAYS earn the same gross per completed trade.
No variation in trade quality to predict. Does timing predict availability?

Start from the text, then use library.py's firing-only denominator, variance
floor, seeded lags and roll-before-slice. Compare with strictly trailing
lags over identical scored dates using extra warmup. Rolling only scored
rows is a retrospective placebo. Here it matches the past-only control
because the test covers 15 whole cycles. Each day alternates
+2 and -2 pips, so the 4 and 16 bar holds have zero gross and never qualify.
Facts never coincide. Shorts lose. Only 1-bar longs can qualify. This lets
us reduce the example to two masks. One pip per round trip. No market data.
"""
import numpy as np

SINCE = 520
DAYS = 3600
BURN = 1680
COST = 1.


def awake(net, count, window):
    """Output at d excludes d. Prefix sums keep inactive histories alive."""
    def trailing(a):
        s = np.vstack((np.zeros((1, a.shape[1])), np.cumsum(a, axis=0)))
        return s[window:-1] - s[:-window-1]

    s = trailing(net)
    ss = trailing(net**2)
    variance = np.maximum(ss/window - (s/window)**2, 1e-9)
    t = (s/window) / np.sqrt(variance / (window - 1))
    out = np.zeros_like(net, dtype=bool)
    out[window:] = (trailing(count) >= 20) & (t > 2)
    return out


def ledger(votes, moves, mask):
    """votes[day, interval, rule] already reflects fills, not decisions."""
    active = np.einsum("dtr,dr->dt", np.abs(votes), mask)
    pos = np.einsum("dtr,dr->dt", votes, mask) / np.maximum(active, 1)
    delta = np.diff(pos, axis=1, prepend=0., append=0.)
    turns = np.abs(delta).sum(1) / 2
    gross = (pos * moves).sum(1)
    return gross - COST*turns, turns, np.count_nonzero(delta, axis=1)


def nw4(x):
    z = x - x.mean()
    q = z @ z + 2*sum((1-k/5)*(z[k:] @ z[:-k]) for k in range(1, 5))
    return x.sum()/np.sqrt(q) if q > 0 else np.nan


def fixture():
    day = np.arange(BURN + DAYS)
    votes = np.zeros((len(day), 52, 2))
    for j in range(6):
        rows = day[j < 4 + 2*(day % 2)]
        votes[rows, 2*j, (rows//120) % 2] = 1
    moves = np.tile([2., -2.], (len(day), 26))
    for hold in (1, 4, 16):
        for slot in range(0, 12, 2):
            assert moves[0, slot:slot+hold].sum() == (2 if hold == 1 else 0)
    assert not np.any(votes.prod(2))
    count = votes.sum(axis=1)
    return votes, moves, count


def check():
    # 19 / 20 entries, strict t>2 and an exact equality case.
    count = np.full((11, 3), 2)
    count[0, 0] = 1
    net = np.ones((11, 3))
    net[0, :2] = 2
    net[:, 2] = 0
    assert awake(net, count, 10)[10].tolist() == [False, True, False]
    # Nine threes, one -7: mean 2, sample variance 10, SE 1.
    net[:10, 2] = 3
    net[0, 2] = -7
    assert not awake(net, count, 10)[10, 2]
    # Same counts and gross opportunities, opposite votes cancel.
    votes = np.array([[[1., -1.], [0., 0.]]])
    assert ledger(votes, np.ones((1, 2)), np.ones((1, 2), bool))[1][0] == 0
    # A circular lag can read changed future eligibility at the start.
    a = np.zeros((DAYS, 1), bool)
    b = a.copy()
    b[-200] = True
    assert np.roll(a, 200, axis=0)[0] != np.roll(b, 200, axis=0)[0]


def run():
    check()
    v, moves, count = fixture()
    net = count * (2 - COST)
    span = slice(BURN, None)
    rng = np.random.default_rng(1)
    for w in (10, 40, 160):
        mask = awake(net, count, w)
        cut = BURN + 100
        altered = net.copy()
        altered[cut:] *= -1
        np.testing.assert_array_equal(mask[:cut+1], awake(altered, count, w)[:cut+1])
        for i in range(BURN, BURN+240):
            x = net[i-w:i]
            sd = x.std(axis=0, ddof=1)
            want = ((x.mean(0) * np.sqrt(w) > 2*sd) & (sd > 0)
                    & (count[i-w:i].sum(0) >= 20))
            np.testing.assert_array_equal(want, mask[i])
        # Frozen control rolls the entire history, then drops the first 520.
        lags = rng.integers(200, min(1500, (SINCE + DAYS)//2), 40)
        raw = awake(net[BURN-SINCE:], count[BURN-SINCE:], w)
        np.testing.assert_array_equal(raw[SINCE:], mask[span])
        print("W", w, "lags wrapping into scored rows", (lags > SINCE).sum())
        for control in ("frozen", "slice_first", "past"):
            rows = []
            for lag in [0, *lags]:
                if control == 'frozen':
                    m = np.roll(raw, lag, axis=0)[SINCE:]
                elif control == 'slice_first':
                    m = np.roll(raw[SINCE:], lag, axis=0)
                    np.testing.assert_array_equal(m.sum(0), mask[span].sum(0))
                    np.testing.assert_array_equal(m, mask[BURN-lag:BURN+DAYS-lag])
                else:
                    m = mask[BURN-lag:BURN+DAYS-lag]
                    np.testing.assert_array_equal(m.sum(0), mask[span].sum(0))
                    np.testing.assert_array_equal(np.bincount(m.sum(1)),
                                                  np.bincount(mask[span].sum(1)))
                x, rt, orders = ledger(v[span], moves[span], m)
                # Independent event count, valid for disjoint one-slot longs.
                np.testing.assert_array_equal(rt, (m * count[span]).sum(1))
                np.testing.assert_array_equal(x, rt)
                rows.append([x.sum(), nw4(x), rt.sum(), orders.sum(),
                             x[:DAYS//2].sum(), x[DAYS//2:].sum(), m.sum()])
            r = np.array(rows)
            print(control, "net NW4 RT orders H1 H2 awake")
            print("unshifted", r[0])
            print("median lag", np.median(r[1:], axis=0))
            print("lag range RT", r[1:, 2].min(), r[1:, 2].max())
            print("lags beaten on net", (r[0, 0] > r[1:, 0]).sum())
            assert np.all(r[:, 0] == r[:, 2]) and np.all(r[:, 3] == 2*r[:, 2])
            wins = (r[0, 0] > r[1:, 0]).sum()
            expected = {10: (39, 37), 40: (39, 36), 160: (37, 0)}
            assert wins == expected[w][int(control != "frozen")]
            if control != "frozen":
                if w == 160:
                    assert mask[span].all() and np.ptp(r[:, 2]) == 0
                else:
                    assert np.ptp(r[:, 2]) > 0
            else:
                assert np.ptp(r[:, -1]) > 0
        # Fit the static reference on days 0..518, as in 6fd60534.
        fixed = awake(net[BURN-SINCE:BURN], count[BURN-SINCE:BURN], SINCE-1)[-1]
        assert fixed.all()
        x, rt, _ = ledger(v[span], moves[span], np.broadcast_to(fixed, mask[span].shape))
        print("static net, RT", x.sum(), rt.sum())
        assert x.sum() == rt.sum() == 18000


if __name__ == "__main__":
    run()
