"""PR 62 independent synthetic audit of 4852236a prop_challenge.py.

No prices or firm terms. One fixed 1% risk trade per trading day. Same units
for fee and notional. Upper barrier pays full overshoot, lower kills, reset
to zero after each approved reward. No discounting, tax, waiting or gaps.
Integer balance lattice, double precision probability mass. Requires NumPy.
"""
from collections import defaultdict
from itertools import product
from math import isclose

import numpy as np

R = 400  # ticks per percentage point of initial balance
FLOOR = -10 * R
FEE = 89
RATE = 0.8 * 10_000 / (100 * R)  # reward per tick


def passage(stop, goal, days, floating=False):
    """First upper-hit mass and probability-weighted reward by trading day."""
    cost = {20: 33, 60: 11}[stop]  # 1.65 pips / stop * R
    hits = np.zeros(days + 1)
    cash = np.zeros(days + 1)
    live = {0: 1.0}
    lost = 0.0
    for day in range(1, days + 1):
        nxt = defaultdict(float)
        for bal, mass in live.items():
            # Optional friction paid at entry and a continuous driftless price.
            # Hit +2R before -room with probability room/(room+2R).
            room = min(R, bal - cost - FLOOR) if floating else R
            if room <= 0:
                lost += mass
                continue
            win = room / (room + 2 * R)
            for delta, prob in ((2 * R, win), (-room, 1 - win)):
                b = bal - cost + delta
                p = mass * prob
                if b <= FLOOR:
                    lost += p
                elif b >= goal * R:
                    hits[day] += p
                    cash[day] += p * b * RATE
                else:
                    nxt[b] += p
        live = nxt
    assert abs(sum(live.values()) + lost + hits.sum() - 1) < 1e-11
    return hits, cash


def audit(stop, floating=False, total_days=None):
    """Columns are P(reach kth payout) and incremental receipts per entry.

    Optional total_days caps the whole attempt, retaining all phase caps.
    """
    first, _ = passage(stop, 10, 1000, floating)
    second, _ = passage(stop, 5, 1000, floating)
    funded = first.sum() * second.sum()
    h, v = passage(stop, 4, 500, floating)
    deadline = np.full(501, funded)
    if total_days is not None:
        cdf = np.convolve(first, second).cumsum()
        deadline = np.interp(total_days - np.arange(501),
                             np.arange(len(cdf)), cdf, left=0)
    prior = np.array([1.0])
    rows = []
    for k in range(1, 500 // int(np.flatnonzero(h)[0]) + 1):
        cash = np.convolve(prior, v)[:501] @ deadline
        prior = np.convolve(prior, h)[:501]
        prob = prior @ deadline
        rows.append((prob, cash + (FEE * prob if k == 1 else 0)))
    return funded, np.array(rows)


def value(rows, approval=1.0):
    # Independent constant approval per claim, denial ends the attempt.
    return rows[:, 1] @ (approval ** np.arange(1, len(rows) + 1)) - FEE


def monthly(stop):
    """Independent forward ledger. 12 synthetic 21-trade-day months.

    One attempt, fee on day one, no retries. Track probability of at least
    one payout in each month, including on already refunded accounts.
    Inactive means no trade for the entire month. No external withdrawals.
    The 252-day cutoff precedes all phase and funded timeouts.
    """
    cost = {20: 33, 60: 11}[stop]
    # stage, ticks, previously refunded, paid this month
    live = {(0, 0, False, False): 1.}
    dead = 0.
    months = []
    for month in range(12):
        inactive = dead
        received = 0.
        paid_then_lost = 0.
        for _ in range(21):
            nxt = defaultdict(float)
            for (stage, b, refunded, paid), mass in live.items():
                for move, p in ((800, mass/3), (-400, 2*mass/3)):
                    end = b + move - cost
                    if end <= -4000:
                        dead += p
                        if paid:
                            paid_then_lost += p
                    elif end < (4000, 2000, 1600)[stage]:
                        nxt[stage, end, refunded, paid] += p
                    elif stage < 2:
                        nxt[stage+1, 0, False, False] += p
                    else:
                        received += p * (end/5 + (0 if refunded else FEE))
                        nxt[2, 0, True, True] += p
            live = nxt
        assert abs(sum(live.values()) + dead - 1) < 1e-11
        paid_prob = paid_then_lost
        reset = defaultdict(float)
        for (stage, b, refunded, paid), mass in live.items():
            reset[stage, b, refunded, False] += mass
            if paid:
                paid_prob += mass
        live = reset
        months.append((received - (0 if month else FEE), paid_prob, inactive))
    net, positive, idle = np.array(months).T
    # Positive receipts always cover the first month's fee.
    negative = 1 - positive[0]
    zero = 12 - positive.sum() - negative
    assert zero > 6  # median across uniformly sampled attempt-months
    assert isclose(net.sum(), value(audit(stop, total_days=252)[1]))
    print(f"252d EV {net.sum():+.4f}, pooled median 0, worst -{FEE}, "
          f"expected months negative {negative:.5f}, positive {positive.sum():.5f}, "
          f"zero cash {zero:.5f}, no trades {idle.sum():.5f}")


def check():
    # Exhaustive short paths, including failure and unresolved paths.
    for stop in (20, 60):
        h, v = passage(stop, 4, 12)
        expected = np.zeros((2, 13))
        for path in product((-1, 2), repeat=12):
            p = (1/3)**path.count(2) * (2/3)**path.count(-1)
            for t in range(1, 13):
                b = sum(path[:t]) - t * 1.65 / stop
                if b <= -10:
                    break
                if b >= 4:
                    expected[0, t] += p
                    expected[1, t] += 80 * b * p
                    break
        np.testing.assert_allclose([h, v], expected, rtol=1e-11)
        # Direct renewal by day with a single fee refund.
        h, v = passage(stop, 4, 500)
        reward = np.zeros(501)
        for t in range(1, 501):
            reward[t] = v[:t+1].sum() + h[1:t+1] @ reward[t-1::-1]
        funded, rows = audit(stop)
        assert isclose(value(rows), funded * (reward[500] + FEE*h.sum()) - FEE)
        assert isclose(rows[0, 0], funded * h.sum())
        assert np.all(np.diff(rows[:, 0]) <= 1e-14)
        assert value(rows, 0.) == -FEE
        assert value(audit(stop, total_days=11)[1]) == -FEE
        assert isclose(audit(stop, total_days=12)[1][0, 0], (1/3)**12)
        assert isclose(value(audit(stop, total_days=2500)[1]), value(rows))
        assert value(audit(stop, floating=True)[1]) < value(rows)
        if stop == 60:
            assert value(rows[:1]) < 0 < value(rows)
        else:
            assert value(rows) < 0


if __name__ == "__main__":
    check()
    for stop in (20, 60):
        p, rows = audit(stop)
        monthly(stop)
        print(f"{stop} pips, funded {p:.6%}, fee lost {1-rows[0,0]:.6%}")
        for k in (1, 2, 3, 5, 10, len(rows)):
            print(f"cap {k}, reach {rows[k-1,0]:.6%}, EV {value(rows[:k]):+.4f}")
        print("expected payouts", rows[:, 0].sum(),
              "later receipts", rows[1:, 1].sum())
        if value(rows) > 0:
            lo, hi = 0., 1.
            for _ in range(50):
                mid = (lo + hi) / 2
                if value(rows, mid) > 0:
                    hi = mid
                else:
                    lo = mid
            print("break-even conditional approval", hi)
        print("floating-floor EV", value(audit(stop, floating=True)[1]))
        for days in (63, 126, 252, 504):
            limited = audit(stop, total_days=days)[1]
            print(days, "total trading days, first payout probability",
                  limited[0, 0], "EV", value(limited))
