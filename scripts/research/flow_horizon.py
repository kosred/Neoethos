"""Cost screen for using a CME signal to trade EURUSD spot. No downloads.

Run on synthetic paths only. No CME observations or measured latency.
The rounded 2019-24 cost/move ratios come from research/2026-12/README.md
at a0bb53bc. They proxy an unconditional absolute move. Replace with the
actual post-latency, selected-sample moves and matched bid/ask before use.
The calculations assume an isolated flat-to-flat trade. No overlapping
positions, financing, queue, depth, minimum fee or margin model here.
"""
from math import isclose, isfinite

RATIOS = {15: .23, 60: .11, 240: .05}


def hurdle(mean_abs_pips, cost_pips):
    # Fraction of total absolute movement correctly signed, not hit rate.
    if not (mean_abs_pips > 0 and cost_pips >= 0):
        raise ValueError("invalid cost or move")
    return .5 + cost_pips / (2 * mean_abs_pips)


def overhead(euros, trades, units=1000, eurusd=1.10):
    """Fixed monthly expense in pips per completed trade at fixed size and FX."""
    if min(trades, units, eurusd) <= 0 or euros < 0:
        raise ValueError("no finite per-trade allocation")
    return euros * eurusd / (trades * units * .0001)


def required_drift(cost, hold, latency, half_life):
    """Total gross signed pips needed at signal time under exponential drift decay."""
    if min(hold, half_life) <= 0 or min(latency, cost) < 0:
        raise ValueError("invalid timing or cost")
    return cost / (2 ** (-latency / half_life) * (1 - 2 ** (-hold / half_life)))


def paired(rows, fee=.65, slip=0.):
    """Same quote times for flow and control. Both must trade one unit.

    Each row contains the latest information time, decision, entry and exit
    times (integer UTC microseconds), spot bid and ask at entry and exit,
    and two signs in EUR orientation. Feed receipt is part of information
    time. Prevalidate contract rolls, clock alignment and pre-2025 coverage.
    The supplied fills must be the first available after the assumed delay.
    Fee and additional slippage are in pips per round trip.
    """
    if not all(isfinite(x) and x >= 0 for x in (fee, slip)):
        raise ValueError("invalid costs")
    totals = [0., 0.]
    right = [0., 0.]
    absolute = costs = 0.
    previous = -1
    n = 0
    for info, decision, entry, exit_, b0, a0, b1, a1, flow, control in rows:
        if not (0 <= info <= decision < entry < exit_ < 1735689600000000
                and previous <= entry and 0 < b0 <= a0 and 0 < b1 <= a1
                and isfinite(a0) and isfinite(a1)):
            raise ValueError("invalid timing, overlap or quote")
        previous = exit_
        move = ((b1 + a1) - (b0 + a0)) * 5000
        cost = ((a0 - b0) + (a1 - b1)) * 5000 + fee + slip
        absolute += abs(move)
        costs += cost
        for j, sign in enumerate((flow, control)):
            if sign not in (-1, 1):
                raise ValueError("need a signed trade in each arm")
            right[j] += max(sign * move, 0)
            totals[j] += sign * move - cost
        n += 1
    if not n:
        raise ValueError("empty sample")
    return dict(n=n, net_pips=totals, paired_pips=totals[0]-totals[1],
                weighted=[r / absolute for r in right] if absolute else None,
                break_even=hurdle(absolute/n, costs/n) if absolute else None)


def check():
    rows = [(0, 1, 2, 3, 1., 1.00004, 1.0002, 1.00026, 1, -1),
            (3, 4, 5, 6, 1., 1.00004, .99990, .99994, 1, -1)]
    a = paired(rows)
    assert a["weighted"][0] > .5 and a["net_pips"][0] < 0
    assert a["weighted"][0] < a["break_even"]
    for i, side in enumerate((1, -1)):
        direct = sum(1e4 * ((b1-a0) if side > 0 else (b0-a1)) - .65
                     for _, _, _, _, b0, a0, b1, a1, *_ in rows)
        assert isclose(a["net_pips"][i], direct, abs_tol=1e-8)
    for invalid in (rows[::-1], [(2, 1, *rows[0][2:])], [(0, 1, 2, 3, 1., .99, *rows[0][6:])]):
        try:
            paired(invalid)
        except ValueError:
            continue
        raise AssertionError("invalid data admitted")
    assert isclose(required_drift(1, 15, 0, 15), 2)
    assert isclose(overhead(5, 21), 55/21)
    print("Synthetic paired execution checks passed")
    print("minutes | weighted break-even at 1 pip, 1.3 pips, 1 pip plus EUR 5/month")
    for h, ratio in RATIOS.items():
        print(h, *(f"{hurdle(1/ratio, c):.2%}" for c in (1, 1.3, 1+overhead(5, 21))))
    for life in (1, 5, 15, 60):
        print("half-life min", life, "total pips needed at 1 min delay, 1 pip cost",
              [round(required_drift(1, h, 1, life), 3) for h in RATIOS])


if __name__ == "__main__":
    check()
