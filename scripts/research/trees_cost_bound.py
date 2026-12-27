"""Bound the frozen 60m TREES t statistic using only published rounded rows.

Source 15f5d747, research/2026-12/library/results_context.txt, real block.
Paired (pips/day, NW4 t) at free, 60% cost, full cost. Assumes fixed
positions including the original entry filter, and constant cost per turn.
Neither a re-fit nor a claim about executable fees. No half checks here.
"""
# At zero cost the reported t exceeds 3.1. The NW4 SE is a seminorm
# (Bartlett weights), so mean - 3.1 * SE is concave in cost. Its passing
# set is an interval. A certified failure above zero excludes higher costs.
from fractions import Fraction as F

ROWS = {
    "EURUSD": (100, [(272, 387), (47, 67), (-104, -149)]),
    "GBPUSD": (140, [(355, 445), (104, 131), (-63, -80)]),
}
X = (F(0), F(3, 5), F(1))


def band(pair, cost):
    full, rows = ROWS[pair]
    x = F(cost) * 100 / full
    assert 0 <= x <= 1
    # Mean is linear. The squared NW4 SE is quadratic, since centering
    # and lagged products are applied to gross - cost * turnover.
    mean = ((1 - x) * rows[0][0] + x * rows[-1][0]) / 100
    lo = hi = F(0)
    for a, (m, t) in zip(X, rows):
        weight = F(1)
        for b in X:
            if a != b:
                weight *= (x - b) / (a - b)
        m, t = abs(m), abs(t)
        lower = F(2*m - 1, 2*t + 1)**2
        upper = F(2*m + 1, 2*t - 1)**2
        lo += min(weight * lower, weight * upper)
        hi += max(weight * lower, weight * upper)
    assert 0 < lo <= hi and mean > F(1, 200)
    return (mean-F(1, 200))**2/hi, (mean+F(1, 200))**2/lo


if __name__ == "__main__":
    for pair in ROWS:
        target = F(31, 10)**2
        yes = max(i for i in range(501) if band(pair, F(i, 1000))[0] >= target)
        no = min(i for i in range(501) if band(pair, F(i, 1000))[1] < target)
        low, high = band(pair, F(1, 2))
        assert yes < no and high < target
        print(pair, "at 0.50 pip, t in", float(low)**.5, float(high)**.5,
              "threshold bracket in pips", yes/1000, no/1000)
