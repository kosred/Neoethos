"""Would our own trade counting notice a good signal? python3 control.py <year>

A made-up signal looks at the future and names the right side in p% of the full hours of one year, the wrong side in the rest. It goes
through the same fills at real bid and ask, the same one position at a time and the same costs as every test here. If the code
played heads or tails, all rows would look alike. It says nothing about the market."""
import sys

import numpy as np
import pandas as pd

from labels import days
from latency import entries, weekend
from replay import DECIDES, follow, one_at_a_time, quotes

RULES = ((10.0, 10.0), (10.0, 20.0))


def main(year):
    rows = []
    for month in pd.period_range(f"{year}-01", f"{year}-12", freq="M"):
        us, bid, ask = quotes(month)
        for hours, _ in days():
            for t in hours:
                stamp = pd.Timestamp(t, unit="ms")
                if stamp.to_period("M") != month:
                    continue
                i, end = entries(us, t * 1000)[1], weekend(stamp)
                if i >= 0 and us[i] < end:
                    rows.append([t] + [x for stop, goal in RULES for side in (1, -1) for x in (lambda r: (r[0], r[2]))(follow(us, bid, ask, i, end, side, stop, goal))])
    table = np.array(rows, float)
    table = table[np.isfinite(table).all(1)]
    rng = np.random.default_rng(0)
    print(f"{year}: {len(table):,} full hours, EURUSD, real quotes, commission {DECIDES}")
    for r, (stop, goal) in enumerate(RULES):
        up, up_end, down, down_end = table[:, 1 + 4 * r : 5 + 4 * r].T
        for p in (0.50, 0.55, 0.60, 0.65, 0.70):
            out = []
            for _ in range(20):
                long = np.where(rng.random(len(table)) < p, up > down, up <= down)
                pips, end = np.where(long, up, down), np.where(long, up_end, down_end)
                q = one_at_a_time(table[:, 0] * 1000, end)
                net = pips[q] - DECIDES
                month = pd.PeriodIndex(pd.to_datetime(table[q, 0], unit="ms"), freq="M")
                growth = (1 + pd.Series(0.01 * net / (stop + DECIDES), index=month)).groupby(level=0).prod() - 1
                out.append((q.sum(), (net > 0).mean(), net.mean(), growth.mean(), (growth > 0).mean()))
            n, won, net, growth, good = np.mean(out, 0)
            print(f"   {stop:.0f}/{goal:.0f}, right side {p:.0%} of the time: {n:,.0f} trades, won {won:.1%}, {net:+.2f} pips after all costs, months up {good:.0%}, at 1% risk {growth:+.1%} a month")


if __name__ == "__main__":
    main(sys.argv[1])
