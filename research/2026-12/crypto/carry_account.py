"""Replay of C1 (PREREG_crypto.md) as a small account with margin.

python3 carry_account.py <cache-dir> <ecb-usd-per-eur.csv>

Written after C1 passed. Nothing is chosen from its result: the EU retail rules
fix the margin (50% to open, close-out at half of that), and 40% as the point to
rebalance was set before the first run. Prices, funding and dates are those of
crypto.py. Not modelled: exchange failure, tax, withdrawal fees, a different
funding rate on another exchange.
"""
import csv, json, sys
from pathlib import Path
import numpy as np
from crypto import DAY, DAYS, END, FIRST, START

COINS = {"BTCUSDT": 0.0001, "ETHUSDT": 0.001}  # smallest order step
SPOT, PERP = 0.0065, 0.0010
OPEN_MARGIN, CLOSE_OUT, TOP_UP, FORCED = 0.50, 0.25, 0.40, 0.01


def bars(cache, kind, name):
    first = int(FIRST.astype("datetime64[ms]").astype(np.int64))
    out = np.full((len(DAYS), 3), np.nan)  # open, high, close
    for row in json.loads((cache / kind / f"{name}.json").read_text()):
        d = (row[0] - first) // DAY
        if 0 <= d < len(DAYS):
            out[d] = row[1], row[2], row[4]
    return out


def payments(cache, name):
    first = int(FIRST.astype("datetime64[ms]").astype(np.int64))
    out = np.zeros(len(DAYS))
    for time, rate in json.loads((cache / "funding" / f"{name}.json").read_text()):
        d = (round(time / 60_000) * 60_000 - first - 1) // DAY
        if 0 <= d < len(DAYS):
            out[d] += rate
    return out


def replay(start, spot, perp, mark, funding, fx, watched):
    """`start` in euros, held in dollars. After a forced close the coins are sold at
    once when `watched`, else at the end of the day."""
    steps = np.array(list(COINS.values()))
    a, b = int((START - FIRST).astype(int)), int((END - FIRST).astype(int))
    cash = start * fx[a]  # at the futures venue
    units = np.zeros(2)  # bought spot, sold perpetual
    log = {"fees": 0.0, "funding": 0.0, "rebalances": 0, "closeouts": 0, "lowest margin": 9.0}
    equity = []
    month = None
    for d in range(a, b):
        s, p = spot[:, d], perp[:, d]
        total = cash + units @ s[:, 0]
        notional = units @ p[:, 0]
        first_monday = (DAYS[d].astype(int) + 3) % 7 == 0 and DAYS[d].astype("datetime64[M]") != month
        if first_monday or not units.any() or cash < TOP_UP * notional:
            if first_monday:
                month = DAYS[d].astype("datetime64[M]")
            goal = np.floor(total / 3 / s[:, 0] / steps) * steps
            traded = np.abs(goal - units)
            fee = traded @ (SPOT * s[:, 0] + PERP * p[:, 0])
            cash += (units - goal) @ s[:, 0] - fee
            log["fees"] += fee
            log["rebalances"] += 1
            units = goal
        # The exchange closes on the mark price, not on the last trade. Both coins
        # at their high at once is the worst case for the short.
        # The archive misses the mark price of eight days: the spot high stands in.
        high = np.maximum(np.where(np.isnan(mark[:, d, 1]), s[:, 1], mark[:, d, 1]), p[:, 0])
        at_high = cash - units @ (high - p[:, 0])
        exposure = units @ high
        if units.any():
            log["lowest margin"] = min(log["lowest margin"], at_high / exposure)
        if units.any() and at_high < CLOSE_OUT * exposure:
            sold = np.minimum(high, s[:, 1]) * (1 - FORCED) if watched else s[:, 2]
            fee = units @ ((PERP + FORCED) * high + SPOT * sold)
            cash = at_high + units @ sold - fee
            log["fees"] += fee
            log["closeouts"] += 1
            units = np.zeros(2)
        else:
            following = np.array([perp[k, d + 1, 0] for k in range(2)])
            paid = (units * p[:, 0]) @ funding[:, d]
            log["funding"] += paid
            cash += paid - units @ (following - p[:, 0])
        equity.append((cash + units @ np.array([spot[k, d + 1, 0] for k in range(2)])) / fx[d + 1])
    return np.array(equity), log


def main():
    cache = Path(sys.argv[1])
    spot, perp = (np.stack([bars(cache, kind, n) for n in COINS]) for kind in ("spot", "perp"))
    mark = np.stack([bars(cache, "mark", n) for n in COINS])
    funding = np.stack([payments(cache, n) for n in COINS])
    listed = {r["TIME_PERIOD"]: r["OBS_VALUE"] for r in csv.DictReader(open(sys.argv[2])) if r["OBS_VALUE"]}
    fx, last = np.ones(len(DAYS)), np.nan
    for i, day in enumerate(DAYS):
        last = float(listed.get(str(day), last))
        fx[i] = last
    days = DAYS[int((START - FIRST).astype(int)) + 1 : int((END - FIRST).astype(int)) + 1]
    years = len(days) / 365
    for label, rates in (("in dollars", np.ones(len(DAYS))), ("in euros", fx)):
        for start, watched in ((1_000, False), (1_000, True), (10_000, False), (10_000, True)):
            curve, log = replay(start, spot, perp, mark, funding, rates, watched)
            path = np.r_[start, curve]
            drawdown = 1 - (path / np.maximum.accumulate(path)).min()
            per_year = {
                str(y): f"{curve[days.astype('datetime64[Y]') == y][-1] / (path[:-1][days.astype('datetime64[Y]') == y][0]) - 1:+.1%}"
                for y in np.unique(days.astype("datetime64[Y]"))
            }
            print(
                f"{label:10s} start {start:6d} {'coins sold at once' if watched else 'coins sold at the close':23s} end {curve[-1]:9.0f} {(curve[-1] / start) ** (1 / years) - 1:+.1%}/yr "
                f"maxDD {drawdown:.1%} average gain per month {(curve[-1] - start) / years / 12:.0f} | by year {per_year} | "
                + ", ".join(f"{k} {v:.2f}" if isinstance(v, float) else f"{k} {v}" for k, v in log.items())
            )


if __name__ == "__main__":
    main()
