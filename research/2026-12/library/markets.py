"""Do moves of other markets help? 2019 only (PREREG_markets.md).

python3 markets.py <folder with m1_*.npz> <folder with SP-201901.txt ... of INFORE>
"""
import sys
from pathlib import Path
from zoneinfo import ZoneInfo
import lightgbm as lgb
import numpy as np
import pandas as pd
from context import moves_of, spread_votes, verdict
from library import COST, HOLDS, QUARTER, SLOTS, report, sessions

MARKETS = ("SP", "ND", "FDAX", "FESX", "NKD", "CL", "CB", "NG", "HG", "XAUUSD", "XAGUSD")
BACK, DELAY, STALE = (5, 15, 60, 240), 3, 30


def feed(folder, name):
    """Minute closes on a UTC minute count. The files carry Berlin time."""
    parts = [pd.read_csv(p, header=None, usecols=[0, 1, 5]) for p in sorted(Path(folder).glob(f"{name}-2019*.txt"))]
    t = pd.concat(parts)
    when = pd.to_datetime(t[0] + " " + t[1], format="%m/%d/%Y %H:%M")
    when = when.dt.tz_localize(ZoneInfo("Europe/Berlin"), ambiguous=False, nonexistent="shift_forward").dt.tz_convert("UTC")
    minute = when.dt.tz_localize(None).to_numpy("datetime64[m]").astype(np.int64)
    order = np.argsort(minute, kind="stable")
    minute, close = minute[order], t[5].to_numpy(float)[order]
    last = np.r_[minute[1:] != minute[:-1], True]
    return minute[last], close[last]


def known(minute, close, at, back):
    """Move over `back` minutes, seen DELAY minutes before `at`. NaN when stale."""
    i = np.searchsorted(minute, at - DELAY, side="right") - 1
    j = np.searchsorted(minute, at - DELAY - back, side="right") - 1
    ok = (i >= 0) & (j >= 0)
    ok &= (at - DELAY - minute[np.maximum(i, 0)] <= STALE) & (at - DELAY - back - minute[np.maximum(j, 0)] <= STALE)
    return np.where(ok, np.log(close[np.maximum(i, 0)] / close[np.maximum(j, 0)]), np.nan)


def table(folder, own, days):
    """Days x slots x facts, each in units of its own usual size so far."""
    seven = [int((pd.Timestamp(d) + pd.Timedelta(hours=7)).tz_localize("Europe/London").timestamp() // 60) for d in days]
    at = (np.array(seven)[:, None] + QUARTER // 60_000 * np.arange(SLOTS)).ravel()
    columns = []
    for minute, close in [feed(folder, m) for m in MARKETS] + [own]:
        for back in BACK:
            x = pd.Series(known(minute, close, at, back))
            usual = x.abs().expanding(200).mean().shift(1)
            columns.append((x / usual).clip(-6, 6).fillna(0.0).to_numpy())
    return np.stack(columns, 1).reshape(len(days), SLOTS, -1)


def ridge(x, y, new):
    mean, size = x.mean(0), x.std(0) + 1e-9
    z = (x - mean) / size
    beta = np.linalg.solve(z.T @ z + 0.1 * len(z) * np.eye(z.shape[1]), z.T @ (y - y.mean()))
    return y.mean() + (new - mean) / size @ beta


def trees(x, y, new):
    settings = {"objective": "l2", "num_leaves": 7, "learning_rate": 0.03, "min_data_in_leaf": 200, "verbose": -1, "seed": 1, "num_threads": 2, "deterministic": True}
    return lgb.train(settings, lgb.Dataset(x, y), 150).predict(new)


def study(pair, facts, price, months):
    moves = moves_of(price)
    for label, model in (("LINE", ridge), ("TREES", trees)):
        for a, hold in enumerate(HOLDS):
            guess = np.full(price[:, 1:].shape, np.nan)
            for month in range(4, 12):
                old, new = months < month, months == month
                x = facts[old].reshape(-1, facts.shape[2])
                guess[new] = model(x, moves[old, a].ravel().astype(float), facts[new].reshape(-1, facts.shape[2])).reshape(-1, SLOTS)
            since = int(np.argmax(months >= 4))
            side = np.nan_to_num(np.where(np.abs(guess) > COST[pair], np.sign(guess), 0.0))
            position = np.zeros(side.shape)
            for d in range(since, len(side)):
                now, voters = np.zeros((len(HOLDS), SLOTS)), np.zeros((len(HOLDS), SLOTS))
                now[a], voters[a] = side[d], np.abs(side[d])
                position[d] = spread_votes(now, voters)
            _, net = report(f"{pair} {label} {hold * 15}m", position, price, COST[pair], since)
            link = np.corrcoef(guess[since:].ravel(), moves[since:, a].ravel())[0, 1]
            print(f"{'':22s} correlation of guess and move {link:+.4f} -> {verdict(net)}", flush=True)


def main():
    folder = sys.argv[2]
    for pair in COST:
        _, days, _, price = sessions(sys.argv[1], pair)
        keep = (days >= np.datetime64("2019-01-03")) & (days < np.datetime64("2019-12-01"))
        days, price = days[keep], price[keep]
        z = np.load(Path(sys.argv[1]) / f"m1_{pair}.npz")
        minute = z["ms"] // 60_000 + 1  # known when the minute is over
        facts = table(folder, (minute, z["close"]), days)
        months = days.astype("datetime64[M]").astype(int) % 12 + 1
        print(f"== {pair}: {len(days)} days, {facts.shape[2]} facts, share of empty {np.mean(facts == 0):.0%}", flush=True)
        if pair == "EURUSD":
            other = price.copy()
            other[:, 1:] += np.cumsum(1.5 * facts[:, :, MARKETS.index("SP") * len(BACK) + 1], 1)
            print("-- planted: the pair follows the S&P")
            study(pair, facts, other, months)
            print("-- real prices")
        study(pair, facts, price, months)


if __name__ == "__main__":
    main()
