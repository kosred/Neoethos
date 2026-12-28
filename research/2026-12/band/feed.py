"""Do the Nasdaq future and the CFD on the same index tell the band rule the same thing? See PREREG_feed.md.

python3 feed.py test                                        invented prices only
python3 feed.py run <NQ folder> <CFD folder> <out folder>   the frozen comparison, once

It asks whether two feeds agree. It says nothing about whether the rule earns money, and shows no total result of the CFD.
"""
import sys
from hashlib import sha256
from pathlib import Path
import numpy as np
import pandas as pd
import band as B

OLD = 2  # minutes a CFD price may be old at a check, and a fill may come late
YEAR = 252


def load_cfd(folder):
    parts = []
    for row in (B.HERE / "cfd.sha256").read_text().split("\n")[:-1]:
        wanted, name = row.split()
        file = Path(folder) / name
        if sha256(file.read_bytes()).hexdigest() != wanted:
            raise ValueError(f"{name} is not the file of the protocol")
        parts.append(pd.read_parquet(file))
    bars = pd.concat(parts, ignore_index=True)
    bars.insert(0, "timestamp", pd.to_datetime(bars.pop("time"), unit="s"))
    if bars.timestamp.duplicated().any() or bars.timestamp.iloc[-1] >= pd.Timestamp("2025-01-01"):
        raise ValueError("double stamps, or a row after 2024")
    return bars


def usable(table, end):
    """Checks whose price, fill, open, previous close and exit are all at most OLD minutes away from where they belong."""
    there = ~np.isnan(table[3])
    rows, minutes = np.arange(len(end)), np.arange(B.WIDTH)
    age = minutes - np.maximum.accumulate(np.where(there, minutes, -99), axis=1)  # 0: a bar in this very minute
    wait = np.minimum.accumulate(np.where(there, minutes, 999)[:, ::-1], axis=1)[:, ::-1] - minutes
    close = age[rows, end - 1] < OLD
    day = (wait[:, 0] < OLD) & np.r_[False, close[:-1]] & (wait[rows, end] < OLD)
    return day, (age[:, B.CHECKS - 1] < OLD) & (wait[:, B.CHECKS + 1] < OLD) & day[:, None]


def compare(future, cfd, end, days, skip):
    """The two tables of prices, session by session, under the opposite band rule and one minute of delay."""
    plans = [B.plan(days, x, end, skip, average=False) for x in (future, cfd)]
    plays = [B.play(days, x, end, skip, average=False) for x in (future, cfd)]
    live, counted = plans[0][2], ~plans[0][3]
    asked = live & counted[:, None]
    good = [usable(x, end) for x in (future, cfd)]
    checks = asked & good[0][1] & good[1][1]
    whole = counted & (checks | ~live).all(1)  # days on which every check is usable in both
    gap = np.abs(plans[0][0] - plans[1][0])[checks] * 1e4
    a, b = plans[0][1][checks], plans[1][1][checks]
    active = (a != 0) | (b != 0)
    x, y = plays[0].gross[whole], plays[1].gross[whole]
    year = x.index.year
    yearly = (y - x).groupby(year).mean() * YEAR * 100
    same = np.corrcoef(x, y)[0, 1] if x.std() > 0 and y.std() > 0 else 0.0
    slope = np.cov(x, y)[0, 1] / x.var() if x.std() > 0 else 0.0
    out = {
        "median move gap, bp": (np.median(gap), 2, "max"),
        "99% move gap, bp": (np.quantile(gap, 0.99), 10, "max"),
        "same side, all checks": ((a == b).mean(), 0.97, "min"),
        "same side, either active": ((a == b)[active].mean() if active.any() else 0.0, 0.95, "min"),
        "daily correlation": (same, 0.98, "min"),
        "size of daily results, distance from one": (abs(slope - 1), 0.05, "max"),
        "yearly mean, whole period, points": (abs((y - x).mean() * YEAR * 100), 1.0, "max"),
        "yearly mean, worst single year, points": (yearly.abs().max(), 3.0, "max"),
        "checks not usable": (1 - checks.sum() / asked.sum(), 0.005, "max"),
    }
    verdict = {k: bool(v <= limit if way == "max" else v >= limit) for k, (v, limit, way) in out.items()}
    for k, (v, limit, way) in out.items():
        print(f"  {k:42s} {v:9.4f}  {'at most' if way == 'max' else 'at least'} {limit:<6} {'ok' if verdict[k] else 'NOT OK'}")
    turned = [int(p.units[counted].sum()) for p in plays]
    print(f"  {counted.sum()} sessions, {(counted & ~whole).sum()} not usable in full, {asked.sum()} checks, {active.sum()} with a side in either, units changed {turned[0]} and {turned[1]}")
    print("  not usable, future and CFD apart:", [int((asked & ~g[1]).sum()) for g in good])
    print("  difference by year, points:", yearly.round(2).to_dict())
    print("FEEDS AGREE" if all(verdict.values()) else "FEEDS DO NOT AGREE")
    rows = pd.DataFrame({"future": plays[0].gross, "cfd": plays[1].gross, "future_units": plays[0].units, "cfd_units": plays[1].units, "usable": whole, "checks": asked.sum(1), "checks_usable": checks.sum(1), "sides_equal": ((plans[0][1] == plans[1][1]) & checks).sum(1)})
    return all(verdict.values()), rows[counted | np.isin(days, skip)], {k: v[0] for k, v in out.items()}


def run(nq_folder, cfd_folder, out):
    left = pd.to_datetime(pd.read_csv(B.HERE / "left_out.csv").session).to_numpy()
    days, future, end = B.sessions(B.load(nq_folder), *B.calendar())
    _, cfd, _ = B.sessions(load_cfd(cfd_folder), days, end)
    # The future must first give back the published rows of the frozen run.
    rows = pd.read_csv(B.HERE / "daily.csv", header=[0, 1], index_col=0)["opposite band only, 1 minute"]
    again = B.play(days, future, end, left, average=False)
    again = again[~again.idle | np.isin(again.index, left)]
    assert (again.index == pd.to_datetime(rows.index)).all() and np.allclose(again.gross, rows.gross, atol=1e-12, rtol=0) and (again.units == rows.units).all()
    print("the future gives back its 2,501 frozen rows")
    _, table, _ = compare(future, cfd, end, days, left)
    table.to_csv(Path(out) / "feed_daily.csv")


def test():
    bars, all_days, planned, shut = B.invented(1)
    skip = [all_days[200]]
    days, future, end = B.sessions(bars, planned, shut)
    rng = np.random.default_rng(8)

    def copy(level=0.992, noise=0.4, holes=0.0002):
        """The same market quoted by somebody else: another level that drifts slowly, small noise, steps of 0.1, no contract jump."""
        slow = level * (1 + np.cumsum(rng.normal(0, 2e-6, (len(days), 1)), 0))
        x = future.copy()
        x[:4] = np.round((x[:4] * slow + rng.normal(0, noise, x.shape[1:])) * 10) / 10
        x[1], x[2] = np.fmax(x[1], np.fmax(x[0], x[3])), np.fmin(x[2], np.fmin(x[0], x[3]))
        x[:, rng.random(x.shape[1:]) < holes] = np.nan
        return x

    def filled(x):
        """Without the holes of the invented future, which are far more than the limit allows."""
        x = x.copy()
        flat = pd.DataFrame(x[3]).ffill(axis=1).bfill(axis=1).to_numpy()
        for k in range(4):
            x[k] = np.where(np.isnan(x[k]), flat, x[k])
        return x

    future = filled(future)
    past = future.copy()
    print("#### the same market, another quote")
    good, rows, seen = compare(future, copy(), end, days, skip)
    assert good and len(rows) == len(days) - 14
    faults = {}
    x = np.roll(copy(), 5, axis=2)
    faults["five minutes late"] = x
    x = copy()
    x[:4] = x[0][:, :1] * (1 + (x[:4] / x[0][:, :1] - 1) / 2)
    faults["every move halved"] = x
    x = copy()
    for d in range(0, len(days), 3):
        x[:4, d, 120:200] = x[3, d, 119]
    faults["stands still for an hour and more, every third day"] = x
    x = copy()
    x[:, ::8, 150:165] = np.nan
    faults["a quarter of an hour without a quote, every eighth day"] = x
    x = copy()
    x[:4] = x[0][:, :1]
    faults["never moves"] = x
    x = copy()
    x[:4, 1::2] *= 1.004
    faults["a false gap every other day"] = x
    for name, x in faults.items():
        print("####", name)
        bad, _, values = compare(future, x, end, days, skip)
        assert not bad, name
        if name == "every move halved":
            assert values["size of daily results, distance from one"] > 0.3
    # Availability, by hand on one day: a price two minutes old at 11:00, then a fill two minutes late.
    one = future.copy()
    day, check = usable(one, end)
    assert day[1:].all() and not day[0] and check[1:, 0].all()
    k = 90
    for lost, wanted in (([k - 1], True), ([k - 1, k - 2], False), ([k + 1], True), ([k + 1, k + 2], False)):
        x = one.copy()
        x[:, 50, lost] = np.nan
        found = usable(x, end)[1][50]
        assert found[2] == wanted and found[[0, 1, 3, 4]].all(), lost
    x = one.copy()
    x[:, 50, [end[50] - 1, end[50] - 2]] = np.nan
    assert usable(x, end)[0][50] and not usable(x, end)[0][51]  # a lost close spoils the next day, not this one
    # The histories are each feed's own: a change in the CFD must not reach the future.
    assert np.array_equal(past, future, equal_nan=True)
    print("a good copy passes, six faults do not, availability by hand: as they should be")


if __name__ == "__main__":
    if sys.argv[1] == "test":
        test()
    else:
        run(*sys.argv[2:5])
