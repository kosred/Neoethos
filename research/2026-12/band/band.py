"""The published noise band rule on the Nasdaq future, without a parameter of ours. See PREREG_band.md.

python3 band.py test                         invented prices only
python3 band.py run <folder of NQ_1min_*.parquet> <out>     the frozen run, once
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "library"))
from library import tstat

OPEN, WIDTH, HALF, FULL = 570, 391, 210, 390  # minutes of the New York day; the last column is the bar that starts at 16:00
CHECKS, DAYS, ROUND_TRIP, POINTS = np.arange(30, FULL, 30), 14, 1e-4, 1.5


def load(folder):
    files = sorted(Path(folder).glob("NQ_1min_*.parquet"))
    assert [int(f.stem[-4:]) for f in files] == list(range(2015, 2025)), "one file a year, 2015 to 2024 and nothing later"
    bars = pd.concat([pd.read_parquet(f) for f in files])
    assert bars.timestamp.iloc[-1] < pd.Timestamp("2025-01-01")
    return bars.drop_duplicates("timestamp")


def sessions(bars):
    """Days by minutes from 09:30 to 16:00 New York for open, high, low, close and volume, and the column of the cash close.
    The future trades until 13:00 on days when the stock market is shut, and until 13:15 on its half days."""
    ny = bars.timestamp.dt.tz_localize("UTC").dt.tz_convert("America/New_York")
    minute = (ny.dt.hour * 60 + ny.dt.minute).to_numpy() - OPEN
    kept = (minute >= 0) & (minute < WIDTH)
    day, minute, bars = ny.dt.tz_localize(None).dt.normalize()[kept], minute[kept], bars[kept]
    code, days = pd.factorize(day, sort=True)
    table = np.full((5, len(days), WIDTH), np.nan)
    for k, name in enumerate(("open", "high", "low", "close", "volume")):
        table[k, code, minute] = bars[name]
    last = np.array([np.flatnonzero(x)[-1] for x in ~np.isnan(table[3])])
    end = np.where(last >= FULL - 1, FULL, HALF)
    stock = last >= HALF
    return days[stock], table[:, stock], end[stock]


def positions(price, upper, lower, mean=None):
    """Wanted side at each check. With the session's average price: outside the near band and beyond the average, or nothing.
    Without it: outside a band, and kept until the price is outside the opposite one."""
    if mean is not None:
        return np.where(price > np.maximum(upper, mean), 1, np.where(price < np.minimum(lower, mean), -1, 0))
    side = np.where(price > upper, 1, np.where(price < lower, -1, 0))
    for k in range(1, side.shape[1]):
        side[:, k] = np.where(side[:, k] == 0, side[:, k - 1], side[:, k])
    return side


def play(days, table, end, skip, average=True, lag=1):
    """One row a session: result before costs over the price at the open, sides changed by one unit, and the open."""
    o, h, l, c, v = table
    rows = np.arange(len(days))
    known = pd.DataFrame(c).ffill(axis=1).to_numpy()  # column k: the price when minute k has ended
    first = pd.DataFrame(np.where(np.isnan(o), np.nan, o)).bfill(axis=1).to_numpy()  # the first trade from minute k on
    start, closing = first[:, 0], known[rows, end - 1]
    before = np.r_[np.nan, closing[:-1]]
    price = known[:, CHECKS - 1]
    live = CHECKS < end[:, None]
    move = np.where(live, np.abs(price / start[:, None] - 1), np.nan)
    usual = np.full_like(move, np.nan)
    for k in range(len(CHECKS)):  # the last 14 sessions that had this time of day, never today
        there = np.flatnonzero(live[:, k])
        usual[there, k] = pd.Series(move[there, k]).rolling(DAYS).mean().shift(1)
    upper = np.maximum(start, before)[:, None] * (1 + usual)
    lower = np.minimum(start, before)[:, None] * (1 - usual)
    traded = np.nan_to_num(v)
    mean = np.cumsum(traded * np.nan_to_num((h + l + c) / 3), 1) / np.maximum(np.cumsum(traded, 1), 1)
    side = positions(price, upper, lower, mean[:, CHECKS - 1] if average else None)
    idle = np.isnan(usual[:, 0]) | np.isin(days, skip)
    side = np.where(live & ~idle[:, None], side, 0)
    out = np.where(np.isnan(first[rows, end]), closing, first[rows, end])
    fills = np.where(live, first[:, np.minimum(CHECKS + lag, FULL)], out[:, None])
    fills = np.column_stack([np.where(np.isnan(fills), out[:, None], fills), out])
    gross = (side * np.diff(fills, axis=1)).sum(1) / start
    units = np.abs(np.diff(np.column_stack([np.zeros(len(days)), side, np.zeros(len(days))]), axis=1)).sum(1)
    return pd.DataFrame({"gross": gross, "units": units, "open": start, "idle": idle, "long": (np.maximum(side, 0) * np.diff(fills, axis=1)).sum(1) / start}, index=days)


def line(name, r):
    years = r.groupby(r.index.year).sum()
    path = (1 + r).cumprod()
    print(f"  {name:34s} a year {r.mean() * 252:+7.2%}, moves {r.std() * 252**0.5:6.2%}, Sharpe {r.mean() / r.std() * 252**0.5:+.2f}, t {tstat(r.to_numpy()):+.2f}, deepest fall {(path / path.cummax().clip(lower=1) - 1).min():.1%}")
    return years


def run(bars, skip, out=None):
    days, table, end = sessions(bars)
    print(f"{len(days)} sessions, {np.sum(end == HALF)} half days, {np.sum(np.isnan(table[3])[:, :HALF].any(1))} with a missing minute before 13:00, {np.isin(days, skip).sum()} contract switches left out")
    years, kept = {}, {}
    for name, average, lag in (("DECIDES: band and average, 1 minute", True, 1), ("the same, at once", True, 0), ("opposite band only, 1 minute", False, 1)):
        x = play(days, table, end, skip, average, lag)
        x = x[~x.idle | np.isin(x.index, skip)]
        net = x.gross - ROUND_TRIP / 2 * x.units
        print(f"{name}: {len(x)} sessions, {(x.units > 0).mean():.0%} with a trade, {x.units.sum() / 2 / len(x):.2f} round trips a session")
        line("before costs", x.gross)
        years[name] = line("1 basis point a round trip", net)
        line("1.5 points a round trip", x.gross - POINTS / 2 * x.units / x.open)
        line("before costs, longs only", x.long)
        line("before costs, shorts only", x.gross - x.long)
        kept[name] = x.assign(net=net)
    print((pd.DataFrame(years) * 100).round(1).to_string())
    net = kept["DECIDES: band and average, 1 minute"].net
    old, new = net[net.index.year < 2020].mean(), net[net.index.year >= 2020].mean()
    good = tstat(net.to_numpy()) >= 2.5 and old > 0 and new > 0
    print(f"halves {old * 252:+.2%} {new * 252:+.2%} a year, t {tstat(net.to_numpy()):+.2f} -> {'PASS' if good else 'FAIL'}")
    if out:
        pd.concat(kept, axis=1).to_csv(out)
    return kept


def invented(seed, drift=0.0):
    """Two years of minutes with a real New York clock, half days, holidays, holes and a jump at a contract switch."""
    rng, out, level = np.random.default_rng(seed), [], 10_000.0
    days = pd.bdate_range("2015-01-05", "2016-12-30")
    for n, day in enumerate(days):
        last = {40: 780, 90: 795, 91: 795}.get(n, 1020)
        minute = np.arange(480, last)
        level *= 1 + (0.013 if n == 200 else rng.normal(0, 0.004))
        step = rng.normal(0, 0.0004, (len(minute), 4))
        if drift:
            go = np.cumsum(step[:, 3])
            step[1:, 0] += drift * np.sign(np.r_[0, go[:-2]]) * 0.0004
        path = level * np.exp(np.cumsum(step.ravel() / 2)).reshape(-1, 4)
        o = np.r_[level, path[:-1, 3]]
        x = np.round(np.column_stack([o, path]) * 4) / 4
        stamp = pd.DatetimeIndex(day + pd.to_timedelta(minute, unit="min")).tz_localize("America/New_York").tz_convert("UTC").tz_localize(None)
        frame = pd.DataFrame({"timestamp": stamp, "open": x[:, 0], "high": x.max(1), "low": x.min(1), "close": x[:, 4], "volume": rng.integers(1, 900, len(minute))})
        out.append(frame[rng.random(len(frame)) > (0.05 if n % 7 == 0 else 0)])
        level = path[-1, 3]
    return pd.concat(out, ignore_index=True), days


def by_hand(bars, day, sessions_before, skip, average, lag):
    """One session with a dictionary of bars and a loop, the way a person would do it."""

    def bar(d):
        x = bars[d]
        shut = 780 if max(x) < 959 else 960
        return x, shut

    def known(x, m):  # last price before minute m
        return x[max(k for k in x if OPEN <= k < m)][3]

    def trade(x, m, shut):
        later = [k for k in x if m <= k <= shut]
        return x[min(later)][0] if later else known(x, shut)

    x, shut = bar(day)
    start = trade(x, OPEN, shut)
    side, held, gross, units, paid = 0, 0, 0.0, 0, 0.0
    if len(sessions_before) >= DAYS and day not in skip:
        y, y_shut = bar(sessions_before[-1])
        last_close = known(y, y_shut)
        for m in range(600, shut, 30):
            had = [d for d in sessions_before if bar(d)[1] > m][-DAYS:]
            usual = np.mean([abs(known(bar(d)[0], m) / trade(bar(d)[0], OPEN, bar(d)[1]) - 1) for d in had])
            now = known(x, m)
            top, bottom = max(start, last_close) * (1 + usual), min(start, last_close) * (1 - usual)
            seen = [x[k] for k in sorted(x) if OPEN <= k < m]
            mean = sum(b[4] * (b[1] + b[2] + b[3]) / 3 for b in seen) / sum(b[4] for b in seen)
            if average:
                side = 1 if now > top and now > mean else -1 if now < bottom and now < mean else 0
            else:
                side = 1 if now > top else -1 if now < bottom else side
            if side != held:
                price = trade(x, m + lag, shut)
                gross += held * (price - paid)
                units, held, paid = units + abs(side - held), side, price
    gross += held * (trade(x, shut, shut) - paid)
    return gross / start, units + abs(held)


def test():
    bars, all_days = invented(1)
    skip = [all_days[200]]
    days, table, end = sessions(bars)
    assert len(days) == len(all_days) - 1 and all_days[40] not in days and np.flatnonzero(end == HALF).tolist() == [89, 90]
    ny = bars.timestamp.dt.tz_localize("UTC").dt.tz_convert("America/New_York").dt.tz_localize(None)
    book = {}
    for d, m, *b in zip(ny.dt.normalize(), ny.dt.hour * 60 + ny.dt.minute, bars.open, bars.high, bars.low, bars.close, bars.volume):
        book.setdefault(d, {})[m] = b
    look = [*range(12, 20), 60, *range(86, 108), *range(196, 206), *np.random.default_rng(2).integers(20, len(days), 60)]
    for average in (True, False):
        for lag in (1, 0):
            x = play(days, table, end, skip, average, lag)
            for n in look:
                gross, units = by_hand(book, days[n], list(days[:n]), skip, average, lag)
                assert np.isclose(x.gross.iloc[n], gross) and x.units.iloc[n] == units, (days[n], average, lag, x.iloc[n], gross, units)
            assert x[np.isin(days, skip)].units.eq(0).all() and (x.units[:14] == 0).all()
    both = play(days, table, end, skip)
    turned = play(days, table, end, skip, average=False)
    assert (both.units >= 4).any() and (turned.units >= 4).any()
    # Without the skip the switch looks like news: the band must have been moved by it.
    assert not np.isclose(play(days, table, end, [])[["gross", "units"]].to_numpy()[np.isin(days, skip)], 0).all()
    # A later price must not reach an earlier side: raise everything after 13:00 on one day.
    changed = table.copy()
    changed[:4, 150, 211:] *= 1.01
    a, b = [play(days, x, end, skip, lag=0) for x in (table, changed)]
    assert a.iloc[:150].equals(b.iloc[:150])
    # Costs: a position turned round pays twice.
    price = np.array([[102.0, 97.0, 100.0]])
    assert positions(price, np.full((1, 3), 101.0), np.full((1, 3), 99.0), np.full((1, 3), 100.0)).tolist() == [[1, -1, 0]]
    assert positions(price, np.full((1, 3), 101.0), np.full((1, 3), 99.0)).tolist() == [[1, -1, -1]]
    print("sessions, half days, switch, fills, bands, average, turns and later prices: as they should be")
    print("#### a random walk")
    run(bars, skip)
    print("#### a market that goes on in the direction of its day")
    run(invented(3, 0.08)[0], skip)


if __name__ == "__main__":
    if sys.argv[1] == "test":
        test()
    else:
        run(load(sys.argv[2]), pd.to_datetime(pd.read_csv(HERE / "switch_days.csv").session).to_numpy(), sys.argv[3])
