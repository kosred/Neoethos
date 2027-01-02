"""The published noise band rule on the Nasdaq future, without a parameter of ours. See PREREG_band.md.

python3 band.py test                         invented prices only
python3 band.py run <folder of NQ_1min_*.parquet> <out>     the frozen run, once
"""
import sys
from hashlib import sha256
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "library"))
from library import tstat

OPEN, WIDTH, HALF, FULL = 570, 450, 210, 390  # minutes of the New York day: 09:30 to 17:00, and the closes 13:00 and 16:00
CHECKS, DAYS, ROUND_TRIP, POINTS = np.arange(30, FULL, 30), 14, 1e-4, 1.5


def load(folder):
    parts = []
    for row in (HERE / "files.sha256").read_text().split("\n")[:-1]:
        wanted, name = row.split()
        file = Path(folder) / name
        if sha256(file.read_bytes()).hexdigest() != wanted:
            raise ValueError(f"{name} is not the file of the protocol")
        parts.append(pd.read_parquet(file))
    bars = pd.concat(parts, ignore_index=True)
    twice = bars[bars.timestamp.duplicated(keep=False)].groupby("timestamp")
    prices = int((twice[["open", "high", "low", "close"]].nunique().max(axis=1) > 1).sum())
    print(f"{len(parts)} files as in the protocol, {len(bars)} rows, {twice.ngroups} double stamps: {prices} with other prices, {int((twice.volume.nunique() > 1).sum())} with another volume")
    if prices or bars.timestamp.iloc[-1] >= pd.Timestamp("2025-01-01"):
        raise ValueError("double stamps with other prices, or a row after 2024")
    return bars.drop_duplicates("timestamp")


def calendar():
    """The sessions of the New York stock market, 2015 to 2024, and the column of each close. Not read from the prices."""
    x = pd.read_csv(HERE / "sessions.csv")
    return pd.to_datetime(x.session), np.where(x.closes == "13:00", HALF, FULL)


def sessions(bars, days, end):
    """Sessions by minutes from 09:30 to 17:00 New York for open, high, low, close and volume. The minutes after the close
    are there for the fills only. A session without any bar is left out and named."""
    ny = bars.timestamp.dt.tz_localize("UTC").dt.tz_convert("America/New_York")
    minute = (ny.dt.hour * 60 + ny.dt.minute).to_numpy() - OPEN
    row = pd.Index(days).get_indexer(ny.dt.tz_localize(None).dt.normalize())
    kept = (minute >= 0) & (minute < WIDTH) & (row >= 0)
    table = np.full((5, len(days), WIDTH), np.nan)
    for k, name in enumerate(("open", "high", "low", "close", "volume")):
        table[k, row[kept], minute[kept]] = bars[name].to_numpy()[kept]
    there = ~np.isnan(table[3]).all(1)
    if not there.all():
        print("sessions without a bar:", [str(d.date()) for d in np.asarray(days)[~there].astype("datetime64[s]").tolist()])
    return pd.DatetimeIndex(days)[there], table[:, there], np.asarray(end)[there]


def positions(price, upper, lower, mean=None):
    """Wanted side at each check. With the session's average price: outside the near band and beyond the average, or nothing.
    Without it: outside a band, and kept until the price is outside the opposite one."""
    if mean is not None:
        return np.where(price > np.maximum(upper, mean), 1, np.where(price < np.minimum(lower, mean), -1, 0))
    side = np.where(price > upper, 1, np.where(price < lower, -1, 0))
    for k in range(1, side.shape[1]):
        side[:, k] = np.where(side[:, k] == 0, side[:, k - 1], side[:, k])
    return side


def plan(days, table, end, skip, average=True):
    """Of each session, at each check: the move from the open, the wanted side, whether the check exists, whether the price
    is outside the band now, and then the days left out."""
    o, h, l, c, v = table
    known = pd.DataFrame(c).ffill(axis=1).to_numpy()  # column k: the price when minute k has ended
    first = pd.DataFrame(o).bfill(axis=1).to_numpy()  # the first trade from minute k on, also after the close
    start, closing = first[:, 0], known[np.arange(len(days)), end - 1]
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
    return price / start[:, None] - 1, np.where(live & ~idle[:, None], side, 0), live, (price > upper) | (price < lower), idle


def play(days, table, end, skip, average=True, lag=1, need_exit=True):
    """One row a session: result before costs over the price at the open, sides changed by one unit, and the open.
    A position without a trade after the close stops the run, or without `need_exit` leaves that day's results empty."""
    _, side, live, _, idle = plan(days, table, end, skip, average)
    rows = np.arange(len(days))
    first = pd.DataFrame(table[0]).bfill(axis=1).to_numpy()
    start = first[:, 0]
    out = first[rows, end]
    stuck = np.isnan(out) & side.any(1)
    if need_exit and stuck.any():
        raise ValueError("an open position without a trade after the close")
    fills = np.column_stack([np.where(live, first[:, CHECKS + lag], out[:, None]), np.nan_to_num(out)])
    fills = np.where(side.any(1)[:, None], fills, 0)
    gross, long = [np.where(stuck, np.nan, (x * np.diff(fills, axis=1)).sum(1) / start) for x in (side, np.maximum(side, 0))]
    units = np.abs(np.diff(np.column_stack([np.zeros(len(days)), side, np.zeros(len(days))]), axis=1)).sum(1)
    return pd.DataFrame({"gross": gross, "units": units, "open": start, "idle": idle, "long": long}, index=days)


def line(name, r):
    years = r.groupby(r.index.year).sum()
    path = (1 + r).cumprod()
    print(f"  {name:34s} a year {r.mean() * 252:+7.2%}, moves {r.std() * 252**0.5:6.2%}, Sharpe {r.mean() / r.std() * 252**0.5:+.2f}, t {tstat(r.to_numpy()):+.2f}, deepest fall {(path / path.cummax().clip(lower=1) - 1).min():.1%}")
    return years


def run(bars, days, end, skip, out=None):
    days, table, end = sessions(bars, days, end)
    print(f"{len(days)} sessions, {np.sum(end == HALF)} half days, {np.sum(np.isnan(table[3])[:, :HALF].any(1))} with a missing minute before 13:00, {np.isin(days, skip).sum()} sessions left out")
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
    bars, shut = pd.concat(out, ignore_index=True), np.where(np.isin(np.arange(len(days)), (90, 91)), HALF, FULL)
    return bars, days, days.delete(40), np.delete(shut, 40)


def by_hand(bars, closes, day, sessions_before, skip, average, lag):
    """One session with a dictionary of bars and a loop, the way a person would do it."""

    def bar(d):
        return bars[d], closes[d] + OPEN

    def known(x, m):  # last price before minute m
        return x[max(k for k in x if OPEN <= k < m)][3]

    def trade(x, m):
        return x[min(k for k in x if k >= m)][0]

    x, shut = bar(day)
    start = trade(x, OPEN)
    side, held, gross, units, paid = 0, 0, 0.0, 0, 0.0
    if len(sessions_before) >= DAYS and day not in skip:
        y, y_shut = bar(sessions_before[-1])
        last_close = known(y, y_shut)
        for m in range(600, shut, 30):
            had = [d for d in sessions_before if bar(d)[1] > m][-DAYS:]
            usual = np.mean([abs(known(bar(d)[0], m) / trade(bar(d)[0], OPEN) - 1) for d in had])
            now = known(x, m)
            top, bottom = max(start, last_close) * (1 + usual), min(start, last_close) * (1 - usual)
            seen = [x[k] for k in sorted(x) if OPEN <= k < m]
            mean = sum(b[4] * (b[1] + b[2] + b[3]) / 3 for b in seen) / sum(b[4] for b in seen)
            if average:
                side = 1 if now > top and now > mean else -1 if now < bottom and now < mean else 0
            else:
                side = 1 if now > top else -1 if now < bottom else side
            if side != held:
                price = trade(x, m + lag)
                gross += held * (price - paid)
                units, held, paid = units + abs(side - held), side, price
    if held:
        gross += held * (trade(x, shut) - paid)
    return gross / start, units + abs(held)


def test():
    bars, all_days, planned, shut = invented(1)
    skip = [all_days[200]]
    days, table, end = sessions(bars, planned, shut)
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
                gross, units = by_hand(book, dict(zip(days, end)), days[n], list(days[:n]), skip, average, lag)
                assert np.isclose(x.gross.iloc[n], gross) and x.units.iloc[n] == units, (days[n], average, lag, x.iloc[n], gross, units)
            assert x[np.isin(days, skip)].units.eq(0).all() and (x.units[:14] == 0).all()
    both = play(days, table, end, skip)
    turned = play(days, table, end, skip, average=False)
    assert (both.units >= 4).any() and (turned.units >= 4).any()
    # Without the skip the switch looks like news: the band must have been moved by it.
    assert not np.isclose(play(days, table, end, [])[["gross", "units"]].to_numpy()[np.isin(days, skip)], 0).all()
    # Holes at the close: the first trade after it counts, the day stays a full one, and no trade at all stops the run.
    late = table.copy()
    late[0, :, FULL] += 100
    held = np.flatnonzero((play(days, late, end, skip).gross != both.gross) & (end == FULL))[5]  # still open at the close
    late = table.copy()
    late[:, held, [FULL - 1, FULL, FULL + 1]] = np.nan
    moved = play(days, late, end, skip).gross.iloc[held] - both.gross.iloc[held]
    assert np.isclose(abs(moved), abs(table[0, held, FULL + 2] - table[0, held, FULL]) / table[0, held, 0]) and moved != 0
    late[:, held, FULL:] = np.nan
    try:
        play(days, late, end, skip)
    except ValueError:
        pass
    else:
        raise AssertionError("a position without an exit was accepted")
    # Ariadne's sums of the written rule on these prices, review 6525042232.
    counted = both[~both.idle | np.isin(days, skip)]
    other = turned[~turned.idle | np.isin(days, skip)]
    assert len(counted) == 505 and (counted.units.sum(), other.units.sum()) == (1160, 774)
    assert np.isclose((counted.gross - ROUND_TRIP / 2 * counted.units).sum(), -0.0806888279, atol=1e-10, rtol=0)
    assert np.isclose(other.gross.sum(), 0.0709111307, atol=1e-10, rtol=0)
    # A later price must not reach an earlier side: raise the rest of one day.
    changed = table.copy()
    changed[:4, 150, 211:] *= 1.01  # after 13:00
    a, b = [play(days, x, end, skip, lag=0) for x in (table, changed)]
    assert a.iloc[:150].equals(b.iloc[:150])
    # Costs: a position turned round pays twice.
    price = np.array([[102.0, 97.0, 100.0]])
    assert positions(price, np.full((1, 3), 101.0), np.full((1, 3), 99.0), np.full((1, 3), 100.0)).tolist() == [[1, -1, 0]]
    assert positions(price, np.full((1, 3), 101.0), np.full((1, 3), 99.0)).tolist() == [[1, -1, -1]]
    print("sessions, half days, switch, fills, bands, average, turns and later prices: as they should be")
    print("#### a random walk")
    run(bars, planned, shut, skip)
    print("#### a market that goes on in the direction of its day")
    run(invented(3, 0.08)[0], planned, shut, skip)


if __name__ == "__main__":
    if sys.argv[1] == "test":
        test()
    else:
        run(load(sys.argv[2]), *calendar(), pd.to_datetime(pd.read_csv(HERE / "left_out.csv").session).to_numpy(), sys.argv[3])
