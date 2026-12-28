"""PR 62 independent band audit. Synthetic inputs only. Python 3.11+, NumPy, NY tzdata.
Run python band_check.py. No market data or external services.
Reference recipe for invented inputs only: b53337ed, band/band.py invented(1).
Times are minute starts. OHLC are integer ticks, four ticks per index point.
"""
from collections import defaultdict, deque
from datetime import datetime, timedelta
from hashlib import sha256
from math import fsum, sqrt
from zoneinfo import ZoneInfo
import numpy as np

NY = ZoneInfo("America/New_York")
START, EARLY, FULL = 570, 780, 960
MODES = ("band", "opposite", "instant")


def invented():
    rng = np.random.default_rng(1)
    price = 10000.
    days = {}
    calendar = {}
    digest = sha256()
    d = datetime(2015, 1, 5, tzinfo=NY)
    while d.year < 2017:
        if d.weekday() < 5:
            k = len(days)
            limit = 780 if k == 40 else 795 if k in (90, 91) else 1020
            minute = np.arange(480, limit)
            n = len(minute)
            price *= 1 + (.013 if k == 200 else rng.normal(0, .004))
            values = price * np.exp(np.cumsum(rng.normal(0, .0004, 4*n)*.5))
            ticks = np.rint(np.c_[np.r_[price, values[3:-1:4]],
                                  values.reshape(n, 4)]*4).astype('i8')
            volume = rng.integers(1, 900, n)
            keep = rng.random(n) > (0 if k%7 else .05)
            data = np.c_[minute + int(d.timestamp())//60, ticks[:, 0],
                         ticks.max(1), ticks.min(1), ticks[:, -1], volume]
            digest.update(data[keep].astype('<i8').tobytes())
            days[d.date().isoformat()] = data[keep]
            if k != 40:
                calendar[d.date().isoformat()] = EARLY if k in (90, 91) else FULL
            price = values[-1]
        d += timedelta(days=1)
    return days, calendar, digest.hexdigest()


def minutes(rows):
    midnight = datetime.fromtimestamp(int(rows[0, 0])*60, NY).replace(
        hour=0, minute=0, second=0, microsecond=0)
    return rows[:, 0]-int(midnight.timestamp())//60


def session(rows, end, legacy):
    clock = minutes(rows)
    if not np.all(np.diff(clock)>0):
        raise ValueError("unsorted or duplicate")
    r = clock.searchsorted(START)
    j = clock.searchsorted(end)
    if j <= r:
        raise ValueError("empty")
    before = int(rows[j-1, 4])
    if legacy and (j == len(clock) or clock[j] > FULL):
        fill = before  # reproduce the peer's truncation only for the comparison
    elif j < len(clock):
        fill = int(rows[j, 1])
    else:
        raise ValueError("no open after close")
    return clock, r, j, before, fill


def book(opening, changes):
    # Cash balance at each execution, plus separate long and short attribution.
    pos = cash = units = long = short = 0
    for target, px in changes:
        change = target-pos
        cash -= px*change
        units += abs(change)
        long -= px*(max(target, 0)-max(pos, 0))
        short -= px*(min(target, 0)-min(pos, 0))
        pos = target
    assert pos == 0 and long + short == cash and units%2 == 0
    gross = cash/opening
    return (units, gross, gross-.00005*units, gross-3*units/opening,
            long/opening, short/opening)


def run(days, calendar, excluded, legacy=False):
    history = defaultdict(lambda: deque(maxlen=14))
    results = {m:{} for m in MODES}
    orders = {}
    previous = None
    for day, end in calendar.items():
        rows = days[day]
        clock, r, j, close, exit_px = session(rows, end, legacy)
        opening = int(rows[r, 1])
        warm = len(history[600]) < 14
        changes = {m:[] for m in MODES}
        carry = 0
        for t in range(600, end, 30):
            stop = clock.searchsorted(t)
            if stop <= r:
                raise ValueError("no observations before checkpoint")
            q = int(rows[stop-1, 4])
            h = history[t]
            if day not in excluded and len(h)==14:
                band = fsum(h)/14
                hi = max(opening, previous)*(1+band)
                lo = min(opening, previous)*(1-band)
                cross = int(q>hi)-int(q<lo)
                if cross:
                    carry = cross
                # Avoid rounding at the VWAP boundary.
                bars = rows[r:stop]
                imbalance = int((3*q-bars[:, 2:5].sum(1)) @ bars[:, 5])
                if bars[:, 5].sum() <= 0:
                    raise ValueError("missing volume")
                side = cross if cross*imbalance > 0 else 0
                for m in MODES:
                    target = carry if m=="opposite" else side
                    at = clock.searchsorted(t+int(m!="instant"))
                    if at >= j:
                        raise ValueError("no executable bar before close")
                    changes[m].append((target, int(rows[at, 1])))
            h.append(abs(q-opening)/opening)
        previous = close
        if not warm:
            for m in MODES:
                changes[m].append((0, exit_px))
                results[m][day] = book(opening, changes[m])
                orders[m, day] = changes[m]
    return results, orders


def nw(x):
    # Bartlett weights by a moving sum of zero-padded daily residuals.
    a = np.asarray(x)
    w = np.convolve(a-a.mean(), np.ones(5))
    return fsum(x)/sqrt(float(w@w)/5) if w@w > 0 else 0.


def summary(results):
    for key, ledger in results.items():
        a = np.array(list(ledger.values()))
        print(key, len(a), int(a[:, 0].sum()), *map(lambda col: round(fsum(col), 10), a[:, 1:4].T),
              "NW4", round(nw(a[:, 2]), 8))


def check():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    days, calendar, digest = invented()
    assert sum(map(len, days.values())) == 278079
    assert digest == "f5c9a5764caf906a9f37a9487afdfcf6748c65fd0fb3ab1260839a7521af27c3"
    assert list(days)[40] not in calendar
    assert [d for d in calendar if calendar[d] == EARLY] == list(days)[90:92]
    roll = "2015-10-12"
    assert list(days)[200] == roll
    old, legacy_orders = run(days, calendar, {roll}, legacy=True)
    strict, orders = run(days, calendar, {roll})
    print("Synthetic only", digest)
    print("Columns: rule, days, units, gross sum, net sum (1 bp), net sum (1.5 pt), NW4 (1 bp)")
    for title, results in (("Closing fallback", old), ("First open from end", strict)):
        print(title)
        summary(results)
        for ledger in results.values():
            assert len(ledger) == 505 and not any(ledger[roll])
            net = np.array([row[2] for row in ledger.values()])
            z = net - net.mean()
            s = z @ z + 2 * fsum((1 - i/5) * (z[i:] @ z[:-i]) for i in range(1, 5))
            assert abs(nw(net) - net.sum()/sqrt(s)) < 1e-12
    first = list(strict["band"].values())[:4]
    assert [(row[0], round(row[1], 6)) for row in first] == [
        (2, .002913), (2, .014178), (4, .001038), (0, 0.)]
    for results, expected in (
        (old, [(1160, -.0227255798, -.0807255798), (774, .0716523818, .0329523818)]),
        (strict, [(1160, -.0226888279, -.0806888279), (774, .0709111307, .0322111307)]),
    ):
        for mode, totals in zip(MODES[:2], expected, strict=True):
            actual = np.array(list(results[mode].values()))[:, :3].sum(0)
            np.testing.assert_allclose(actual, totals, atol=6e-11, rtol=0)
    # Reconcile the cash ledger separately by mark-to-market intervals.
    for (mode, day), trades in orders.items():
        rows = days[day]
        opening = int(rows[minutes(rows).searchsorted(START), 1])
        pnl = sum(s * (b-a) for (s, a), (_, b) in zip(trades, trades[1:]))
        units = sum(abs(a-b) for (a, _), (b, _) in zip([(0, 0)] + trades, trades))
        assert strict[mode][day][:2] == (units, pnl/opening)
        assert trades[:-1] == legacy_orders[mode, day][:-1]
        assert len(trades) == (1 if day == roll else 7 if calendar[day] == EARLY else 13)
    # One entry, one reversal, one liquidation. Four units of turnover.
    result = book(40000, [(1, 40010), (-1, 40020), (0, 40000)])
    np.testing.assert_allclose(result, [4, .00075, .00055, .00045, .00025, .0005])
    june, sept = "2016-06-07", "2016-09-22"
    for m in MODES:
        changed = [d for d in calendar if old[m].get(d) != strict[m].get(d)]
        assert changed == ([june, sept] if m == "opposite" else [june])
        print(m, "changed", changed)
    for d, before, after in ((june, 53880, 53878), (sept, 48899, 48937)):
        r = days[d]
        t = minutes(r)
        assert FULL not in t and FULL+1 in t
        assert session(r, FULL, False)[-2:] == (before, after)
        assert session(r, FULL, True)[-1] == before
        # A hole at 15:59 as well must not turn a full day into an early close.
        clipped = r[t != FULL-1]
        assert session(clipped, FULL, False)[-1] == after
        assert max(minutes(clipped)[minutes(clipped) <= FULL]) == FULL-2
        try:
            session(r[t < FULL], FULL, False)
        except ValueError as exc:
            assert str(exc) == "no open after close"
        else:
            raise AssertionError("retroactive exit")
    assert orders["band", june][-2][0] == -1
    # Remove a scheduled fill bar after a live decision. The signal cannot
    # change, but its execution must move to the next available open.
    r = days[june]
    t = minutes(r)
    signal = 780
    assert all(m in t for m in (signal, signal+1, signal+2))
    cut = r[t != signal+1]
    _, shifted = run({**days, june: cut}, calendar, {roll})
    original = orders["band", june]
    delayed = shifted["band", june]
    assert delayed[:6] == original[:6]
    assert delayed[6][0] == original[6][0] == -1
    assert delayed[6][1] == int(r[t == signal+2, 1][0]) != original[6][1]
    assert shifted["instant", june][:7] == orders["instant", june][:7]
    print("All checks passed")


if __name__ == "__main__":
    check()
