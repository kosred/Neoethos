"""One proposed INFORE 2019 rejection test, #62. Offline, no data loading.

Hypothesis: after an ES shock, gradual unwinding or rebuilding of yen-funded
risk positions leaves a same-sign USDJPY response after a full minute.
Require metadata confirming the specified instruments, synchronized clocks,
tick sequence and genuine two-sided quotes before any price inspection.
No substitutes, bar-only fallback, fitted offsets or symbol search.
spring, INFORE v1 (CC BY 4.0), https://doi.org/10.5281/zenodo.3886895
Only the metadata was checked. This file contains synthetic tests only.

Input per instrument is ordered (UTC availability time, bid, ask). A row
must represent a fresh update to both sides, not a forward-filled snapshot.
Reject ambiguous clocks, missing updates to either side or unordered ties
in the adapter. Quotes are price proxies, not evidence of executable fills.
Use one predeclared common full-session calendar. Keep all dates including
flat days. Log every exclusion. Missing exit invalidates the run.

Fix a common full-session calendar BEFORE prices,
including only 2019 full US equity sessions with ES and spot FX open.
Direction = sign of the last closed ES minute, absolute return >= 10 bp.
No overnight carry or overlap. Control = USDJPY own last-minute sign at
identical events, flat for an unchanged FX mid. Preserve the existing daily
NW4 t >= 3.1 and positive halves screen on net. Also reject a nonpositive
aggregate paired improvement. One year can reject only. No tuning or retry.
Inspect missing counts by side and month before interpreting the screen.
Archive names and access to valid bid/ask data remain unconfirmed.
"""
from bisect import bisect_left, bisect_right
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal as D
from zoneinfo import ZoneInfo

NY = ZoneInfo("America/New_York")
UTC = timezone.utc
SECOND = timedelta(seconds=1)
MIN = timedelta(minutes=1)
PIP = D("0.01")
BASE = D("1.10")
ROLLS = tuple(date(2019, m, d) for m, d in ((3, 11), (6, 17), (9, 16), (12, 16)))
SYMBOLS = ("ESH19", "ESM19", "ESU19", "ESZ19", "ESH20")


def grid(day):
    if day.year != 2019 or day.weekday() > 4:
        raise ValueError("2019 weekdays only")
    start = datetime(day.year, day.month, day.day, 10, tzinfo=NY)
    return [(start + i * 30 * MIN).astimezone(UTC) for i in range(12)]


def contract(day):
    return SYMBOLS[bisect_right(ROLLS, day)]


class Tape:
    def __init__(self, symbol, rows):
        self.symbol = symbol
        self.times, self.quotes = [], []
        for t, bid, ask in rows:
            if t.utcoffset() != timedelta(0) or t.year != 2019:
                raise ValueError("require UTC in 2019")
            if self.times and t <= self.times[-1]:
                raise ValueError("require strict chronological order")
            self.times.append(t)
            self.quotes.append((D(str(bid)), D(str(ask))))

    def before(self, boundary):
        # Left-closed, right-open. Never search behind a bad last quote.
        i = bisect_left(self.times, boundary) - 1
        if i < 0 or boundary - self.times[i] > SECOND:
            return None
        b, a = self.quotes[i]
        if not (b.is_finite() and a.is_finite() and 0 < b < a):
            return None
        return (a + b) / 2, (a - b) / 2


def sign(x):
    return int(x > 0) - int(x < 0)


def event(t, es, fx):
    day = t.astimezone(NY).date()
    if t not in grid(day) or es.symbol != contract(day) or fx.symbol != "USDJPY":
        raise ValueError("off grid or wrong instrument")
    e0, e1 = es.before(t - MIN), es.before(t)
    f0, f1 = fx.before(t - MIN), fx.before(t)
    if None in (e0, e1, f0, f1):
        return "missing_signal", None
    diff = e1[0] - e0[0]
    if abs(diff) * 10000 < 10 * e0[0]:
        return "below_10bp", None
    side, own = sign(diff), sign(f1[0] - f0[0])
    entry = fx.before(t + MIN)
    if entry is None:
        return "missing_entry", None
    exit_quote = fx.before(t + 16 * MIN)
    if exit_quote is None:
        raise ValueError("unresolved exit, invalidate run, do not censor trade")
    move = (exit_quote[0] - entry[0]) / PIP
    crossing = (entry[1] + exit_quote[1]) / PIP
    # 0.20 pip additional friction is a scenario assumption, not a broker quote.
    cost = max(BASE, crossing + D("0.20"))
    return "scored", (side, side * move, cost, side * move - cost,
                      own * move - abs(own) * cost)


def replay(days, futures, fx):
    """Daily net pips, incremental net vs own momentum, event audit."""
    if not days or list(days) != sorted(set(days)):
        raise ValueError("supply the ordered, unique common session dates")
    daily, audit = [], []
    for day in days:
        total = own = D(0)
        for t in grid(day):
            status, result = event(t, futures[contract(day)], fx)
            audit.append((t, status, result))
            if result is not None:
                total += result[3]
                own += result[4]
        daily.append((day, total, total - own))
    return daily, audit


def tests():
    day = date(2019, 3, 11)
    t = grid(day)[0]
    assert t.hour == 14 and grid(date(2019, 3, 8))[0].hour == 15
    assert contract(date(2019, 3, 8)) == "ESH19" and contract(day) == "ESM19"
    assert grid(date(2019, 11, 4))[0].hour == 15
    assert contract(date(2019, 12, 16)) == "ESH20"
    us = timedelta(microseconds=1)
    def leader(mid):
        return Tape("ESM19", [(t - MIN - SECOND, 2499.75, 2500.25),
                              (t - us, mid - .25, mid + .25),
                              (t, 2400, 2401)])
    es = leader(2502.5)
    quotes = [(t - MIN - SECOND, 110, 110.01), (t - us, 109.99, 110),
              (t + MIN - us, 110, 110.01), (t + MIN, 115, 116),
              (t + 16 * MIN - us, 110.03, 110.04)]
    fx = Tape("USDJPY", quotes)
    assert event(t, es, fx)[1] == (1, 3, D("1.20"), D("1.80"), D("-4.20"))
    narrow = Tape("USDJPY", quotes[:2] + [(t + MIN - us, 110, 110.002),
                                          (t + 16 * MIN - us, 110.03, 110.032)])
    assert event(t, es, narrow)[1][2:4] == (BASE, D("1.90"))
    assert event(t, leader(2497.5), fx)[1][3] == D("-4.20")
    assert event(t, leader(2502), fx)[0] == "below_10bp"
    assert event(t, es, Tape("USDJPY", quotes[1:]))[0] == "missing_signal"
    stale = (t + MIN - SECOND - us, 110, 110.01)
    bad = (t + MIN - us, 112, 111)
    for replacement in ([stale], [(t + MIN - SECOND, 110, 110.01), bad]):
        x = Tape("USDJPY", quotes[:2] + replacement + quotes[3:])
        assert event(t, es, x)[0] == "missing_entry"
    # Exact-boundary ticks cannot alter an earlier fill or decision.
    changed = Tape("USDJPY", quotes[:3] + [(t + MIN, 90, 91)] + quotes[4:])
    assert event(t, es, changed) == event(t, es, fx)
    for check in (lambda: event(t, es, Tape("USDJPY", quotes[:-1])),
                  lambda: event(t, Tape("ESH19", []), fx),
                  lambda: event(t + MIN, es, fx),
                  lambda: Tape("USDJPY", quotes[::-1]),
                  lambda: Tape("USDJPY", [quotes[0], quotes[0]])):
        try:
            check()
        except ValueError:
            continue
        raise AssertionError("invalid input accepted")
    days = [day, day + timedelta(days=1)]
    daily, audit = replay(days, {"ESM19": es}, fx)
    assert len(audit) == 24 and daily == [(day, D("1.80"), 6), (days[1], 0, 0)]
    print("Synthetic timing, stale quotes, costs, controls and zero days OK")


if __name__ == "__main__":
    tests()
