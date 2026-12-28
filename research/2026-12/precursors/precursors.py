"""What came before the 8-pip moves of EURUSD? See PREREG_precursors.md.

python3 precursors.py test                              synthetic checks only
python3 precursors.py quotes <quotes.npz>               minutes with real bid and ask, 4/2020 to 2024
python3 precursors.py run <m1_EURUSD.npz> [quotes.npz]  the frozen test, once
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE / "library"), str(HERE / "from-scratch")]
from library import tstat

GOAL, STOP, HOLD, PIP = 8.0, 5.0, 60, 1e-4
WINDOWS = (5, 15, 30, 60)
WIN, LOSS, TIME, OPEN, NONE = range(5)  # OPEN: entered and never closed in the data, NONE: no price at the entry
REPLAY, HALF = "2020-01-01", "2022-07-01"


def starts(first, last):
    """Every London quarter from 07:00 to 19:45 on weekdays, and the minute its position must be closed."""
    days = pd.date_range(first, last, freq="B")
    seven = np.array([int((d + pd.Timedelta(hours=7)).tz_localize("Europe/London").timestamp() // 60) for d in days])
    slot = np.arange(52) * 15
    t = (seven[:, None] + slot).ravel()
    clock = np.tile(7 * 60 + slot, len(days))
    return t, np.minimum(t + HOLD, np.repeat(seven + 780, 52)), np.repeat(days, 52), clock


def features(m, t, day, clock):
    """Even and odd inputs from bars that ended at least one minute before the entry. NaN without 61 unbroken bars."""
    minute, o, h, l, c = m
    k = np.searchsorted(minute, t - 2)
    ok = (k >= 60) & (k < len(minute))
    k = np.where(ok, k, 60)
    ok &= (minute[k] == t - 2) & (minute[k - 60] == t - 62)
    step = np.r_[0.0, np.cumsum(np.abs(np.diff(c)))]
    even, odd = [], []
    for w in WINDOWS:
        bars = k[:, None] - np.arange(w)
        top, bottom, last = h[bars].max(1), l[bars].min(1), c[k]
        size = top - bottom
        even += [size / PIP, (step[k] - step[k - w]) / PIP]
        odd += [(last - o[k - w + 1]) / PIP, np.divide(2 * last - top - bottom, size, out=np.zeros(len(t)), where=size > 1e-9)]
    for angle in (2 * np.pi * clock / 1440, 2 * np.pi * day.dayofweek.to_numpy() / 7):
        even += [np.sin(angle), np.cos(angle)]
    even, odd = np.array(even).T, np.array(odd).T
    even[~ok] = odd[~ok] = np.nan
    return even, odd


def outcomes(minute, enter, leave, t, end, side):
    """Pips before costs of a trade opened at `t` at the price `enter`, and closed on the `leave` bars (open, high, low, close).
    The stop comes first in a shared minute. After any missing minute, also across the end, the trade closes at the first
    open: the whole loss, a gain of at most the goal. `done` is the first minute with a free hand again."""
    o, h, l, c = leave
    at = np.searchsorted(minute, t)
    entered = (at < len(minute)) & (minute[np.minimum(at, len(minute) - 1)] == t)
    pips, how = np.full(len(t), np.nan), np.where(entered, OPEN, NONE)
    tie, gap, done = np.zeros(len(t), bool), np.zeros(len(t), bool), np.full(len(t), -1)
    live, base = np.flatnonzero(entered), enter[np.minimum(at, len(minute) - 1)]

    def close(rows, value, when):
        pips[rows], done[rows] = value, when
        how[rows] = np.where(np.round(value, 2) >= GOAL, WIN, np.where(np.round(value, 2) <= -STOP, LOSS, TIME))

    for n in range(HOLD + 1):
        live = live[at[live] + n < len(minute)]
        b = at[live] + n
        price = lambda v: side * (v[b] - base[live]) / PIP
        first = np.minimum(price(o), GOAL)
        skipped = minute[b] != t[live] + n
        # A spread wider than the stop is a loss at the entry itself.
        now = skipped | (np.round(first, 2) <= -STOP) | (np.round(first, 2) >= GOAL)
        close(live[now], first[now], minute[b[now]] + 1)
        gap[live[skipped]] = True
        live, b = live[~now], b[~now]
        best, worst = price(h if side > 0 else l), price(l if side > 0 else h)
        up, down, last = np.round(best, 2) >= GOAL, np.round(worst, 2) <= -STOP, minute[b] == end[live] - 1
        value = np.where(down, -STOP, np.where(up, GOAL, price(c)))
        over = up | down | last
        tie[live[up & down]] = True
        close(live[over], value[over], minute[b[over]] + 1)
        live = live[~over]
    return pips, how, tie, gap, done


def design(even, odd, scale=None):
    """Odd inputs, alone and times every even one: the score of a mirrored price path is exactly the opposite."""
    if scale is None:
        scale = even.mean(0), even.std(0), np.sqrt((odd**2).mean(0))
    e, z = (even - scale[0]) / scale[1], odd / scale[2]
    return np.hstack([z] + [z * e[:, [i]] for i in range(e.shape[1])]), scale


def fit(even, odd, long, short):
    x, scale = design(even, odd)
    y = (long - short) / 2
    return np.linalg.solve(x.T @ x + 0.1 * len(x) * np.eye(x.shape[1]), x.T @ y), scale


def flips(day, up, columns, rounds=2000):
    """Largest up-against-down difference over the columns, against whole days with the two names exchanged at random."""
    sign = np.where(up, 1.0, -1.0)
    code, days = pd.factorize(day)
    parts = np.stack([np.bincount(code, sign * x, len(days)) for x in (columns / np.sqrt((columns**2).mean(0))).T], 1)
    size = np.sqrt((parts**2).sum(0))
    seen = np.abs(parts.sum(0)) / size
    random = np.random.default_rng(1).choice([-1.0, 1.0], (rounds, len(days))) @ parts
    chance = (np.abs(random) / size).max(1)
    return seen, (1 + (chance[:, None] >= seen).sum(0)) / (rounds + 1)


def one_at_a_time(t, done, chosen):
    """The first chosen start while no position is open."""
    keep, free = np.zeros(len(t), bool), -1
    for i in np.flatnonzero(chosen):
        if t[i] >= free:
            # A trade that never closed keeps the hand busy for good.
            keep[i], free = True, done[i] if done[i] >= 0 else np.inf
    return keep


def money(name, net, day, days, half):
    if not np.isfinite(net).all():
        print(f"  {name}: INVALID, {np.sum(~np.isfinite(net))} trades never closed")
        return False
    daily = pd.Series(net).groupby(day).sum().reindex(days, fill_value=0.0)
    a, b, t = daily[daily.index < half].mean(), daily[daily.index >= half].mean(), tstat(daily.to_numpy())
    ok = net.mean() > 0 and t >= 2.5 and a > 0 and b > 0
    print(f"  {name}: {len(net)} trades, net {net.mean():+.2f} pips each, {daily.mean():+.2f} a day (t {t:+.2f}), halves {a:+.2f} {b:+.2f} -> {'PASS' if ok else 'FAIL'}")
    return ok


def taken(sides, side):
    """The outcome of the side we chose, field by field."""
    return [np.where(side > 0, a, b) for a, b in zip(sides[1], sides[-1])]


def study(m, quotes=None):
    t, end, day, clock = starts("2012-01-02", "2024-12-31")
    even, odd = features(m, t, day, clock)
    ready = np.isfinite(odd).all(1)
    before = day < REPLAY
    cut = np.searchsorted(m[0], int(pd.Timestamp(REPLAY).timestamp() // 60))
    # Prices of the replay never close, and so never teach, a trade of the development years.
    halves = {True: [x[:cut] for x in m], False: [x[cut:] for x in m]}
    sides = {}
    for s in (1, -1):
        early, late = (outcomes(halves[k][0], halves[k][1], halves[k][1:], t, end, s) for k in (True, False))
        sides[s] = [np.where(before, a, b) for a, b in zip(early, late)]
    long, short = sides[1], sides[-1]
    use = ready & np.isfinite(long[0]) & np.isfinite(short[0])
    print(f"{len(t)} scheduled starts, {np.sum(~ready)} without history, {np.sum(ready & (long[1] == NONE))} without a price at the entry, {np.sum(ready & (long[1] == OPEN))} never closed")
    learn = use & before
    beta, scale = fit(even[learn], odd[learn], long[0][learn], short[0][learn])
    score = np.full(len(t), np.nan)
    score[ready] = design(even[ready], odd[ready], scale)[0] @ beta
    bar = np.quantile(np.abs(score[learn]), 0.9)
    signal, side = ready & (np.abs(np.nan_to_num(score)) > bar), np.sign(score)
    names = [f"{kind}_{w}" for w in WINDOWS for kind in ("move", "place")] + ["score"]
    for label, part in (("development 2012-2019 (fitted here, not evidence)", before), ("replay 2020-2024", ~before)):
        print(f"== {label}")
        days, half = pd.DatetimeIndex(np.unique(day[part])), "2016-01-01" if part is before else HALF
        events = use & part & ((long[1] == WIN) | (short[1] == WIN))
        seen, p = flips(day[events], long[1][events] == WIN, np.column_stack([odd, score])[events])
        print("  up against down, each input with its chance over all of them: " + ", ".join(f"{n} {x:.1f} ({q:.3f})" for n, x, q in zip(names, seen, p)))
        pips, how, tie, gap, done = taken(sides, side)
        other = np.where(side > 0, short[1], long[1])
        chosen = signal & part & (how != NONE)
        event = chosen & ((how == WIN) | (other == WIN))
        q, right = event.sum() / chosen.sum(), np.mean(how[event] == WIN)
        rest, lost = np.mean(pips[chosen & ~event]), -np.mean(pips[event & (how != WIN)])
        print(
            f"  chosen {np.sum(signal & part)} of {np.sum(ready & part)}, {np.sum(signal & part & (how == NONE))} without a price at the entry: moves {q:.1%} against {events.sum() / np.sum(use & part):.1%} of all starts, right side {right:.1%}, "
            f"needed {(lost + (1 - (1 - q) * rest) / q) / (GOAL + lost):.1%} | wrong side loses {lost:.2f}, outside moves {rest:+.2f} | shared minute {tie[chosen].sum()}, through a gap {gap[chosen].sum()}"
        )
        flat = one_at_a_time(t, done, chosen)
        money("all chosen starts, 1 pip", pips[chosen] - 1, day[chosen], days, half)
        gates = [money("one position at a time, 1 pip", pips[flat] - 1, day[flat], days, half)]
        money("the same, every gap a stop", np.where(gap, np.minimum(pips, -STOP), pips)[flat] - 1, day[flat], days, half)
        if part is before:
            continue
        if quotes is not None:
            real = {s: outcomes(quotes["minute"], quotes["ask" if s > 0 else "bid"][0], quotes["bid" if s > 0 else "ask"], t, end, s) for s in (1, -1)}
            pips, how, tie, gap, done = taken(real, side)
            inside = signal & (day >= "2020-04-01")
            print(f"  real bid and ask from 4/2020: {inside.sum()} signals, {np.sum(inside & (how == NONE))} without a quote at the entry, {np.sum(inside & gap)} closed through a gap")
            flat = one_at_a_time(t, done, inside & (how != NONE))
            gates.append(money("one position at a time, bid and ask + 0.65", pips[flat] - 0.65, day[flat], days[days >= "2020-04-01"], half))
        print("this feed:", "PASS" if all(gates) else "FAIL")


def quotes(target):
    import fix_quotes

    fix_quotes.PAIRS = {"eur_usd": -1}
    parts = []

    def keep(pair, month, sec, bid, ask):
        now = sec >= month.start_time.timestamp()
        minute = (sec[now] // 60).astype(np.int64)
        at = np.flatnonzero(np.r_[True, minute[1:] != minute[:-1]])
        last = np.r_[at[1:], len(minute)] - 1
        bars = lambda x: np.stack([x[at], np.maximum.reduceat(x, at), np.minimum.reduceat(x, at), x[last]])
        parts.append((minute[at], bars(bid[now]), bars(ask[now])))

    fix_quotes.collect("/dev/null", keep)
    minute, bid, ask = (np.concatenate(x, -1) for x in zip(*parts))
    np.savez(target, minute=minute, bid=bid, ask=ask)


def invented(seed, push=0.0):
    """Minutes of a random walk. `push` moves each hour's price on in the direction of the hour before."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(pd.Timestamp("2012-01-01").timestamp() // 60), int(pd.Timestamp("2025-01-01").timestamp() // 60))
    t = t[((t // 1440 + 3) % 7 < 5)]
    step = rng.normal(0, 0.9 * PIP, (len(t), 4))
    if push:
        drift = np.zeros(len(t))
        for a in range(120, len(t), 60):
            drift[a : a + 60] = push * PIP / 60 * np.sign(step[a - 62 : a - 2].sum() + drift[a - 62 : a - 2].sum())
        step[:, 0] += drift
    path = 1.1 + np.cumsum(step.ravel() / 2).reshape(-1, 4)
    o = np.r_[1.1, path[:-1, 3]]
    bars = np.column_stack([o, path])
    return t, o, bars.max(1), bars.min(1), path[:, 3]


def by_hand(g, row, enter, t, end, side):
    if t not in row:
        return np.nan, NONE, False, False, -1
    base = enter[row[t]]
    pips = lambda k, b: round(side * (g[k][b] - base) / PIP, 2)
    named = lambda x: WIN if x >= GOAL else LOSS if x <= -STOP else TIME
    for now in range(t, end + 1):
        if now not in row or now == end:
            b = int(np.searchsorted(g[0], now))
            x = min(pips(1, b), GOAL)
            return x, named(x), False, True, int(g[0][b]) + 1
        b = row[now]
        first, best, worst = min(pips(1, b), GOAL), max(pips(2, b), pips(3, b)), min(pips(2, b), pips(3, b))
        if abs(first) >= STOP and named(first) != TIME:
            return first, named(first), False, False, now + 1
        if worst <= -STOP:
            return -STOP, LOSS, best >= GOAL, False, now + 1
        if best >= GOAL or now == end - 1:
            x = GOAL if best >= GOAL else pips(4, b)
            return x, named(x), False, False, now + 1


def pinned():
    """The gap cases agreed in PR #62, in pips from an entry at 0. Each bar is (minute, open, high, low, close)."""
    calm = lambda *minutes: [(k, 0, 1, -1, 0) for k in minutes]
    cases = {
        "opens at +2 after a gap, then +8 in that bar": (calm(0, 1) + [(5, 2, 9, 1, 8)], 1, 0, (2, TIME, False, True, 6)),
        "opens at +12 after the end": (calm(*range(50)) + [(70, 12, 13, 11, 12)], 1, 0, (8, WIN, False, True, 71)),
        "opens at -9 after a gap": (calm(0, 1) + [(5, -9, 9, -9, 8)], 1, 0, (-9, LOSS, False, True, 6)),
        "opens at -9, held short": (calm(0, 1) + [(5, -9, 9, -9, 8)], -1, 0, (8, WIN, False, True, 6)),
        "last bar with nothing after it": (calm(*range(59)) + [(59, 0, 4, 0, 3)], 1, 0, (3, TIME, False, False, 60)),
        "data stop before the end": (calm(*range(30)), 1, 0, (np.nan, OPEN, False, False, -1)),
        "both levels in one minute": (calm(0) + [(1, 0, 9, -6, 0)], 1, 0, (-5, LOSS, True, False, 2)),
        "a spread of 6 at the entry": (calm(*range(60)), 1, 6, (-6, LOSS, False, False, 1)),
        "no bar at the entry": (calm(1, 2), 1, 0, (np.nan, NONE, False, False, -1)),
    }
    for name, (bars, side, spread, wanted) in cases.items():
        minute, *price = (np.array(x) for x in zip(*bars))
        o, h, l, c = (1.1 + x * PIP for x in price)
        got = tuple(x[0] for x in outcomes(minute, o + side * spread * PIP, (o, h, l, c), np.array([0]), np.array([60]), side))
        assert got[1:] == wanted[1:] and (np.isnan(wanted[0]) and np.isnan(got[0]) or abs(got[0] - wanted[0]) < 1e-6), (name, got, wanted)


def test():
    m = invented(0)
    minute, o, h, l, c = m
    t, end, day, clock = starts("2012-01-02", "2024-12-31")
    even, odd = features(m, t, day, clock)
    top = 2 * o[0]
    even2, odd2 = features((minute, top - o, top - l, top - h, top - c), t, day, clock)
    ok = np.isfinite(odd).all(1)
    assert np.allclose(even[ok], even2[ok], atol=1e-5) and np.allclose(odd[ok], -odd2[ok], atol=1e-5)
    x, scale = design(even[ok], odd[ok])
    assert np.allclose(x, -design(even2[ok], odd2[ok], scale)[0], atol=1e-4)
    pinned()
    # A slow reading of single trades, gaps included, with a spread that is sometimes wider than the stop.
    rng = np.random.default_rng(5)
    keep = np.ones(len(minute), bool)
    for a in rng.choice(len(minute), 60_000):
        keep[a : a + rng.integers(1, 9)] = False
    g = tuple(v[keep] for v in m)
    wide = np.where(rng.random(len(g[0])) < 0.05, 7 * PIP, 0.3 * PIP)
    row = {int(k): i for i, k in enumerate(g[0])}
    pick = rng.choice(len(t), 4000, replace=False)
    seen = set()
    for side in (1, -1):
        enter = g[1] + side * wide
        fast = [v[pick] for v in outcomes(g[0], enter, g[1:], t, end, side)]
        for n, i in enumerate(pick):
            slow = by_hand(g, row, enter, int(t[i]), int(end[i]), side)
            got = tuple(v[n] for v in fast)
            assert slow[1:] == got[1:] and (abs(slow[0] - got[0]) < 0.011 or slow[1] == NONE), (i, slow, got)
            seen.add((slow[1], slow[3]))
    assert seen == {(WIN, False), (WIN, True), (LOSS, False), (LOSS, True), (TIME, False), (TIME, True), (NONE, False)}, seen
    print("parity, pinned cases, 8,000 trades against a slow reading with gaps: same")
    print("#### no pattern")
    study(m)
    print("#### planted: each hour goes on 5 pips in the direction of the last")
    study(invented(0, 5.0))


if __name__ == "__main__":
    if sys.argv[1] == "test":
        test()
    elif sys.argv[1] == "quotes":
        quotes(sys.argv[2])
    else:
        z = np.load(sys.argv[2])
        q = np.load(sys.argv[3]) if len(sys.argv) > 3 else None
        study((z["ms"] // 60_000, z["open"], z["high"], z["low"], z["close"]), {k: q[k] for k in q.files} if q else None)
