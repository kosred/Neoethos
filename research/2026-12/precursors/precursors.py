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
WIN, LOSS, TIME = 0, 1, 2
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
    The stop comes first in a shared minute. After a gap the first open fills, however far beyond the stop."""
    o, h, l, c = leave
    at = np.searchsorted(minute, t)
    real = (at < len(minute)) & (minute[np.minimum(at, len(minute) - 1)] == t)
    pips, how = np.full(len(t), np.nan), np.full(len(t), -1)
    tie, gap, done = np.zeros(len(t), bool), np.zeros(len(t), bool), np.full(len(t), -1)
    live, base = np.flatnonzero(real), enter[np.minimum(at, len(minute) - 1)]
    for n in range(HOLD + 1):
        if not len(live):
            break
        b = at[live] + n
        gone = b >= len(minute)
        live, b = live[~gone], b[~gone]
        late = minute[b] >= end[live]
        x, y = live[late], b[late]
        whole = minute[y - 1] == end[x] - 1
        pips[x] = side * (np.where(whole, c[y - 1], o[y]) - base[x]) / PIP
        how[x], done[x] = TIME, np.where(whole, end[x], minute[y])
        gap[x] |= ~whole
        live, b = live[~late], b[~late]
        price = lambda v: side * (v[b] - base[live]) / PIP
        first, best, worst = price(o), price(h if side > 0 else l), price(l if side > 0 else h)
        skipped = (n > 0) & (minute[b] != minute[np.maximum(b - 1, 0)] + 1)
        gap[live] |= skipped
        up, down = np.round(best, 2) >= GOAL, np.round(worst, 2) <= -STOP
        jump = (n > 0) & ((np.round(first, 2) >= GOAL) | (np.round(first, 2) <= -STOP))
        result = np.where(jump, np.minimum(first, GOAL), np.where(down, -STOP, np.where(up, GOAL, np.nan)))
        over = np.isfinite(result)
        x = live[over]
        pips[x], how[x], done[x] = result[over], np.where(result[over] > 0, WIN, LOSS), minute[b[over]] + 1
        tie[x] = (up & down & ~jump)[over]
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
            keep[i], free = True, done[i]
    return keep


def money(name, net, day, days, half):
    daily = pd.Series(net).groupby(day).sum().reindex(days, fill_value=0.0)
    a, b, t = daily[daily.index < half].mean(), daily[daily.index >= half].mean(), tstat(daily.to_numpy())
    ok = net.mean() > 0 and t >= 2.5 and a > 0 and b > 0
    print(f"  {name}: {len(net)} trades, net {net.mean():+.2f} pips each, {daily.mean():+.2f} a day (t {t:+.2f}), halves {a:+.2f} {b:+.2f} -> {'PASS' if ok else 'FAIL'}")
    return ok


def study(m, quotes=None):
    minute = m[0]
    t, end, day, clock = starts("2012-01-02", "2024-12-31")
    even, odd = features(m, t, day, clock)
    sides = {s: outcomes(minute, m[1], m[1:], t, end, s) for s in (1, -1)}
    long, short = sides[1][0], sides[-1][0]
    ready = np.isfinite(odd).all(1)
    priced = np.isfinite(long) & np.isfinite(short)
    use, before = ready & priced, day < REPLAY
    print(f"{len(t)} scheduled starts, {np.sum(~ready)} without history, {np.sum(ready & ~priced)} without an entry or exit price")
    beta, scale = fit(even[use & before], odd[use & before], long[use & before], short[use & before])
    score = np.full(len(t), np.nan)
    score[ready] = design(even[ready], odd[ready], scale)[0] @ beta
    bar = np.quantile(np.abs(score[use & before]), 0.9)
    names = [f"{kind}_{w}" for w in WINDOWS for kind in ("move", "place")] + ["score"]
    passed = []
    for label, part in (("development 2012-2019 (fitted here, not evidence)", before), ("replay 2020-2024", ~before)):
        print(f"== {label}")
        events = use & part & ((sides[1][1] == WIN) | (sides[-1][1] == WIN))
        seen, p = flips(day[events], sides[1][1][events] == WIN, np.column_stack([odd, score])[events])
        print("  up against down, each input with its chance over all of them: " + ", ".join(f"{n} {s:.1f} ({q:.3f})" for n, s, q in zip(names, seen, p)))
        chosen = ready & part & (np.abs(score) > bar)
        side = np.sign(score)
        pick = lambda i: np.where(side > 0, sides[1][i], sides[-1][i])
        pips, how, tie, gap, done = (pick(i) for i in range(5))
        other = np.where(side > 0, sides[-1][1], sides[1][1])
        lost = chosen & ~priced
        chosen &= priced
        event = chosen & ((how == WIN) | (other == WIN))
        q, a = event.sum() / chosen.sum(), np.mean(how[event] == WIN)
        rest = pips[chosen & ~event].mean()
        print(
            f"  chosen {chosen.sum()} of {np.sum(use & part)} ({lost.sum()} more had no price): moves {q:.1%} against {np.sum(events) / np.sum(use & part):.1%} of all starts, right side {a:.1%}, "
            f"needed {((1 - (1 - q) * rest) / q + STOP) / (GOAL + STOP):.1%}, outside moves {rest:+.2f} | shared minute {tie[chosen].sum()}, through a gap {gap[chosen].sum()}"
        )
        days = pd.DatetimeIndex(np.unique(day[part]))
        half = HALF if label.startswith("replay") else "2016-01-01"
        flat = one_at_a_time(t, done, chosen)
        money("all chosen starts, 1 pip", pips[chosen] - 1, day[chosen], days, half)
        ok = money("one position at a time, 1 pip", pips[flat] - 1, day[flat], days, half)
        adverse = np.where(gap, np.minimum(pips, -STOP), pips)
        money("the same, every gap a stop", adverse[flat] - 1, day[flat], days, half)
        if quotes is not None and label.startswith("replay"):
            passed.append(ok)
            real = {s: outcomes(quotes["minute"], quotes["ask" if s > 0 else "bid"][0], quotes["bid" if s > 0 else "ask"], t, end, s) for s in (1, -1)}
            pips, done = (np.where(side > 0, real[1][i], real[-1][i]) for i in (0, 4))
            inside = chosen & (day >= "2020-04-01")
            print(f"  real bid and ask from 4/2020: {np.sum(inside & ~np.isfinite(pips))} chosen starts without a quote")
            flat = one_at_a_time(t, done, inside & np.isfinite(pips))
            passed.append(money("one position at a time, bid and ask + 0.65", pips[flat] - 0.65, day[flat], days[days >= "2020-04-01"], half))
    if passed:
        print("this feed:", "PASS" if all(passed) else "FAIL")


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
    # A slow reading of single trades, gaps included.
    rng = np.random.default_rng(5)
    keep = np.ones(len(minute), bool)
    for a in rng.choice(len(minute), 60_000):
        keep[a : a + rng.integers(1, 9)] = False
    g = tuple(v[keep] for v in m)
    row = {int(k): i for i, k in enumerate(g[0])}
    pick = rng.choice(len(t), 4000, replace=False)
    seen = set()
    for side in (1, -1):
        fast = [v[pick] for v in outcomes(g[0], g[1], g[1:], t, end, side)]
        for n, i in enumerate(pick):
            j = row.get(int(t[i]))
            if j is None:
                assert np.isnan(fast[0][n])
                continue
            base, hole, answer, b = g[1][j], False, None, j
            while answer is None:
                if g[0][b] >= end[i]:
                    whole = g[0][b - 1] == end[i] - 1
                    answer, hole = (side * ((g[4][b - 1] if whole else g[1][b]) - base) / PIP, TIME, False), hole or not whole
                    break
                p = [round(side * (g[q][b] - base) / PIP, 2) for q in (1, 2, 3)]
                first, best, worst = p[0], max(p[1:]), min(p[1:])
                hole = hole or (b > j and g[0][b] != g[0][b - 1] + 1)
                if b > j and (first >= GOAL or first <= -STOP):
                    answer = (min(first, GOAL), WIN if first > 0 else LOSS, False)
                elif worst <= -STOP:
                    answer = (-STOP, LOSS, best >= GOAL)
                elif best >= GOAL:
                    answer = (GOAL, WIN, False)
                b += 1
            assert abs(answer[0] - fast[0][n]) < 0.011 and answer[1:] == (fast[1][n], fast[2][n]) and hole == fast[3][n], (i, answer, [v[n] for v in fast])
            seen.add((answer[1], hole))
    assert len(seen) == 6, seen
    print("parity, 8,000 trades against a slow reading with gaps: same")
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
