"""Do the Nasdaq future and the CFD on the same index tell the band rule the same thing? See PREREG_feed.md.

python3 feed.py test                                        invented prices only
python3 feed.py copies                                      how far apart honest feeds are, invented prices only
python3 feed.py run <NQ folder> <CFD folder> <out folder>   the frozen comparison, once

It asks whether two feeds agree. It says nothing about whether the rule earns money, and shows no total result of the CFD.
"""
import sys
import tempfile
from hashlib import sha256
from pathlib import Path
import numpy as np
import pandas as pd
import band as B
from band import FULL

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


def trusted(table, end, live, outside):
    """What each number of the rule rests on, for one feed. A price counts when its bar is from one of the two minutes before
    the check, a fill when it comes at most one minute late. Returns, for each check: its own inputs are there, its move is
    there, its side is known, its fill is there. And for each day: the exit is there.

    A bad price reaches further than its own check: it enters the usual move of the next 14 sessions at that time of day, and
    a side that is only carried on rests on the checks before it."""
    there = ~np.isnan(table[3])
    rows, minutes = np.arange(len(end)), np.arange(B.WIDTH)
    age = minutes - np.maximum.accumulate(np.where(there, minutes, -99), axis=1)  # 0: a bar in this very minute
    wait = np.minimum.accumulate(np.where(there, minutes, 999)[:, ::-1], axis=1)[:, ::-1] - minutes
    opened, closed = wait[:, 0] < OLD, age[rows, end - 1] < OLD
    price, fill = age[:, B.CHECKS - 1] < OLD, wait[:, B.CHECKS + 1] < OLD
    move = price & opened[:, None]
    before = np.r_[False, closed[:-1]][:, None]
    usual = np.zeros_like(move)
    for k in range(move.shape[1]):  # the same 14 sessions that band.plan takes
        at = np.flatnonzero(live[:, k])
        usual[at, k] = pd.Series(move[at, k].astype(float)).rolling(B.DAYS).sum().shift(1).to_numpy() == B.DAYS
    band = move & before & usual
    side = band.copy()
    for k in range(1, side.shape[1]):
        side[:, k] = band[:, k] & (outside[:, k] | side[:, k - 1])
    return {"own": move & before & fill, "move": move, "side": side, "fill": fill, "exit": wait[rows, end] < OLD}


def compare(future, cfd, end, days, skip):
    """The two tables of prices, session by session, under the opposite band rule and one minute of delay."""
    plans = [B.plan(days, x, end, skip, average=False) for x in (future, cfd)]
    plays = [B.play(days, x, end, skip, average=False) for x in (future, cfd)]
    live, counted = plans[0][2], ~plans[0][4]
    asked = live & counted[:, None]
    rests = [trusted(x, end, live, p[3]) for x, p in zip((future, cfd), plans)]
    both = lambda name: rests[0][name] & rests[1][name]
    own, sides = asked & both("own"), asked & both("side")
    whole = counted & both("exit") & (~live | (both("side") & both("fill"))).all(1)
    gap = np.abs(plans[0][0] - plans[1][0]) * 1e4
    moves = gap[asked & both("move")]
    equal = plans[0][1] == plans[1][1]
    active = sides & ((plans[0][1] != 0) | (plans[1][1] != 0))
    x, y = plays[0].gross, plays[1].gross
    a, b = x[whole].to_numpy(), y[whole].to_numpy()
    moving = len(a) > 1 and a.std() > 0 and b.std() > 0
    calm = whole & (equal | ~live).all(1)  # usable days on which both feeds took the same sides at every check
    year = lambda use: (y - x)[use].groupby(days.year[use]).mean() * YEAR * 100
    n, ask, act = int(sides.sum()), int(asked.sum()), int(active.sum())
    lost, carried = ask - int(own.sum()), int((own & ~sides).sum())
    out = {
        "median move gap, bp": (np.median(moves), "at most 2", np.median(moves) <= 2),
        "99% move gap, bp": (np.quantile(moves, 0.99), "at most 10", np.quantile(moves, 0.99) <= 10),
        "same side, all checks": ((equal & sides).sum() / n, "at least 0.97", 100 * int((equal & sides).sum()) >= 97 * n),
        "same side, either active": ((equal & active).sum() / max(act, 1), "at least 0.95", act > 0 and 100 * int((equal & active).sum()) >= 95 * act),
        "daily correlation": (np.corrcoef(a, b)[0, 1] if moving else 0.0, "at least 0.98", moving and np.corrcoef(a, b)[0, 1] >= 0.98),
        "slope of the CFD's days on the future's": (np.cov(a, b)[0, 1] / a.var(ddof=1) if moving else 0.0, "0.95 to 1.05", moving and 0.95 <= np.cov(a, b)[0, 1] / a.var(ddof=1) <= 1.05),
        "yearly mean, whole period, points": (abs((b - a).mean() * YEAR * 100), "at most 1", abs((b - a).mean() * YEAR * 100) <= 1),
        "worst year, days with equal sides, points": (year(calm).abs().max(), "at most 1", year(calm).abs().max() <= 1),
        "checks with a missing input of their own": (lost / ask, "at most 0.005", 200 * lost <= ask),
        "checks resting on an older missing one": (carried / ask, "at most 0.05", 20 * carried <= ask),
    }
    for k, (value, limit, ok) in out.items():
        print(f"  {k:43s} {value:9.4f}  {limit:14s} {'ok' if ok else 'NOT OK'}")
    print(f"  shown only: {counted.sum()} sessions, {whole.sum()} usable, {calm.sum()} of them with equal sides; {ask} checks, {n} with both sides known, {act} active, {int((equal & active).sum())} of those equal")
    for name, rest, play in zip(("future", "CFD"), rests, plays):
        print(f"  shown only, {name}: units changed {int(play.units[counted].sum())}, checks without own input {int((asked & ~rest['own']).sum())}, without a known side {int((asked & rest['own'] & ~rest['side']).sum())} more, days without an exit {int((counted & ~rest['exit']).sum())}")
    print("  shown only, difference by year on all usable days, points:", year(whole).round(2).to_dict())
    good = all(ok for _, _, ok in out.values())
    print("FEEDS AGREE" if good else "FEEDS DO NOT AGREE")
    listed = counted | np.isin(days, skip)
    daily = pd.DataFrame({"future": x, "cfd": y, "future_units": plays[0].units, "cfd_units": plays[1].units, "usable": whole, "equal_sides": calm})[listed]
    d, k = np.nonzero(asked)
    checks = pd.DataFrame({"session": days[d].strftime("%Y-%m-%d"), "minute": B.OPEN + B.CHECKS[k], "future_side": plans[0][1][d, k], "cfd_side": plans[1][1][d, k], "move_gap_bp": np.where(both("move")[d, k], gap[d, k], np.nan).round(3)})
    for name, rest in zip(("future", "cfd"), rests):
        for part in ("own", "move", "side", "fill"):
            checks[f"{name}_{part}"] = rest[part][d, k].astype(int)
    return good, daily, checks, {k: v for k, (v, _, _) in out.items()}, rests


def verify_reference(again, rows, expected=2501):
    """The replay against the frozen rows, by date and order first. After Ariadne's feed_guard.py at 303e5f6c."""
    kept = rows.copy()
    kept.index = pd.to_datetime(kept.index, format="%Y-%m-%d", errors="raise")
    if len(kept) != expected or len(again) != expected or not kept.index.is_unique or not kept.index.is_monotonic_increasing or not np.array_equal(again.index.to_numpy().astype("datetime64[D]"), kept.index.to_numpy().astype("datetime64[D]")):
        raise ValueError("reference dates or order")
    pairs = [(again[k].to_numpy(float), kept[k].to_numpy(float)) for k in ("gross", "units")]
    if not all(np.isfinite(v).all() for pair in pairs for v in pair):
        raise ValueError("a number is missing in the reference or the replay")
    if not np.allclose(*pairs[0], atol=1e-12, rtol=0) or not np.array_equal(*pairs[1]):
        raise ValueError("the replay differs from the frozen rows")


def report(nq_bars, cfd_bars, days, end, left, frozen, out, expected=2501):
    days, future, end = B.sessions(nq_bars, days, end)
    seen, cfd, _ = B.sessions(cfd_bars, days, end)
    if not seen.equals(days):
        raise ValueError(f"the CFD has no bars on {sorted(set(days) - set(seen))}")
    again = B.play(days, future, end, left, average=False)
    verify_reference(again[~again.idle | np.isin(again.index, left)], pd.read_csv(frozen, header=[0, 1], index_col=0)["opposite band only, 1 minute"], expected)
    print(f"the future gives back its {expected:,} frozen rows")
    good, daily, checks, _, _ = compare(future, cfd, end, days, left)
    daily.to_csv(Path(out) / "feed_daily.csv")
    checks.to_csv(Path(out) / "feed_checks.csv", index=False)
    return good


def another_quote(future, days, rng, level=0.992, noise=0.4, holes=0.0002):
    """The same market quoted by somebody else: another level that drifts slowly, noise of `noise` points on about 10,000 in each
    of the four prices, steps of 0.1, a few missing minutes, no contract jump."""
    slow = level * (1 + np.cumsum(rng.normal(0, 2e-6, (len(days), 1)), 0))
    x = future.copy()
    x[:4] = np.round((x[:4] * slow + rng.normal(0, noise, x.shape[1:])) * 10) / 10
    x[1], x[2] = np.fmax(x[1], np.fmax(x[0], x[3])), np.fmin(x[2], np.fmin(x[0], x[3]))
    x[:, rng.random(x.shape[1:]) < holes] = np.nan
    return x


def without_holes(x):
    """The invented future has far more missing minutes than the limit allows."""
    x, flat = x.copy(), pd.DataFrame(x[3]).ffill(axis=1).bfill(axis=1).to_numpy()
    for k in range(5):
        x[k] = np.where(np.isnan(x[k]), flat if k < 4 else 1, x[k])
    return x


def copies(rounds=60):
    """How far apart are honest feeds? Copies of one invented market, two years each."""
    bars, all_days, planned, shut = B.invented(1)
    days, future, end = B.sessions(bars, planned, shut)
    future, rng, table = without_holes(future), np.random.default_rng(3), []
    x = B.play(days, future, end, [all_days[200]], average=False)
    side = B.plan(days, future, end, [all_days[200]], average=False)[1]
    use = ~x.idle.to_numpy()
    for _ in range(rounds):
        quote = another_quote(future, days, rng, holes=0)
        y = B.play(days, quote, end, [all_days[200]], average=False)
        equal = (B.plan(days, quote, end, [all_days[200]], average=False)[1] == side).all(1)
        for keep, name in ((use, "all days"), (use & equal, "equal sides")):
            gap = (y.gross - x.gross)[keep]
            table += [(name, abs(v)) for v in gap.groupby(gap.index.year).mean() * YEAR * 100]
        table.append(("correlation", np.corrcoef(x.gross[use], y.gross[use])[0, 1]))
    table = pd.DataFrame(table, columns=["what", "value"])
    for name, v in table.groupby("what").value:
        print(f"{name:12s} n {len(v)}, least {v.min():.4f}, middle {v.median():.4f}, 95% {v.quantile(.95):.4f}, most {v.max():.4f}, above 1: {(v > 1).sum()}, above 3: {(v > 3).sum()}")


def test():
    bars, all_days, planned, shut = B.invented(1)
    skip = [all_days[200]]
    days, table, end = B.sessions(bars, planned, shut)
    rng, future = np.random.default_rng(8), without_holes(table)
    copy = lambda: another_quote(future, days, rng)
    print("#### the same market, another quote")
    good, daily, _, _, _ = compare(future, copy(), end, days, skip)
    assert good and len(daily) == len(days) - 14
    faults = {"five minutes late": np.roll(copy(), 5, axis=2)}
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
        assert not compare(future, x, end, days, skip)[0], name

    # What a missing minute spoils, by hand on day 50. The checks: 10:00 is 0, 10:30 is 1, 11:00 is 2.
    def spoiled(lost, day=50):
        x = future.copy()
        x[:, day, lost] = np.nan
        plan = B.plan(days, x, end, skip, average=False)
        found = trusted(x, end, plan[2], plan[3])
        return {k: v if k == "exit" else v | ~plan[2] for k, v in found.items()}, plan  # checks that a half day does not have are fine

    clean, _ = spoiled([])
    assert all(clean[k][20:].all() for k in ("own", "move", "side", "fill", "exit"))
    k = 90
    for lost, part, wanted in (([k - 1], "move", True), ([k - 1, k - 2], "move", False), ([k + 1], "fill", True), ([k + 1, k + 2], "fill", False)):
        found, _ = spoiled(lost)
        assert found[part][50, 2] == wanted and found[part][50, [0, 1, 3, 4]].all(), lost
        assert found["side"][50, 2] or part == "move"  # a late fill does not touch the side
    # The stale cross: no price at 10:00. The side at 10:30 is known only if the price is outside the band at 10:30 itself.
    for day in range(40, 80):
        found, plan = spoiled([28, 29], day)
        known = False
        for c in range(1, 12):
            known = plan[3][day, c] or known
            assert found["side"][day, c] == (known and plan[2][day, c]) or not plan[2][day, c], (day, c)
        assert not found["side"][day, 0]
        later = found["side"][day + 1 : day + 15, 0]
        assert not later.any() and found["side"][day + 15, 0]  # its move is one of the next 14
    found, _ = spoiled([FULL - 1, FULL - 2])
    assert not found["own"][51].any() and not found["side"][51].any() and found["own"][50].all()  # a lost close spoils the next day
    found, _ = spoiled([0, 1])
    assert not found["move"][50].any() and not found["side"][51:65].any() and found["side"][65].all()
    found, _ = spoiled([FULL, FULL + 1])
    assert not found["exit"][50] and found["side"][50:].all()

    # The whole run with files, on invented prices: write the frozen rows, read them back, refuse every damage.
    def flat(x):
        d, m = np.nonzero(~np.isnan(x[3]))
        stamp = pd.DatetimeIndex(days[d] + pd.to_timedelta(m + B.OPEN, unit="min")).tz_localize("America/New_York").tz_convert("UTC").tz_localize(None)
        return pd.DataFrame({"timestamp": stamp, **{name: x[k, d, m] for k, name in enumerate(("open", "high", "low", "close", "volume"))}})

    folder = Path(tempfile.mkdtemp())
    rows = B.play(days, future, end, skip, average=False)
    rows = rows[~rows.idle | np.isin(rows.index, skip)]
    pd.concat({"opposite band only, 1 minute": rows}, axis=1).to_csv(folder / "daily.csv")
    nq, cfd = flat(future), flat(copy())
    whole = lambda frozen=folder / "daily.csv", quotes=cfd: report(nq, quotes, planned, shut, skip, frozen, folder, len(rows))
    print("#### with files")
    assert whole()
    daily, checks = pd.read_csv(folder / "feed_daily.csv", index_col=0), pd.read_csv(folder / "feed_checks.csv")
    assert np.allclose(daily.future, rows.gross) and (daily.future_units == rows.units.to_numpy()).all()
    known = (checks.future_side == checks.cfd_side)[(checks.future_own + checks.cfd_own + checks.future_side.abs()) > 1]
    assert len(checks) == 6036 and known.mean() > 0.97 and checks.move_gap_bp.notna().mean() > 0.99
    text = (folder / "daily.csv").read_text().split("\n")
    damage = {"a row lost": text[:5] + text[6:], "two rows changed round": text[:5] + [text[6], text[5]] + text[7:], "a number changed": text[:5] + [text[5].replace(",2.0,", ",4.0,").replace(",0.0,", ",0.1,")] + text[6:]}
    for name, lines in damage.items():
        (folder / "bad.csv").write_text("\n".join(lines))
        try:
            whole(folder / "bad.csv")
        except ValueError as error:
            print(f"  refused, {name}: {error}")
        else:
            raise AssertionError(name)
    try:
        whole(quotes=cfd[cfd.timestamp.dt.normalize() != days[100]])
    except ValueError as error:
        print(f"  refused, a CFD day lost: {error}")
    else:
        raise AssertionError("a lost day was accepted")
    print("a good copy passes, six faults do not, stale prices are followed, damaged files are refused: as they should be")


if __name__ == "__main__":
    if sys.argv[1] == "test":
        test()
    elif sys.argv[1] == "copies":
        copies()
    else:
        left = pd.to_datetime(pd.read_csv(B.HERE / "left_out.csv").session).to_numpy()
        report(B.load(sys.argv[2]), load_cfd(sys.argv[3]), *B.calendar(), left, B.HERE / "daily.csv", sys.argv[4])
