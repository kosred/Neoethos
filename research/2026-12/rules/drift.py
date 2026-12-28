"""How long does the price go on after a dip outside the night range? Rule 19703 of count.py and its mirror, PR #62.

python3 drift.py test                                  invented prices only
python3 drift.py run <m1 file ending in 2019> <out>    one feed, once

A start asks for the last close above the night high and below its 5- and 30-minute averages (the mirror: everything turned).
Starts at 07:15 to 16:00 London. Changes run from the open of the start minute to the close 15, 30, 60, 120 and 240 minutes
later and to 20:00, in pips toward the break. No stops, sizes or costs. The first start of a day and side is chosen before
its outcome is looked at. When its open or any of the six closes is missing it is dropped, and no later start replaces it.
Controls: the same dip inside the night range, edges included, and the same dip outside the range of the weekday before.
"""
import sys
import numpy as np
import pandas as pd
import count as C

LAST, ENDS, NAMES = 36, (15, 30, 60, 120, 240), ("15m", "30m", "60m", "120m", "240m", "20:00")


def changes(rows, t, night):
    """Pips from the open at `t` to the six closes, each on its own, and whether a minute is missing on the way to it."""
    base, size = night[0], int(max(rows[-1, 0], night[-1] + 1440)) - night[0] + 2
    kept = rows[rows[:, 0] >= base]
    opened, closed, there = np.full(size, np.nan), np.full(size, np.nan), np.zeros(size + 1, int)
    opened[kept[:, 0] - base], closed[kept[:, 0] - base], there[kept[:, 0] - base + 1] = kept[:, 1], kept[:, 4], 1
    there = np.cumsum(there)
    ends = np.stack([t + h - 1 for h in ENDS] + [np.broadcast_to(night[:, None] + 1199, t.shape)], 2) - base
    return (closed[ends] - opened[t - base][:, :, None]) / 10, there[ends + 1] - there[t - base][:, :, None] < ends - (t - base)[:, :, None] + 1


def old_side(rows, night, t):
    """+1 above and -1 below the night range of the weekday before, 0 inside, and whether that range and the close are known."""
    at = {int(m): k for k, m in enumerate(rows[:, 0])}
    span = np.full((len(night), 2), np.nan)
    first, last = np.searchsorted(rows[:, 0], night), np.searchsorted(rows[:, 0], night + 420)
    for d in np.flatnonzero(last - first >= C.NIGHT):
        span[d] = rows[first[d] : last[d], 2].max(), rows[first[d] : last[d], 3].min()
    span = np.vstack([[[np.nan, np.nan]], span[:-1]])[:, None]
    close = np.array([[rows[at[m], 4] if m in at else np.nan for m in day] for day in (t - 2).tolist()])
    return (close > span[:, :, 0]).astype(int) - (close < span[:, :, 1]), ~np.isnan(close + span[:, :, 0])


def first(side):
    """The first start of each day and side."""
    out = np.zeros_like(side)
    for s in (1, -1):
        hit = side == s
        out += s * (hit & (np.cumsum(hit, axis=1) == 1))
    return out


def ratio(side, far):
    """Starts, mean, and mean over its error by London day, for each of the six ends."""
    use = (side != 0) & ~np.isnan(far[:, :, 0])
    n, moved = use.sum(), np.where(use[:, :, None], side[:, :, None] * np.nan_to_num(far), 0).sum(1)
    mean = moved.sum(0) / max(n, 1)
    error = np.sqrt(((moved - mean * use.sum(1)[:, None]) ** 2).sum(0)) / max(n, 1)
    return n, mean, np.divide(mean, error, out=np.zeros(6), where=error > 0)


def shifted(far, k):
    whole = np.full((-(-len(far) // 5) * 5, *far.shape[1:]), np.nan)
    whole[: len(far)] = far
    return np.roll(whole, 5 * k, 0)[: len(far)]


def prepare(rows):
    days, t, x, missing = C.signs(rows)
    night = C.grid()[1]
    t, x, missing = t[:, :LAST], x[:, :LAST], missing[:, :LAST]
    own, holes = changes(rows, t, night)
    far = np.where(np.isnan(own).any(2, keepdims=True), np.nan, own)  # all six or none
    dip = np.where(x[:, :, 0] == x[:, :, 2], -x[:, :, 0], 0).astype(int)
    old, known = old_side(rows, night, t)
    now, both = x[:, :, 9], known & ~missing[:, :, 9]
    sets = {
        "dip outside the night range": np.where(now == dip, dip, 0),
        "dip inside the night range": np.where((now == 0) & ~missing[:, :, 9], dip, 0),
        "outside, both ranges known": np.where(both & (now == dip), dip, 0),
        "outside the old range, both known": np.where(both & (old == dip), dip, 0),
        "outside the old range only": np.where(both & (old == dip) & (now != dip), dip, 0),
        "outside today's range only": np.where(both & (old != dip) & (now == dip), dip, 0),
    }
    return days, t, own, far, holes, sets


def run(rows, out=None):
    days, t, own, far, holes, sets = prepare(rows)
    y, _, _ = C.labels(rows, t)
    moved = [shifted(far, k) for k in range(8, 411)]
    table = []
    for name, side in sets.items():
        parts = {"first": first(side), "all": side}
        parts |= {f"hourly from {('07:15', '07:30', '07:45', '08:00')[k]}": np.where(np.arange(LAST) % 4 == k, side, 0) for k in range(4)}
        for part, s in parts.items():
            n, mean, z = ratio(s, far)
            luck = np.array([ratio(s, f)[2].max() for f in moved])
            took = (s != 0) & ~np.isnan(far[:, :, 0])
            labels = [int(np.sum((s != 0) & (y == v * s) & (y != 9))) if v else int(np.sum((s != 0) & (y == 0))) for v in (1, -1, 0)]
            halves = [ratio(np.where(s == v, s, 0), far)[1] for v in (1, -1)]
            years = [ratio(s * (days.year == v)[:, None], far)[1] for v in range(2012, 2020)]
            alone = np.where((s != 0)[:, :, None], s[:, :, None] * own, np.nan)
            for h, end in enumerate(NAMES):
                table.append(dict(starts=name, part=part, end=end, chosen=int(np.sum(s != 0)), used=int(n), over_a_hole=int(np.sum(took & holes[:, :, h])), own_used=int(np.sum(~np.isnan(alone[:, :, h]))), own_mean=np.nanmean(alone[:, :, h]),
                                  mean=mean[h], z=z[h], p=(1 + np.sum(luck >= z[h])) / (1 + len(luck)), luck=np.quantile(luck, 0.975),
                                  after_up=halves[0][h], after_down=halves[1][h], **{str(2012 + k): v[h] for k, v in enumerate(years)},
                                  won=labels[0], lost=labels[1], neither=labels[2]))
    table = pd.DataFrame(table)
    show = table[table.part.isin(["first", "all"])]
    with pd.option_context("display.width", 250, "display.max_columns", 40, "display.max_rows", 200, "display.float_format", "{:.2f}".format):
        for (name, part), rows_ in show.groupby(["starts", "part"], sort=False):
            print(f"{name}, {part}: {rows_.chosen.iloc[0]} chosen, {rows_.used.iloc[0]} used, 8 before 5: {rows_.won.iloc[0]} with, {rows_.lost.iloc[0]} against, {rows_.neither.iloc[0]} neither")
            print(rows_.drop(columns=["starts", "part", "chosen", "used", "won", "lost", "neither"]).assign(p=rows_.p.map("{:.4f}".format)).to_string(index=False))
    if out:
        table.to_csv(f"{out}.csv", index=False, float_format="%.6f")
        side = first(sets["dip outside the night range"])
        d, s = np.nonzero(side)
        pd.DataFrame(np.round(far[d, s], 1), columns=NAMES).assign(day=days[d].strftime("%Y-%m-%d"), slot=s, side=side[d, s]).to_csv(f"{out}_first.csv", index=False)
    return table


def test():
    rows = C.rough(41)
    days, t, own, far, holes, sets = prepare(rows)
    bars, picked = {int(r[0]): r[1:].tolist() for r in rows}, {k: first(v) for k, v in sets.items()}

    def minute(day, clock):
        return int((day + pd.Timedelta(clock)).tz_localize("Europe/London").timestamp()) // 60

    def night(day):
        found = [bars[m] for m in range(minute(day, "0h"), minute(day, "7h")) if m in bars]
        return (max(b[1] for b in found), min(b[2] for b in found)) if len(found) >= C.NIGHT else None

    # All days around the clock changes and 500 others, again from single bars and London clock times.
    turn = [d for y in range(2012, 2020) for m in (3, 10) for d in pd.bdate_range(f"{y}-{m}-20", periods=12)]
    rng, seen = np.random.default_rng(6), {k: 0 for k in sets}
    dropped = 0
    for day in turn + list(days[rng.integers(1, len(days), 500)]):
        d, today, before = days.get_loc(day), night(day), night(day - pd.offsets.BDay(1))
        wanted = {k: {} for k in sets}
        for s in range(LAST):
            at = minute(day, pd.Timedelta(minutes=435 + 15 * s))
            assert at == t[d, s]
            last = [bars.get(at - k, [None] * 4)[3] for k in range(2, 32)]
            if None in last:
                continue
            low5, low30 = [(w * last[0] > sum(last[:w])) - (w * last[0] < sum(last[:w])) for w in (5, 30)]
            if low5 != low30 or low5 == 0:
                continue
            side = -low5
            beyond = lambda r: r and (last[0] > r[0] if side > 0 else last[0] < r[1])
            inside = today and today[1] <= last[0] <= today[0]
            ways = [beyond(today), inside, before and beyond(today), today and beyond(before), today and beyond(before) and not beyond(today), before and beyond(today) and not beyond(before)]
            for k, way in zip(sets, ways):
                if way and side not in wanted[k]:
                    wanted[k][side] = s
        for k in sets:
            got = {int(picked[k][d, s]): int(s) for s in np.flatnonzero(picked[k][d])}
            assert got == wanted[k], (day, k, got, wanted[k])
            seen[k] += len(got)
        for side, s in wanted["dip outside the night range"].items():
            at = int(t[d, s])
            ends = [at + h - 1 for h in ENDS] + [minute(day, "19h") + 59]
            if at in bars and all(e in bars for e in ends):
                assert np.allclose(far[d, s], [(bars[e][3] - bars[at][0]) / 10 for e in ends])
                assert holes[d, s].tolist() == [any(m not in bars for m in range(at, e + 1)) for e in ends]
            else:
                assert np.isnan(far[d, s]).all()
                dropped += 1
    print("by hand, with every clock change:", seen, "dropped without a later one in their place", dropped)
    # The mirror, and a drift put in by hand.
    turned = rows.copy()
    turned[:, 1:] = 250000 - rows[:, [1, 3, 2, 4]]
    _, _, _, far2, _, sets2 = prepare(turned)
    assert all(np.array_equal(sets[k], -sets2[k]) for k in sets) and np.array_equal(far, -far2, equal_nan=True)
    side = picked["dip outside the night range"]
    n, mean, z = ratio(side, far)
    x = pd.DataFrame({"day": np.nonzero(side)[0], "v": (side[:, :, None] * far)[side != 0][:, 2]}).dropna()
    rest = (x.v - x.v.mean()).groupby(x.day).sum()
    assert n == len(x) and np.isclose(mean[2], x.v.mean()) and np.isclose(z[2], x.v.mean() / (np.sqrt((rest**2).sum()) / n))
    n2, mean2, _ = ratio(side, far + side[:, :, None] * 1.5)
    assert n2 == n and np.allclose(mean2, mean + 1.5)
    back = shifted(far, 8)
    assert np.isnan(back[37:40]).all() and np.array_equal(back[40:], far[:-40], equal_nan=True) and np.array_equal(back[:37], far[len(far) - 37 :], equal_nan=True)
    print("mirror, error by day, added drift, week shifts: as they should be")
    table = run(rows).iloc[0]
    assert (table.own_used, round(table.own_mean, 6)) == (1187, -0.134372)  # Ariadne's count of the same starts


if __name__ == "__main__":
    if sys.argv[1] == "test":
        test()
    else:
        z = np.load(sys.argv[2])
        rows = np.column_stack([z["ms"] // 60_000] + [np.rint(z[k] * 1e5).astype(np.int64) for k in ("open", "high", "low", "close")])
        assert rows[-1, 0] < int(np.datetime64("2020-01-01", "m").astype(int)), "this file goes past 2019"
        run(rows, sys.argv[3])
