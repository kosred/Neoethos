"""How much of the map is the luck of the choice? Every form of it that was scored before it was frozen, on one measure, and the choice of the hours and of the causes made again by a rule.
See PREREG_flow_luck.md. Nothing after 2024 is read and the frozen map does not change.

python3 flow_luck.py table <folder of flow_map.py> <folder with the lists of the forms>     what each form won in each month of 2012 to 2024, in risks: flow_luck_months.csv, flow_luck_forms.csv, flow_luck_wrong.csv
python3 flow_luck.py look <folder of flow_map.py>                 do the seven windows or the 108 causes look ahead?
python3 flow_luck.py again <folder of flow_map.py>                the trades of the map in the seven windows, and with the 108 causes: flow_luck_again.csv.gz
python3 flow_luck.py judge                                        what the choice may have added, from those files
python3 flow_luck.py ordinary <folder of flow_map.py>             part 4: the fix of London with and without the stocks of the last days, on ordinary days: flow_luck_ordinary.csv.gz
python3 flow_luck.py missing <folder of flow_map.py> <folder with the lists of the forms>     the trades of the frozen form without a price at the end: flow_luck_missing.csv"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import flow_map
from flow_core import COST, ORIGIN, PLACES, STOP, at, causes, months, one_account
from flow_map import DAYS, load, stocks
from open_calendar import month_ends, open_days

# What the map does not trade: the costs assumed on 29/12/2026 for the other crosses, and for gold what its quotes cost
EVERY_COST = COST | {"USDCHF": 1.65, "USDCAD": 1.2, "EURGBP": 1.3, "EURCHF": 1.4, "EURAUD": 1.5, "EURCAD": 1.5, "EURNZD": 1.9, "GBPAUD": 1.5, "GBPCHF": 1.8, "GBPCAD": 1.6, "AUDNZD": 2.2, "AUDCAD": 2.1, "NZDJPY": 2.6,
                     "CADJPY": 2.0, "XAUUSD": 3.2}
MONTHS = pd.period_range("2012-01", "2024-12", freq="M")
WINDOWS = {f"{city} {h:02d} to {h + 3:02d}": (zone, h * 60, h * 60 + 180) for city, zone, first, last in (("Tokyo", "Asia/Tokyo", 9, 15), ("London", "Europe/London", 6, 21)) for h in range(first, last, 3)}
FROZEN, NEUTRAL, ENOUGH, DRAWS = "F Part B4, as frozen", "108 causes", 78, 20000
GROUPS = {"W": "whole day, the first engine, learned every New Year", "S": "the same with other sizes", "E": "the same with other stops", "F": "the map on GitHub and what was tried between its parts",
          "C": "settings of the independent check", "D": "other hours and fewer causes, of the independent check", "R": "buckets of ready rules, renewed every year"}
# What others had described before, and the first full year after it was public. Looked at after the three parts, so it describes and decides nothing
PUBLISHED = (("stocks of the month at the London fix of its last day, after Melvin and Prins, 11/2013", "London", "stocks, month, at month end +0", 2014),
             ("the dollar around the Tokyo fix, every day, after Ito and Yamada, 11/2016", "Tokyo", "every day", 2017))


def measure(t, money, late=0):
    """The risks won by every trade: middle prices every five minutes, the same costs for all, the stop of its form, out by the clock, or so many steps of five minutes later with the risk it was opened with."""
    won = pd.Series(np.nan, t.index)
    leg = lambda c, zone, clock: at(money[c], DAYS, zone, clock) if c != "USD" else 0.0
    for (zone, low, high, pair), g in t.groupby(["zone", "lo", "hi", "pair"]):
        clock, day = np.arange(low, high + 1, 5), DAYS.get_indexer(g["day"])
        price = leg(pair[:3], zone, clock) - leg(pair[3:], zone, clock)
        daily = pd.DataFrame(np.diff(price, axis=1) ** 2).mean(axis=1)
        i, j = (np.array(g[side] - low, int) // 5 for side in ("start", "end"))
        risk = STOP * np.sqrt(daily.rolling(60, min_periods=40).mean().shift(1).to_numpy()[day] * (j - i))
        held = np.minimum(i[:, None] + np.arange(len(clock)), np.minimum(j + late, len(clock) - 1)[:, None])
        way = ((price[day[:, None], held] - price[day, i][:, None]).T * g["side"].to_numpy() / risk).T
        hit = way <= -g["stop"].to_numpy()[:, None] / STOP
        last = np.where(hit.any(1), hit.argmax(1), len(clock) - 1)
        won[g.index] = (way[np.arange(len(g)), last] - EVERY_COST[pair] / risk) * g["weight"].to_numpy()
    return won


def by_month(t):
    return t.groupby(t["day"].dt.to_period("M"))["risk"].sum().reindex(MONTHS, fill_value=0.0)


def table(folder, lists):
    money, won, told = load(folder) | {"XAU": np.load(Path(folder) / "XAUUSD.npy")}, {}, []
    money = {c: np.r_[price, np.full(400, np.nan)] for c, price in money.items()}  # a ready rule of the last day may end after midnight
    for file in sorted(Path(lists).glob("*.pkl")):
        t = one_account(pd.read_pickle(file).assign(hope=lambda t: -t["rank"], swing=1.0))
        t["risk"] = measure(t, money)
        if "draw" in t:
            pd.DataFrame({f"draw {n}": by_month(g) for n, g in t.groupby("draw")}).to_csv("flow_luck_wrong.csv", float_format="%.4f", index_label="month")
            continue
        won[file.stem], there = by_month(t), t.dropna(subset="risk")
        active, hours = there["day"].dt.to_period("M").nunique(), t[["zone", "lo", "hi"]].drop_duplicates()
        told.append({"form": file.stem, "group": GROUPS[file.stem[0]], "trades": len(there), "months with trades": active, "enough months": int(active >= ENOUGH), "without a price at the end": len(t) - len(there), "pairs": t["pair"].nunique(),
                     "hours": "; ".join(f"{z} {a // 60:02d}:{a % 60:02d}-{b // 60:02d}:{b % 60:02d}" for z, a, b in hours.itertuples(index=False)) if len(hours) < 9 else "those of each rule"})
        print(f"   {file.stem}: {len(there)} trades in {active} months", flush=True)
    pd.DataFrame(won).to_csv("flow_luck_months.csv", float_format="%.4f", index_label="month")
    pd.DataFrame(told).merge(pd.read_csv(Path(lists) / "notes.csv"), "left", "form").to_csv("flow_luck_forms.csv", index=False)


def every_cause(days, money, shares):
    """The day of the week and of the month, the eleven open days around the month end, holidays and the days before them, and what US stocks, the dollar and every currency did yesterday, on the
    days 2 to 5 and in twenty days, alone and on the last open day of the month."""
    known, moves = causes(days, money, shares), (" yesterday", ", days 2 to 5", ", month")
    x = {name: known[name] for name in ("every day", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday")}
    x |= {f"day {n} of the month": (days.day == n) - 1 / 31 for n in range(1, 32)}
    open_ = open_days(days[0].year, days[-1].year)
    last = open_.searchsorted(month_ends(open_))
    x |= {f"month end {off:+d}": days.isin(open_[np.clip(last + off, 0, len(open_) - 1)]) * 1.0 for off in range(-5, 6)}
    for name in ("New York is closed", "London alone is closed", "Tokyo is closed"):
        x |= {name: known[name], f"the day before {name}": known[name].shift(-1).fillna(0.0) * (1 - known[name])}
    for c, price in money.items():
        own = causes(days, money, pd.Series(at(price, days, "America/New_York", 16 * 60 + 40)[:, 0], days).ffill())
        known = known.assign(**{c + move: own["stocks" + move] for move in moves})
    for name in (what + move for what in ("stocks", "dollar", *money) for move in moves):
        x |= {name: known[name], f"{name}, at month end +0": known[name] * x["month end +0"]}
    return pd.DataFrame(x, days, dtype=float)


def trades(folder, place, x, money=None, order=None):
    """What one account takes at this fix or in this window, with these causes."""
    PLACES.setdefault(place, WINDOWS.get(place))
    t = one_account(flow_map.stretches(place, money or load(folder), x, order or months(2005, 2024), COST))
    return t[t["day"].dt.year >= 2012].assign(zone=PLACES[place][0], fix=place)


def look(folder, tries=6):
    """Does anything look ahead? On days when something was chosen, every price from the opening of the window on is taken away, everything is learned again, and the same trades must come out."""
    money, shares, rng = load(folder), stocks(folder), np.random.default_rng(7)
    fixes, chosen = list(PLACES), ["pair", "start", "end", "side", "hope", "swing"]
    for place, made in [(name, causes) for name in WINDOWS] + [(name, every_cause) for name in fixes]:
        whole, same = trades(folder, place, made(DAYS, money, shares), money), 0
        zone, start, _ = PLACES[place]
        days = pd.DatetimeIndex(rng.choice(whole["day"].unique(), min(tries, whole["day"].nunique()), replace=False))
        for day in days:
            cut = int((day.tz_localize(zone).timestamp() + start * 60 - ORIGIN) // 300)
            less = {c: np.where(np.arange(len(price)) < cut, price, np.nan) for c, price in money.items()}
            short = trades(folder, place, made(DAYS, less, shares.where(DAYS < day).ffill()), less, [m for m in months(2005, 2024) if m <= day.year * 12 + day.month])
            one, two = (t.loc[t["day"] == day, chosen].reset_index(drop=True) for t in (short, whole))
            pd.testing.assert_frame_equal(one, two, rtol=1e-9)
            same += len(two)
        print(f"   {place}, {made.__name__}: {len(days)} days, all {same} trades the same", flush=True)


def again(folder):
    money, shares = load(folder), stocks(folder)
    x, other, fixes = causes(DAYS, money, shares), every_cause(DAYS, money, shares), list(PLACES)
    t = pd.concat([trades(folder, name, x, money) for name in WINDOWS] + [trades(folder, name, made, money).assign(place=called) for called, made in ((FROZEN, x), (NEUTRAL, other)) for name in fixes])
    t = t.dropna(subset="net").assign(risk=lambda t: t["net"] / (STOP * t["swing"]))
    for side in ("start", "end"):
        t[f"{side} in UTC"] = [(d.tz_localize(z) + pd.Timedelta(minutes=m)).tz_convert("UTC").tz_localize(None) for d, z, m in zip(t["day"], t["zone"], t[side])]
    t[["place", "fix", "pair", "day", "side", "start in UTC", "end in UTC", "why", "risk"]].to_csv("flow_luck_again.csv.gz", index=False, float_format="%.4f")


def one_at_a_time(t):
    """No currency bought or sold twice at the same moment: what opened first stays."""
    keep, held = [], {}
    for r in t.rename(columns={"start in UTC": "opens", "end in UTC": "closes"}).sort_values("opens", kind="stable").itertuples():
        both = ((r.pair[:3], r.side), (r.pair[3:], -r.side))
        if all(held.get(leg, pd.Timestamp(0)) <= r.opens for leg in both):
            keep.append(r.Index)
            held |= {leg: r.closes for leg in both}
    return t.loc[keep]


def drawn(won, length=3, times=DRAWS, fixed=False):
    """The mean month of every column, its error from blocks of this many months, and in every draw of blocks, the same for all columns, its t and how far its mean went. Without a spread there is no t."""
    b = won.to_numpy().reshape(len(won) // length, length, -1).mean(1)
    n = len(b)
    often = np.stack([np.bincount(k, minlength=n) for k in np.random.Generator(np.random.PCG64(62)).integers(0, n, (times, n))])
    mean, error, lot = b.mean(0), b.std(0, ddof=1) / np.sqrt(n), often @ b / n
    each = error if fixed else np.sqrt(np.maximum(often @ b**2 / n - lot**2, 0) / (n - 1))
    with np.errstate(divide="ignore", invalid="ignore"):
        return mean, error, np.where(each > 1e-9, (lot - mean) / each, np.nan), lot - mean


def first_part(name, won, length=3, fixed=False):
    mean, error, t, far = drawn(won, length, fixed=fixed)
    s, top, none = won.columns.get_loc(FROZEN), np.nanmax(t, 1), np.isnan(t).sum()
    q, alone = np.quantile(top, 0.95), np.quantile(t[:, s], 0.95)
    print(f"   {name}: {won.shape[1]} forms, {len(won) // length} blocks, {none} undefined draws | {mean[s]:+.3f} risks a month, error {error[s]:.3f} | q {q:.3f}, alone {alone:.3f}, "
          f"off for the many forms {(q - alone) * error[s]:.3f}, low end {mean[s] - q * error[s]:+.3f} | largest error of the family {far.max(1).mean():.2f} risks, {top.mean():.2f} of its own errors")


def best_so_far(won, year, many=1):
    """The columns with the highest t by quarters before this year, among those that traded in at least half of its months."""
    past = won[won.index.year < year]
    past = past.loc[:, (past != 0).mean() >= 0.5]
    mean, error, _, _ = drawn(past, times=1)
    return past.columns[np.argsort(-mean / error, kind="stable")[:many]]


def leads(won, chosen):
    """How far ahead of the mean column the chosen one was before each year and how far in it, in usual months of each column before that year."""
    rows = []
    for y in range(2015, 2025):
        past, now, name = won[won.index.year < y], won[won.index.year == y], chosen(y)
        past = past.loc[:, (past != 0).mean() >= 0.5]
        before, after = past.mean() / past.std(), now[past.columns].mean() / past.std()
        rows.append((y, name, before[name] - before.mean(), after[name] - after.mean()))
    return pd.DataFrame(rows, columns=["year", "form", "before", "after"])


def beside(name, won, other):
    """Two accounts month by month: the means, what the second keeps, and the t of the difference by quarters."""
    mean, error, _, _ = drawn(pd.DataFrame({"a": won, "b": other, "d": won - other}), times=1)
    print(f"   {name}: {mean[1]:+.2f} risks a month (t {mean[1] / error[1]:.1f}) beside {mean[0]:+.2f} (t {mean[0] / error[0]:.1f}) of the map, {mean[1] / mean[0]:.0%} of it, t of the difference {mean[2] / error[2]:+.1f}")


def judge():
    won, wrong = (pd.read_csv(f"flow_luck_{what}.csv", index_col="month").set_axis(MONTHS) for what in ("months", "wrong"))
    enough = won.loc[:, (won != 0).sum() >= ENOUGH]
    print(f"Part 1: {won.shape[1]} forms; {won.shape[1] - enough.shape[1]} traded in fewer than {ENOUGH} months: {', '.join(won.columns.difference(enough.columns))}")
    first_part("quarters", enough)
    first_part("all forms, fixed errors", won, fixed=True)
    for length in (1, 6, 12):
        first_part(f"blocks of {length} months", enough, length)
    first_part("one column written twice", enough.assign(again=enough[FROZEN]))
    first_part("only those of the first search", enough[[c for c in enough if c[0] in "WSEF"]])
    first_part("less the wrong calendars", enough.sub(wrong.mean(axis=1), axis=0))
    for name, chosen in (("the best so far", lambda y: best_so_far(won, y)[0]), ("the frozen form", lambda y: FROZEN)):
        lead = leads(won, chosen)
        print(f"   every year {name}: ahead of the mean form by {lead['before'].mean():+.2f} usual months before and {lead['after'].mean():+.2f} after" + ("" if lead["form"].nunique() == 1 else "; " + ", ".join(f"{r.year} {r.form}" for r in lead.itertuples())))
    t = pd.read_csv("flow_luck_again.csv.gz", parse_dates=["day", "start in UTC", "end in UTC"])
    new = {name: by_month(t[t["place"] == name]) for name in (*WINDOWS, FROZEN, NEUTRAL)}
    windows, late = pd.DataFrame({name: new[name] for name in WINDOWS}), new[FROZEN][MONTHS.year >= 2015]
    print("Part 2: the hours, 2015 to 2024")
    print("   risks a month by window: " + ", ".join(f"{k} {v:+.2f}" for k, v in windows[MONTHS.year >= 2015].mean().items()))
    picked = {y: best_so_far(windows, y, 3) for y in range(2015, 2025)}
    those = t[t["place"].isin(WINDOWS) & (t["day"].dt.year >= 2015)].reset_index(drop=True)
    for name, g in (("all seven windows", those), ("the three best so far", those[[p in picked[y] for p, y in zip(those["place"], those["day"].dt.year)]])):
        beside(name, late, by_month(one_at_a_time(g))[MONTHS.year >= 2015])
    print("      " + "; ".join(f"{y} {', '.join(names)}" for y, names in picked.items()))
    print("Part 3: the causes")
    for a, b in ((2012, 2016), (2017, 2020), (2021, 2024), (2012, 2024)):
        span = (MONTHS.year >= a) & (MONTHS.year <= b)
        beside(f"{NEUTRAL}, {a}-{b}", new[FROZEN][span], new[NEUTRAL][span])
    print("   risks won with the 108 causes, by the cause that carries most of each trade: " + ", ".join(f"{k} {v:+.0f}" for k, v in t[t["place"] == NEUTRAL].groupby("why")["risk"].sum().sort_values(ascending=False).head(12).items()))
    print("Beside the plan: what was known before, after it was known")
    for name, fix, why, first in PUBLISHED:
        g = t[(t["place"] == FROZEN) & (t["fix"] == fix) & (t["why"] == why) & (t["day"].dt.year >= first)]
        mean, error, _, _ = drawn(by_month(g)[MONTHS.year >= first].to_frame(), times=1)
        print(f"   {name}: {first}-2024, {len(g)} trades, {mean[0]:+.2f} risks a month (t {mean[0] / error[0]:.1f})")


def ordinary(folder):
    money = load(folder)
    x = causes(DAYS, money, stocks(folder))
    t = pd.concat([trades(folder, "London", x, money).assign(causes="all 31"), trades(folder, "London", x.drop(columns=["stocks yesterday", "stocks, days 2 to 5"]), money).assign(causes="without the last days of stocks")])
    special = x[["New York is closed", "London alone is closed", *(f"month end {off:+d}" for off in range(-3, 4))]].sum(axis=1)
    t = t.dropna(subset="net").assign(risk=lambda t: t["net"] / (STOP * t["swing"]), ordinary=lambda t: (t["day"].map(special) == 0).astype(int))
    t[["causes", "pair", "day", "ordinary", "start", "end", "side", "hope", "swing", "why", "risk"]].to_csv("flow_luck_ordinary.csv.gz", index=False, float_format="%.4f")
    print(f"Part 4: the fix of London, {(special[DAYS.year >= 2012] == 0).sum()} ordinary days since 2012")
    won = {name: by_month(g[g["ordinary"] == 1]) for name, g in t.groupby("causes")}
    for a, b in ((2012, 2016), (2017, 2020), (2021, 2024), (2012, 2024)):
        span = (MONTHS.year >= a) & (MONTHS.year <= b)
        beside(f"without the last days of stocks, {a}-{b}", won["all 31"][span], won["without the last days of stocks"][span])
    (mean,), (error,), _, _ = drawn((won["all 31"] - won["without the last days of stocks"]).to_frame(), times=1)
    print(f"   they add {mean:+.3f} risks a month, t {mean / error:.2f} -> {'THEY ADD' if mean / error >= 2 else 'NOT SHOWN' if mean > 0 else 'THEY DO NOT ADD'}")
    for name, g in t[t["ordinary"] == 1].groupby("causes"):
        print(f"      {name}: {len(g)} trades, {g['risk'].mean():+.3f} risks each")


def missing(folder, lists):
    """What has no result: was there a price of both currencies when it would have opened, when did the next one come after its end, and what would it have given there?"""
    money = {c: np.r_[price, np.full(400, np.nan)] for c, price in load(folder).items()}
    t = one_account(pd.read_pickle(Path(lists) / f"{FROZEN}.pkl").assign(hope=lambda t: -t["rank"], swing=1.0))
    rows = []
    for r in t[measure(t, money).isna()].itertuples():
        opens, closes = (int((r.day.tz_localize(r.zone).timestamp() + m * 60 - ORIGIN) // 300) for m in (r.start, r.end))
        has = lambda k: all(np.isfinite(money[c][k - 3 : k + 1]).any() for c in (r.pair[:3], r.pair[3:]) if c != "USD")  # as at() looks: a quarter of an hour back, one currency at a time
        there, after = has(opens), next(n for n in range(4000) if has(closes + n))
        rows.append({"day": r.day.date(), "place": r.place, "pair": r.pair, "start": r.start, "end": r.end, "side": r.side, "a price at the start": int(there), "a price at the end": int(after == 0), "minutes until the next price": 5 * after,
                     "risks at the next price": round(measure(t.loc[[r.Index]], money, after).iloc[0], 3) if there and r.end + 5 * after <= r.hi else ""})
    pd.DataFrame(rows).to_csv("flow_luck_missing.csv", index=False)
    print(f"   {len(rows)} trades, {sum(r['a price at the start'] for r in rows)} of them with a price at the start, {sum(r['a price at the end'] for r in rows)} with a price at the end only")


if __name__ == "__main__":
    {"table": table, "look": look, "again": again, "judge": judge, "ordinary": ordinary, "missing": missing}[sys.argv[1]](*sys.argv[2:])
