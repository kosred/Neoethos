"""One map of the orders that must be given, instead of single rules. Funds hedge and companies pay at the fixes of Tokyo (09:55), Frankfurt (13:15 in London) and London (16:00);
how much and which way depends on things that are known when the day begins: the date, the payment days, the month end, what US stocks and the dollar did. The map learns from
the months before what each of these causes does to each currency in every five minutes, and each day trades the stretch in which it expects more than the costs. See PREREG_flow_map.md.

python3 flow_map.py prices <folder> [last month]         the first middle price of every five minutes, 2005 to 2024 or to a later month for `plan` (needs `pip install holidays`)
python3 flow_map.py years <folder>                       every month from 2012 on, forecast from the months before it; writes <folder>/trades.csv
python3 flow_map.py names <folder>                       the strategies in it: which cause, which pair, at which fix
python3 flow_map.py check <folder>                       cuts the prices where the trading begins, learns again and compares: does the map look ahead?
python3 flow_map.py wrong <folder>                       the same map with the causes of other days
python3 flow_map.py real <folder>                        the trades of `years` at real bid and ask, with their stops, 2016 to 2024
python3 flow_map.py account <folder> <euros> <risk in percent>     the trades of `real` in one account: smallest lots, margin of a private client in the EU
python3 flow_map.py record <folder> <table.csv.gz>       every stretch that promised something since 2012, taken or not, without prices, for whoever wants to check
python3 flow_map.py older <folder> <folder with <pair>.parquet of huggingface.co/datasets/elthariel/histdata_fx_1m>     adds 2000 to 2004
python3 flow_map.py back <folder> [first year]           the map run backwards in time, 2024 first; from 2000 when `older` has been run
python3 flow_map.py final <folder> <the owner's words> [first year] [last month of prices] [last month of quotes]      the one look at 2025 and 2026
python3 flow_map.py lately <folder>                      fills what `prices` does not have of the last 60 days with prices of Yahoo
python3 flow_map.py plan <folder> <month, 2027-01> <plan.npz>    what the map has learned for one month, for flow_demo.py; no prices in it
python3 flow_map.py paper <folder> <record.csv>          what the published plans did on every day since the final look, added to the record"""
import datetime as dt
import json
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from fix_burst import by_week
from fix_quotes import collect
from flow_core import COST, FIX, LEGS, ORIGIN, PLACES, STOP, at, causes, choose, forecasts, marks, months, one_account, path_of
from moments import STOP as TOKYO_STOP, chosen, fills as tokyo_fills, mirror
from month_end import closes
from month_hour import minutes
from weekend_gap import early

FEE = {"EUR": 0.58, "GBP": 0.49, "AUD": 0.92, "NZD": 0.98, "USD": 0.65, "CHF": 0.62}  # the 6.5 dollars, in basis points of the first currency
DAYS = pd.bdate_range("2000-01-03", "2024-12-31")


def prices(folder, last="2024-12"):
    for pair in LEGS.values():
        ms, price = minutes([pair], "2005-01", last, sealed=last <= "2024-12")[pair]
        np.save(Path(folder) / f"{pair}.npy", marks(ms // 1000, price, pd.Period(last, "M").end_time.normalize()))
        print(pair, len(ms), flush=True)


def older(folder, source):
    for pair in LEGS.values():
        file = Path(source) / f"{pair.lower()}.parquet"
        if file.exists():
            sec, price, _ = mirror(file, "2004-12-31")
            early_on, whole = marks(sec, price, "2004-12-31"), np.load(Path(folder) / f"{pair}.npy")
            cut = int((pd.Timestamp("2005-01-01", tz="UTC").timestamp() - ORIGIN) // 300)
            whole[:cut] = early_on[:cut]
            np.save(Path(folder) / f"{pair}.npy", whole)
            print(pair, f"{np.isfinite(whole[:cut]).mean():.0%} of the five minutes of 2000 to 2004 have a price")


def lately(folder):
    """The last days, up to yesterday, from Yahoo where the other source has nothing, moved by the usual difference between the two."""
    today = pd.Timestamp.now("UTC").tz_localize(None).normalize()
    for pair in LEGS.values():
        url = f"https://query1.finance.yahoo.com/v8/finance/chart/{pair}=X?range=60d&interval=5m"
        r = json.loads(urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=60).read())["chart"]["result"][0]
        sec, price = np.array(r["timestamp"]), np.array(r["indicators"]["quote"][0]["open"], float)
        there = np.isfinite(price) & (sec % 300 == 0) & (sec < today.timestamp())
        new, whole = marks(sec[there], price[there], today), np.load(Path(folder) / f"{pair}.npy")
        whole = np.pad(whole[: len(new)], (0, max(len(new) - len(whole), 0)), constant_values=np.nan)
        both = np.isfinite(new) & np.isfinite(whole)
        assert both.sum() > 1000 or not np.isfinite(whole[np.isfinite(new)]).any(), "the two sources hardly meet"
        apart = new[both] - whole[both] if both.any() else np.zeros(1)
        whole = np.where(np.isfinite(whole), whole, new - np.median(apart))
        np.save(Path(folder) / f"{pair}.npy", whole)
        print(f"   {pair}: {both.sum()} five minutes in both, {np.median(apart):+.1f} basis points apart and {np.median(np.abs(apart - np.median(apart))):.1f} around it; {(np.isfinite(new) & ~both).sum()} filled until {pd.Timestamp(sec[there][-1], unit='s')}")
    (Path(folder) / "GSPC_1999.json").unlink(missing_ok=True)  # the closes are fetched again


def load(folder):
    """Every currency in dollars."""
    return {c: np.load(Path(folder) / f"{pair}.npy") * (-1 if pair.startswith("USD") else 1) for c, pair in LEGS.items()}


def stocks(folder, days=DAYS):
    """The logarithm of the S&P 500's close, the last one known on each weekday."""
    close = pd.Series(closes(Path(folder), "^GSPC", dt.date(1999, 1, 4), days[-1].date()))
    return np.log(close.set_axis(pd.DatetimeIndex(close.index))).reindex(days, method="ffill")


def stretches(place, money, x, order, pairs, days=DAYS):
    clock, path = path_of(place, days, money)
    return choose(place, days, clock, path, x, *forecasts(days, x.to_numpy(), np.diff(path, axis=1), order), pairs)


def bucket(folder, money, order, pairs=tuple(COST), x=None, days=DAYS):
    """The trades of one account. What has no price at its end (a holiday, a hole) had already taken its place in the account when that turned out, so it is left out last."""
    x = causes(days, money, stocks(folder, days)) if x is None else x
    t = one_account(pd.concat([stretches(place, money, x, order, pairs, days) for place in PLACES])).dropna().reset_index(drop=True)
    t["risk"] = t["net"] / (STOP * t["swing"])
    return t


def tell(name, t, spans, column="risk", days=DAYS):
    """Per span: trades a year, basis points and share won, risks per trade with t by week, the yearly Sharpe ratio of the days."""
    said = []
    for a, b in spans:
        g = t[t["day"].dt.year.between(a, b)]
        if len(g) < 30:
            continue
        daily = g.groupby("day")[column].sum().reindex(days[(days.year >= a) & (days.year <= b)], fill_value=0.0)
        m, z = by_week(g[column].to_numpy(), ((g["day"] - days[0]).dt.days // 7).to_numpy())
        said.append(f"{a}-{b}: {len(g) / (b - a + 1):.0f} a year, won {(g[column] > 0).mean():.0%}, {m:+.3f} risks each (t {z:+.1f}), Sharpe {daily.mean() / daily.std() * np.sqrt(260):+.2f}")
    print(f"   {name}: " + " | ".join(said), flush=True)


def by_year(t, column="risk"):
    print("   risks won by year: " + ", ".join(f"{y} {v:+.0f}" for y, v in t.groupby(t["day"].dt.year)[column].sum().items()))


SPANS = ((2012, 2016), (2017, 2020), (2021, 2024))


def years(folder):
    t = bucket(folder, load(folder), months(2005, 2024))
    t = t[t["day"].dt.year >= SPANS[0][0]]
    print(f"every month forecast from the months before it; a risk is the stop, {STOP} usual swings of the stretch")
    tell("all", t, SPANS)
    by_year(t)
    for what in ("place", "pair"):
        for name, g in t.groupby(what):
            tell(name, g, SPANS)
    t.to_csv(Path(folder) / "trades.csv", index=False)


def names(folder, least=20):
    t = pd.read_csv(Path(folder) / "trades.csv", parse_dates=["day"])
    print(f"each trade under the cause that carries most of its forecast; pairs with at least {least} trades since {SPANS[0][0]}")
    found = [(name, g) for name, g in t.groupby(["place", "why", "pair"]) if len(g) >= least]
    for name, g in sorted(found, key=lambda n: -n[1]["risk"].sum()):
        late = g[g["day"].dt.year >= SPANS[2][0]]["risk"]
        print(f"   {', '.join(name)}: {len(g)} trades, won {(g['risk'] > 0).mean():.0%}, {g['risk'].sum():+.1f} risks | since {SPANS[2][0]}: {len(late)}, {late.sum():+.1f}")
    print(f"   {len(found)} strategies, {sum(g['risk'].sum() > 0 for _, g in found)} of them up")


def check(folder, tries=8):
    """Does the map look ahead? On a few days every price from the opening of the trading place on is taken away, and everything is learned again:
    pair, times, side, what is hoped for, the stop of that day and which of them the account takes must stay the same."""
    money, shares, rng = load(folder), stocks(folder), np.random.default_rng(7)
    x, seen, columns = causes(DAYS, money, shares), 0, ["start", "end", "side", "hope", "swing", "taken"]

    def decided(t, day):
        t = t[t["day"] == day]
        return t.assign(taken=t["pair"].isin(one_account(t)["pair"] if len(t) else [])).set_index("pair")[columns].sort_index().astype(float)

    whole = {place: stretches(place, money, x, months(2005, 2024), COST) for place in PLACES}
    for day in DAYS[rng.integers(DAYS.searchsorted(pd.Timestamp("2012-01-02")), len(DAYS), tries)]:
        for place, (zone, start, _) in PLACES.items():
            cut = int((day.tz_localize(zone).timestamp() + start * 60 - ORIGIN) // 300)
            less = {c: np.r_[p[:cut], np.full(len(p) - cut, np.nan)] for c, p in money.items()}
            order = [m for m in months(2005, 2024) if m <= day.year * 12 + day.month]
            short = stretches(place, less, causes(DAYS, less, shares.where(DAYS < day).ffill()), order, COST)
            a, b = decided(short, day), decided(whole[place], day)
            assert a.index.equals(b.index) and np.allclose(a, b, rtol=1e-9), (day, place, a, b)
            seen += len(b)
    print(f"   {tries} days with every price after the opening taken away: all {seen} stretches chosen for them stay the same, and so does what the account takes")


def wrong(folder, tries=5):
    money, rng = load(folder), np.random.default_rng(1)
    x = causes(DAYS, money, stocks(folder))
    for n in range(tries):
        other = x.iloc[rng.permutation(len(x))].set_axis(DAYS).assign(**{"every day": 1.0})
        t = bucket(folder, money, months(2005, 2024), x=other)
        tell(f"causes of other days, draw {n + 1}", t[t["day"].dt.year >= 2012], SPANS)


def visit(t, each):
    """What collect() should do with each month of quotes, and the rows it fills with what `each` makes of a trade. `each` gets the trade, the seconds of its quotes, what leaving at each of them
    gives in basis points (in at the ask and out at the bid, or the other way round, one second after the marks), the spread, and whether there is a quote at the end. What ends at the London fix
    ends at 16:02, half a minute before its window closes."""
    t = t.copy()
    zone = t["place"].map({k: v[0] for k, v in PLACES.items()})
    start = np.array([d.tz_localize(z).timestamp() for d, z in zip(t["day"], zone)])
    t["from"], t["to"] = start + t["start"] * 60 + 1, start + t["end"] * 60 + np.where((t["place"] == "London") & (t["end"] == FIX), 120, 1)
    asked, rows, seen = dict(list(t.groupby("pair"))), [], set()

    def also(name, month, sec, bid, ask):
        pair = name.replace("_", "").upper()
        if pair not in asked or (pair, str(month)) in seen:
            return
        seen.add((pair, str(month)))
        g = asked[pair]
        for r in g[(g["day"] >= month.start_time) & (g["day"] <= month.end_time)].to_dict("records"):
            i, j = np.searchsorted(sec, (r["from"], r["to"]))
            if i >= len(sec) or sec[i] - r["from"] > 60:
                continue
            whole = j < len(sec) and sec[j] - r["to"] <= 60
            held = slice(i, j + 1 if whole else j)
            into, way = (ask[i], bid[held]) if r["side"] > 0 else (bid[i], ask[held])
            row = each(r, sec[held], r["side"] * np.log(way / into) * 1e4, (ask[held] - bid[held]) / into * 1e4, whole)
            if row:
                rows.append(r | row)

    return also, rows


def stopped(r, sec, way, spread, whole):
    """The trade as it is: out by its stop, which counts also when there is no quote at the end, or by the clock."""
    hit = np.flatnonzero(way <= -STOP * r["swing"])
    if not len(hit) and not whole:
        return None
    out = hit[0] if len(hit) else -1
    filled = way[out] - FEE[r["pair"][:3]]
    return {"left": sec[out], "filled": filled, "stopped": len(hit) > 0, "spread": (spread[0] + spread[out]) / 2, "risk": filled / (STOP * r["swing"])}


def read(t, each):
    """The rows of these trades, from every quote of 2016 to 2024."""
    also, rows = visit(t[t["day"].dt.year >= 2016], each)
    early(also, "2016-01", "2024-12")  # has every month of EURUSD and GBPUSD
    collect("/dev/null", also, pairs=[f"{pair[:3]}_{pair[3:]}".lower() for pair in list(COST)[2:]])
    return pd.DataFrame(rows)


def real(folder):
    read(pd.read_csv(Path(folder) / "trades.csv", parse_dates=["day"]), stopped).to_csv(Path(folder) / "fills.csv", index=False)
    filled(folder)


def filled(folder):
    t = pd.read_csv(Path(folder) / "fills.csv", parse_dates=["day"])
    print(f"at real bid and ask with the stop: {len(t)} trades, {t['stopped'].mean():.0%} stopped")
    spans = ((2016, 2020), (2021, 2024))
    tell("all", t, spans)
    by_year(t)
    for name, g in t.groupby("pair"):
        print(f"      {name}: {len(g)}, cost {(g['spread'].mean() + FEE[name[:3]]):.2f} basis points where {COST[name]} were assumed")


def account(folder, euros, risk, step=0.01):
    """What one account of this size could have done with the trades of `real`: lots rounded down to the smallest step, at most four stops open at once like flow_demo.py,
    and no order that the margin does not cover (a thirtieth of the amount, a twentieth with AUD or NZD in the pair). What begins at the same second goes in the order of its rank,
    and money and margin come back when the position really ended, by its stop or by the clock."""
    t = pd.read_csv(Path(folder) / "fills.csv", parse_dates=["day"]).assign(rank=lambda t: -t["hope"] / t["swing"]).sort_values(["from", "rank"], kind="stable")
    start, risk = float(euros), float(risk)
    dollars = {c: pd.Series(p).ffill().to_numpy() for c, p in load(folder).items()} | {"USD": np.zeros(len(next(iter(load(folder).values()))))}
    for a, b in ((2016, 2020), (2021, 2024)):
        have, held, small, tight, taken, month = start, [], 0, 0, [], {}
        for r in t[t["day"].dt.year.between(a, b)].to_dict("records") + [{"from": np.inf}]:
            for end, won, _ in sorted(h for h in held if h[0] <= r["from"]):
                have += won
                month[pd.Timestamp(end, unit="s").to_period("M")] = have
            held = [h for h in held if h[0] > r["from"]]
            if "pair" not in r:
                break
            now = int((r["from"] - ORIGIN) // 300)
            lot = 1e5 * np.exp((dollars[r["pair"][:3]][now] - dollars["EUR"][now]) / 1e4)
            stop, share = STOP * r["swing"] / 1e4, 1 / 20 if {"AUD", "NZD"} & {r["pair"][:3], r["pair"][3:]} else 1 / 30
            whole = lambda lots: np.floor(lots / step + 1e-9) * step
            wanted, covered = whole(have * risk / 100 / (stop * lot)), whole((have - sum(h[2] for h in held)) / (share * lot))
            lots = min(wanted, covered)
            small, tight = small + (wanted < step), tight + (covered < wanted)
            if lots >= step and len(held) < 4:
                held.append((r["left"], lots * lot * r["filled"] / 1e4, lots * lot * share))
                taken.append(lots * lot * stop / (have * risk / 100))
        curve = pd.Series(month).sort_index()
        change = curve / curve.shift(1).fillna(start) - 1
        print(f"   {start:.0f} euros, {risk}% at every stop, {a}-{b}: {have:.0f} euros, {(have / start) ** (1 / len(change)) - 1:+.2%} a month, months up {(change > 0).mean():.0%}, worst {change.min():+.1%}; "
              f"{len(taken)} trades with {np.mean(taken):.0%} of the wanted risk, {small} too small for the smallest lot, {tight} cut by the margin")


def record(folder, target):
    """What was chosen and what it became, in basis points: `net` at middle prices with the assumed costs, `filled` at real bid and ask where there are quotes, and `left`, the minute of the clock
    at which that one really ended. No prices."""
    money, key = load(folder), ["place", "pair", "day"]
    x = causes(DAYS, money, stocks(folder))
    t = pd.concat([stretches(place, money, x, months(2005, 2024), COST) for place in PLACES])
    t = t[t["day"].dt.year >= SPANS[0][0]]
    done = pd.read_csv(Path(folder) / "fills.csv", parse_dates=["day"]).assign(left=lambda f: f["start"] + (f["left"] - f["from"]) / 60)[key + ["filled", "stopped", "spread", "left"]]
    t = t.merge(one_account(t)[key].assign(taken=1), "left", key).fillna({"taken": 0}).astype({"taken": int}).merge(done, "left", key)
    t.sort_values(["day", "place", "pair"]).to_csv(target, index=False, float_format="%.3f")
    print(f"{len(t)} stretches, {t['taken'].sum()} taken, {t['net'].isna().sum()} without a price at the end, {t['filled'].notna().sum()} at real bid and ask")


def back(folder, first=2005):
    """What the map learns from later years about earlier ones."""
    first, money = int(first), load(folder)
    t = bucket(folder, money, months(first, 2024)[::-1])
    t = t[t["day"].dt.year <= 2017]
    spans = [(a, b) for a, b in ((2000, 2004), (2005, 2008), (2009, 2012), (2013, 2017)) if a >= first]
    print("the map run backwards: every month forecast from the months after it")
    tell("all", t, spans)
    by_year(t)
    for name, g in t.groupby("place"):
        tell(name, g, spans)


def judge(name, t, span, days):
    """The rule of PREREG_flow_map.md for one account."""
    tell(name, t, span, days=days)
    by_year(t)
    m, z = by_week(t["risk"].to_numpy(), ((t["day"] - days[0]).dt.days // 7).to_numpy())
    month = t.groupby(t["day"].dt.to_period("M"))["risk"].sum()
    said = "TOO FEW TO JUDGE" if len(t) < 30 else "STOP" if m <= 0 else "PROVEN" if z >= 2 else "GOES ON, on a demo account"
    print(f"      {len(t)} trades, a month at 1% per trade {month.mean():+.2f}%, worst {month.min():+.1f}%, months up {(month > 0).mean():.0%} -> {said}")


def beside(tokyo, t):
    """The trades of Tokyo's two questions that do not open while the map already has a position in the same pair."""
    held = t[(t["place"] == "Tokyo") & (t["pair"] == "USDJPY")].set_index("day")
    start = np.where(tokyo["side"] > 0, 9 * 60, 9 * 60 + 55)
    end = np.where(tokyo["side"] > 0, 9 * 60 + 55, 11 * 60)
    free = [d not in held.index or not (held.at[d, "start"] < b and a < held.at[d, "end"]) for d, a, b in zip(tokyo["day"], start, end)]
    return tokyo[free]


def final(folder, approval, first=2025, last="2026-12", quotes="2026-08"):
    """One look, once. The map and the two questions of Tokyo (moments.py), each alone and both in one account, against the rule of PREREG_flow_map.md.
    Everything about the data is said before anything about the result, and nothing is judged when prices are missing."""
    first, end, new = int(first), pd.Period(last, "M").end_time.normalize(), Path(folder) / "final"
    new.mkdir()  # stands only once: neither a second look nor files of an earlier one
    print(f"approved by the owner: {approval}")
    days, cut = pd.bdate_range(DAYS[0], end), int((pd.Timestamp(first, 1, 1, tz="UTC").timestamp() - ORIGIN) // 300)
    when = pd.to_datetime(ORIGIN + 300 * np.arange(cut, int((end.tz_localize("UTC").timestamp() - ORIGIN) // 300) + 288), unit="s")
    until = []
    for pair in LEGS.values():
        ms, price = minutes([pair], f"{first}-01", last, sealed=False)[pair]
        whole, before = marks(ms // 1000, price, end), np.load(Path(folder) / f"{pair}.npy")
        whole[:cut] = before[:cut]
        np.save(new / f"{pair}.npy", whole)
        there = pd.Series(np.isfinite(whole[cut : cut + len(when)]), when.to_period("M")).groupby(level=0).sum()
        until.append(pd.Timestamp(ms[-1], unit="ms"))
        print(f"   {pair}: last price {until[-1]:%d/%m/%Y %H:%M}, five minutes with a price by month from {there.iloc[:-1].min()} to {there.iloc[:-1].max()}, in the last month {there.iloc[-1]}")
        assert there.iloc[:-1].min() > 5000, "a month before the last one is missing or thin: nothing has been judged"
    until = min(until).normalize()
    shares = stocks(new, days)
    print(f"   S&P 500: {shares.loc[f'{first}':until].diff().ne(0).sum()} closes that moved, the last on {shares.diff().ne(0)[::-1].idxmax():%d/%m/%Y}; judged until {until:%d/%m/%Y}")
    t = bucket(new, load(new), months(2005, end.year), days=days)
    t = t[(t["day"].dt.year >= first) & (t["day"] < until)].reset_index(drop=True)
    also, rows = visit(t.assign(id=t.index), stopped)
    collect("/dev/null", also, pairs=[f"{pair[:3]}_{pair[3:]}".lower() for pair in COST], months=(f"{first}-01", quotes), sealed=False)
    done = pd.DataFrame(rows).set_index("id")
    t["real"] = t.index.isin(done.index)
    t.loc[done.index, "risk"] = done["risk"]
    late = t["day"] > done["day"].max()
    print(f"   {len(t)} trades chosen: {t['real'].sum()} at real bid and ask, {(~t['real'] & late).sum()} after the last quotes ({done['day'].max():%d/%m/%Y}) and {(~t['real'] & ~late).sum()} without a quote at assumed costs")
    t.to_csv(new / "trades.csv", index=False)
    tokyo_fills(new / "tokyo.csv", None, f"{first - 1}-12", quotes, sealed=False)
    tokyo = chosen(new / "tokyo.csv", first, end.year, ("TokyoAsked",))
    tokyo = pd.DataFrame({"day": pd.to_datetime(tokyo["day"]), "side": tokyo["side"], "risk": tokyo["pips"] / TOKYO_STOP, "place": "Tokyo, two questions"})
    span = ((first, until.year),)
    judge("the map", t, span, days)
    judge("Tokyo with its two questions", tokyo, span, days)
    judge("both in one account", pd.concat([t, beside(tokyo, t)]).sort_values("day", kind="stable"), span, days)
    for what in ("place", "real"):
        for name, g in t.groupby(what):
            tell(f"the map, {what} {name}", g, span, days=days)


def plan(folder, month, target):
    """Causes x five minutes x currencies for each place, learned from every day before this month that has prices."""
    month = pd.Period(month, "M")
    days = pd.bdate_range(DAYS[0], month.end_time.normalize())
    size = int((days[-1].tz_localize("UTC").timestamp() - ORIGIN) // 300) + 289
    money = {c: np.pad(p[:size], (0, max(size - len(p), 0)), constant_values=np.nan) for c, p in load(folder).items()}
    before = int((month.start_time.tz_localize("UTC").timestamp() - ORIGIN) // 300)
    until = pd.Timestamp(ORIGIN + 300 * max(int(np.flatnonzero(np.isfinite(p[:before])).max()) for p in money.values()), unit="s")
    there = (days < (until + pd.Timedelta(hours=3)).normalize()) | (days >= month.start_time)  # a day without prices is not a day on which nothing moved
    x, learned = causes(days, money, stocks(folder, days)), {}
    for place in PLACES:
        _, path = path_of(place, days, money)
        learned[place] = forecasts(days[there], x.to_numpy()[there], np.diff(path[there], axis=1), months(2005, month.year))[1][month.year * 12 + month.month].astype("f4")
    np.savez_compressed(target, month=str(month), causes=np.array(x.columns, dtype=str), until=str(until), **learned)
    print(f"{month}: learned from prices until {until}, {', '.join(f'{k} {v.shape}' for k, v in learned.items())}")


def paper(folder, record, plans="plans", first="2026-12-11"):
    """The record of the time after the final look, at middle prices with the assumed costs and stops. A plan is public before its month begins; December 2026 is the exception,
    there the map was frozen on the 29th. What has been written once stays as it is."""
    money, days = load(folder), pd.bdate_range(DAYS[0], pd.Timestamp.now("UTC").tz_localize(None).normalize() - pd.Timedelta(days=1))
    x, month, found = causes(days, money, stocks(folder, days)), days.to_period("M"), []
    for file in sorted(Path(plans).glob("plan_*.npz")):
        plan = np.load(file)
        m, now = pd.Period(str(plan["month"]), "M"), np.flatnonzero(month == str(plan["month"]))
        for place in PLACES if len(now) else ():
            clock, path = path_of(place, days, money)
            guess, effect = np.full((len(days), path.shape[1] - 1, path.shape[2]), np.nan), plan[place].astype(float)
            guess[now] = np.tensordot(x.to_numpy()[now], effect, 1)
            found.append(choose(place, days, clock, path, x, guess, {m.year * 12 + m.month: effect}, COST))
    t = one_account(pd.concat(found))
    t = t[t["day"] >= first].assign(risk=lambda t: t["net"] / (STOP * t["swing"]))
    if Path(record).exists():
        old = pd.read_csv(record, parse_dates=["day"])
        t = pd.concat([old, t[t["day"] > old["day"].max()]])
    t.astype({"side": int}).to_csv(record, index=False, float_format="%.3f")
    done, curve = t.dropna(subset="net"), np.r_[0, t["risk"].fillna(0).cumsum()]
    z = by_week(done["risk"].to_numpy(), ((done["day"] - days[0]).dt.days // 7).to_numpy())[1]
    print(f"on paper, {t['day'].min():%d/%m/%Y} to {t['day'].max():%d/%m/%Y}: {len(done)} trades, won {(done['risk'] > 0).mean():.0%}, {done['risk'].sum():+.1f} risks, {done['risk'].mean():+.3f} each{f' (t {z:+.1f})' if len(done) >= 30 else ''}; "
          f"deepest fall {(np.maximum.accumulate(curve) - curve).max():.1f}, now {curve.max() - curve[-1]:.1f} under the top; {t['net'].isna().sum()} without a price")
    print("   by month: " + ", ".join(f"{k} {v:+.1f}" for k, v in done.groupby(done["day"].dt.to_period("M"))["risk"].sum().items()))


if __name__ == "__main__":
    {f.__name__: f for f in (prices, older, lately, years, names, check, wrong, real, filled, account, record, back, final, plan, paper)}[sys.argv[1]](*sys.argv[2:])
