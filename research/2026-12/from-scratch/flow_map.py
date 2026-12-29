"""One map of the orders that must be given, instead of single rules. Funds hedge and companies pay at the fixes of Tokyo (09:55), Frankfurt (13:15 in London) and London (16:00);
how much and which way depends on things that are known when the day begins: the date, the payment days, the month end, what US stocks and the dollar did. The map learns from
the months before what each of these causes does to each currency in every five minutes, and each day trades the stretch in which it expects more than the costs. See PREREG_flow_map.md.

python3 flow_map.py prices <folder> [last month]         the first middle price of every five minutes, 2005 to 2024 or to a later month for `plan` (needs `pip install holidays`)
python3 flow_map.py years <folder>                       every month from 2012 on, forecast from the months before it; writes <folder>/trades.csv
python3 flow_map.py names <folder>                       the strategies in it: which cause, which pair, at which fix
python3 flow_map.py check <folder>                       cuts the prices where the trading begins, learns again and compares: does the map look ahead?
python3 flow_map.py wrong <folder>                       the same map with the causes of other days
python3 flow_map.py real <folder>                        the trades of `years` at real bid and ask, with their stops, 2016 to 2024
python3 flow_map.py older <folder> <folder with <pair>.parquet of huggingface.co/datasets/elthariel/histdata_fx_1m>     adds 2000 to 2004
python3 flow_map.py back <folder> [first year]           the map run backwards in time, 2024 first; from 2000 when `older` has been run
python3 flow_map.py final <folder> <the owner's words> [first year] [last month of prices] [last month of quotes]      the one look at 2025 and 2026
python3 flow_map.py plan <folder> <month, 2027-01> <plan.npz>    what the map has learned for one month, for flow_demo.py; no prices in it"""
import datetime as dt
import sys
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
    """The trades of one account."""
    x = causes(days, money, stocks(folder, days)) if x is None else x
    t = one_account(pd.concat([stretches(place, money, x, order, pairs, days) for place in PLACES]).dropna())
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
    pair, times, side, what is hoped for and the stop of that day must stay the same."""
    money, shares, rng = load(folder), stocks(folder), np.random.default_rng(7)
    x, seen, columns = causes(DAYS, money, shares), 0, ["start", "end", "side", "hope", "swing"]
    whole = {place: stretches(place, money, x, months(2005, 2024), COST) for place in PLACES}
    for day in DAYS[rng.integers(DAYS.searchsorted(pd.Timestamp("2012-01-02")), len(DAYS), tries)]:
        for place, (zone, start, _) in PLACES.items():
            cut = int((day.tz_localize(zone).timestamp() + start * 60 - ORIGIN) // 300)
            less = {c: np.r_[p[:cut], np.full(len(p) - cut, np.nan)] for c, p in money.items()}
            order = [m for m in months(2005, 2024) if m <= day.year * 12 + day.month]
            short = stretches(place, less, causes(DAYS, less, shares.where(DAYS < day).ffill()), order, COST)
            a, b = (t[t["day"] == day].set_index("pair")[columns].sort_index().astype(float) for t in (short, whole[place]))
            assert a.index.equals(b.index) and np.allclose(a, b, rtol=1e-9), (day, place, a, b)
            seen += len(b)
    print(f"   {tries} days with every price after the opening taken away: all {seen} stretches chosen for them stay the same")


def wrong(folder, tries=5):
    money, rng = load(folder), np.random.default_rng(1)
    x = causes(DAYS, money, stocks(folder))
    for n in range(tries):
        other = x.iloc[rng.permutation(len(x))].set_axis(DAYS).assign(**{"every day": 1.0})
        t = bucket(folder, money, months(2005, 2024), x=other)
        tell(f"causes of other days, draw {n + 1}", t[t["day"].dt.year >= 2012], SPANS)


def fill(t):
    """What collect() should do with each month of quotes, and the rows it fills: the trades at bid and ask one second after their marks, stop included.
    What ends at the London fix ends at 16:02, when its window has closed."""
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
            if j >= len(sec) or max(sec[i] - r["from"], sec[j] - r["to"]) > 60:
                continue
            into, way = (ask[i], bid[i : j + 1]) if r["side"] > 0 else (bid[i], ask[i : j + 1])
            way = r["side"] * np.log(way / into) * 1e4
            hit = np.flatnonzero(way <= -STOP * r["swing"])
            filled = (way[hit[0]] if len(hit) else way[-1]) - FEE[pair[:3]]
            rows.append(r | {"filled": filled, "stopped": len(hit) > 0, "spread": (ask[i] - bid[i] + ask[j] - bid[j]) / into * 5e3, "risk": filled / (STOP * r["swing"])})

    return also, rows


def real(folder):
    t = pd.read_csv(Path(folder) / "trades.csv", parse_dates=["day"])
    also, rows = fill(t[t["day"].dt.year >= 2016])
    early(also, "2016-01", "2024-12")  # has every month of EURUSD and GBPUSD
    collect("/dev/null", also, pairs=[f"{pair[:3]}_{pair[3:]}".lower() for pair in list(COST)[2:]])
    pd.DataFrame(rows).to_csv(Path(folder) / "fills.csv", index=False)
    filled(folder)


def filled(folder):
    t = pd.read_csv(Path(folder) / "fills.csv", parse_dates=["day"])
    print(f"at real bid and ask with the stop: {len(t)} trades, {t['stopped'].mean():.0%} stopped")
    spans = ((2016, 2020), (2021, 2024))
    tell("all", t, spans)
    by_year(t)
    for name, g in t.groupby("pair"):
        print(f"      {name}: {len(g)}, cost {(g['spread'].mean() + FEE[name[:3]]):.2f} basis points where {COST[name]} were assumed")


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
    also, rows = fill(t.assign(id=t.index))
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
    """Causes x five minutes x currencies for each place, learned from every month before this one that has prices."""
    month = pd.Period(month, "M")
    days = pd.bdate_range(DAYS[0], month.end_time.normalize())
    size = int((days[-1].tz_localize("UTC").timestamp() - ORIGIN) // 300) + 289
    money = {c: np.pad(p[:size], (0, max(size - len(p), 0)), constant_values=np.nan) for c, p in load(folder).items()}
    x, learned = causes(days, money, stocks(folder, days)), {}
    for place in PLACES:
        _, path = path_of(place, days, money)
        learned[place] = forecasts(days, x.to_numpy(), np.diff(path, axis=1), months(2005, month.year))[1][month.year * 12 + month.month].astype("f4")
    before = int((month.start_time.tz_localize("UTC").timestamp() - ORIGIN) // 300)
    until = max(np.flatnonzero(np.isfinite(p[:before])).max() for p in money.values())
    np.savez_compressed(target, month=str(month), causes=np.array(x.columns, dtype=str), until=str(pd.Timestamp(ORIGIN + 300 * int(until), unit="s")), **learned)
    print(f"{month}: learned from prices until {pd.Timestamp(ORIGIN + 300 * int(until), unit='s')}, {', '.join(f'{k} {v.shape}' for k, v in learned.items())}")


if __name__ == "__main__":
    {f.__name__: f for f in (prices, years, names, check, wrong, real, filled, older, back, final, plan)}[sys.argv[1]](*sys.argv[2:])
