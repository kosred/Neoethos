"""Moments with a cause in one account, at real bid and ask, every trade with a stop of 25 pips. See PREREG_moments.md.

Tokyo:  USDJPY on Japanese settlement days, bought at 09:00, turned one second before the fix of 09:55, closed at 11:00 (needs `pip install holidays`)
TokyoAsked: the same with two questions first. Bought only when the price has not already risen since New York closed, sold only when it has risen
        over the last five days or the month is in its last week
London: EURUSD against the rush into the fix of 16:00 (fix_burst.py), two hours
Sunday: EURUSD, GBPUSD, AUDUSD, USDJPY against the gap of the weekend (weekend_gap.py), one hour
Morning: the same four against a rush into 07:50 London, ten minutes before London opens, when it goes where Asia went, one hour
MonthIn, MonthBack: EURUSD, GBPUSD, AUDUSD on the last open day of the month, bought at 15:00 London when US stocks rose at least 1% in the month, sold when they
        fell, turned at 16:02 when the window of the fix has closed, closed at 18:00 (month_hour.py)

python3 moments.py fills <fills.csv> [index cache of month_end.py, for the month end]
python3 moments.py account <fills.csv> [first year] [last year] [moments, TokyoAsked,London,Sunday when not said]
python3 moments.py judge <fills.csv> <moment, or some with commas> <first year> <last year>
python3 moments.py old <usdjpy/ticks.parquet of huggingface.co/datasets/elthariel/histdata_fx_1m>   the two questions of Tokyo in 2003 to June 2015, minute prices
python3 moments.py older                                                                           London and Sunday in 2005 to 2011, minute prices"""
import datetime as dt
import sys

import holidays
import numpy as np
import pandas as pd

from fix_burst import BEFORE, LOT_FEE, OVER, SEEN, by_week, text, usual
from fix_quotes import collect
from month_hour import LEAST, held, minutes, month_ends, open_days, stocks
from weekend_gap import FOUR, PIPS, SPREADS, early

STOP, RISK = 25, 0.01
OLD = "2003-01-01", "2015-06-30"  # the years of `old`


def settlement_days(first, last):
    """The 5th, 10th, ... of the month, moved back to the last day on which Japanese banks are open."""
    japan, days = holidays.country_holidays("JP", years=range(first, last + 2)), set()
    closed = lambda d: d.weekday() > 4 or d in japan or (d.month, d.day) in {(1, 1), (1, 2), (1, 3), (12, 31)}
    for d in pd.date_range(f"{first}-01-01", f"{last}-12-31"):
        if d.day % 5 == 0:
            d = d.date()
            while closed(d):
                d -= dt.timedelta(1)
            days.add(d)
    return days


def fills(target, cache=None, first="2016-01", last="2024-12", sealed=True):
    rows, seen, bank, pushed = [], set(), settlement_days(int(first[:4]), int(last[:4])), {}
    if cache:
        days = open_days(int(first[:4]) - 1, int(last[:4]))
        ends = month_ends(days)[1:]
        pushed = dict(zip(ends.date, stocks(cache, days, ends)))
    at = lambda day, clock, zone: pd.Timestamp(f"{day:%Y-%m-%d} {clock}", tz=zone).timestamp()

    def also(pair, month, sec, bid, ask):
        if pair not in FOUR or (pair, str(month)) in seen or not first <= str(month) <= last:
            return
        seen.add((pair, str(month)))
        pip = 0.01 if pair == "usd_jpy" else 0.0001

        def known(t):
            i = np.searchsorted(sec, t, side="right") - 1
            return (bid[i] + ask[i]) / 2 if i >= 0 and t - sec[i] <= 3600 else np.nan

        def trade(what, day, side, start, end, size=0.0, asia=True, night=np.nan):
            i, j = np.searchsorted(sec, (start, end))
            if side == 0 or not np.isfinite(size) or j >= len(sec) or sec[i] - start > 60 or sec[j] - end > 60:
                return
            into, way = (ask[i], bid[i : j + 1]) if side > 0 else (bid[i], ask[i : j + 1])
            way = side * (way - into) / pip
            hit = np.flatnonzero(way <= -STOP)
            rows.append({"what": what, "pair": pair, "day": day.date(), "start": start, "side": side, "size": size, "spread": (ask[i] - bid[i]) / pip, "price": into,
                         "pips": way[hit[0]] if len(hit) else way[-1], "stopped": len(hit) > 0, "asia": asia, "night": night})

        for day in pd.date_range(month.start_time, month.end_time.normalize()):
            if day.dayofweek == 6:
                start, friday = at(day, "17:05:01", "America/New_York"), at(day - pd.Timedelta(days=2), "16:45", "America/New_York")
                i = np.searchsorted(sec, start)
                gap = ((bid[i] + ask[i]) / 2 - known(friday)) / pip if i < len(sec) else np.nan
                trade("Sunday", day, -np.sign(gap), start, start + 3600, abs(gap))
            elif day.dayofweek < 5:
                early_on = at(day, "07:50", "Europe/London")
                rush, night = (known(early_on) - known(early_on - BEFORE * 60)) / pip, known(at(day, "06:45", "Europe/London")) - known(at(day, "00:00", "Europe/London"))
                trade("Morning", day, -np.sign(rush), early_on + 1, early_on + 3601, abs(rush), np.sign(rush) == np.sign(night))
            if day.dayofweek < 5 and pair == "eur_usd":
                fix = at(day, "16:00", "Europe/London")
                rush = (known(fix) - known(fix - BEFORE * 60)) / pip
                trade("London", day, -np.sign(rush), fix + 1, fix + 7201, abs(rush))
            if pair != "usd_jpy" and day.date() in pushed:
                month = pushed[day.date()]
                before, fixed, over = (at(day, clock, "Europe/London") for clock in ("15:00:01", "16:02", "18:00:01"))
                trade("MonthIn", day, np.sign(month), before, fixed, abs(month))
                trade("MonthBack", day, -np.sign(month), fixed, over, abs(month))
            if pair == "usd_jpy" and day.dayofweek < 5:
                rows.append({"what": "Close", "pair": pair, "day": day.date(), "start": at(day, "17:00", "America/New_York"), "price": known(at(day, "17:00", "America/New_York"))})
            if pair == "usd_jpy" and day.date() in bank:
                opening, turn, close = (at(day, clock, "Asia/Tokyo") for clock in ("09:00:01", "09:54:59", "11:00:01"))
                night = (known(opening) - known(at(day - pd.offsets.BDay(1), "16:45", "America/New_York"))) / pip
                trade("Tokyo", day, 1, opening, turn, night=night)
                trade("Tokyo", day, -1, turn, close, night=night)

    if sealed:
        early(also, first, last)
    collect("/dev/null", also, **({} if sealed else {"months": (first, last), "pairs": ["usd_jpy"], "sealed": False}))
    pd.DataFrame(rows).to_csv(target, index=False)


def asked(side, night, five, day):
    """The two questions of Tokyo, for a purchase before the fix and for a sale after it."""
    return np.where(side > 0, night <= 0, (five > 0) | (day.dt.day >= 25))


def mirror(source, last):
    """Minute prices of one pair until `last` from a file of huggingface.co/datasets/elthariel/histdata_fx_1m: (seconds, open, close). What comes later is never read."""
    import pyarrow.parquet as pq

    end = pd.Timestamp(last, tz="UTC") + pd.Timedelta(days=1)
    z = pq.read_table(source, columns=["ts", "open", "close"], filters=[("ts", "<", end.to_pydatetime())]).to_pandas().sort_values("ts")
    # The file takes New York's clock for winter time all year: without this the payroll minute of every summer sits at 09:30
    clock = (z["ts"].dt.tz_localize(None) - pd.Timedelta(hours=5)).dt.tz_localize("America/New_York", ambiguous="NaT", nonexistent="NaT")
    z, sec = z[clock.notna()], clock.dropna().dt.tz_convert("UTC").dt.as_unit("s").astype("int64").to_numpy()
    return sec, z["open"].to_numpy(), z["close"].to_numpy()


def old(source, cost=1.1):
    """Trades that the questions allow beside those they cut, in years that had never been looked at."""
    sec, opened, closed = mirror(source, OLD[1])
    opened, closed = opened * 100, closed * 100
    days = pd.bdate_range(*OLD)
    at = lambda day, hhmm, zone: pd.DatetimeIndex([pd.Timestamp(f"{d:%Y-%m-%d} {hhmm}", tz=zone) for d in day]).as_unit("s").asi8

    def known(t, late):
        i = np.searchsorted(sec, t) - 1  # the last minute that has closed
        return np.where((i >= 0) & (t - sec[i] <= late), closed[i], np.nan)

    def price(t):
        i = np.minimum(np.searchsorted(sec, t), len(sec) - 1)
        return np.where((sec[i] >= t) & (sec[i] - t <= 180), opened[i], np.nan)

    close = pd.Series(known(at(days, "17:00", "America/New_York"), 3600), days)
    bank = settlement_days(days[0].year, days[-1].year)
    d = pd.DataFrame({"day": [x for x in days if x.date() in bank]})
    opening, turn, out = (at(d["day"], hhmm, "Asia/Tokyo") for hhmm in ("09:00", "09:55", "11:00"))
    d["night"] = price(opening) - known(at(d["day"] - pd.offsets.BDay(1), "16:45", "America/New_York"), 3600)
    d["five"] = d["day"].map((close - close.shift(5)).shift(1))
    fix = known(turn, 180)
    r = pd.concat([d.assign(side=1, pips=fix - price(opening) - cost), d.assign(side=-1, pips=fix - price(out) - cost)]).dropna()
    r["yes"] = asked(r["side"], r["night"], r["five"], r["day"])
    print(f"Tokyo, settlement days {OLD[0]} to {OLD[1]}, minute prices, {cost} pips of costs per trade, no stop")
    print(f"   every trade, before any question: {len(r)}, {text(r['pips'], r['day'])}, won {(r['pips'] > 0).mean():.0%}, years up {(r.groupby(r['day'].dt.year)['pips'].mean() > 0).sum()} of {r['day'].dt.year.nunique()}")
    late = r["day"] >= days[len(days) // 2]
    for name, g in [("both", r), ("purchase before the fix", r[r["side"] > 0]), ("sale after the fix", r[r["side"] < 0]), ("both, first half", r[~late]), ("both, second half", r[late])]:
        yes, no = g[g["yes"]], g[~g["yes"]]
        gap = yes["pips"].mean() - no["pips"].mean()
        part = np.where(g["yes"], (g["pips"] - yes["pips"].mean()) / len(yes), -(g["pips"] - no["pips"].mean()) / len(no))
        t = gap / np.sqrt((pd.Series(part).groupby(g["day"].to_numpy()).sum() ** 2).sum())
        print(f"   {name}: allowed {len(yes)}, {text(yes['pips'], yes['day'])}, won {(yes['pips'] > 0).mean():.0%} | cut {len(no)}, {text(no['pips'], no['day'])}, won {(no['pips'] > 0).mean():.0%} | difference {gap:+.2f} (t {t:+.1f})")
        if name == "both":
            verdict = "DOES NOT HOLD" if gap <= 0 else "HOLDS" if t >= 2 else "WEAK"
    print(f"   -> {verdict}")


def older(first=2005, last=2011, opening=3.3):
    """London and Sunday in years that had never been looked at. `opening` is the spread of Sunday evening that is assumed, as it was in 2016 to 2020."""
    names = {p.replace("_", "").upper(): 100 if p == "usd_jpy" else 10_000 for p in FOUR}
    prices = {p: (ms, x * names[p]) for p, (ms, x) in minutes(names, f"{first - 1}-10", f"{last}-12").items()}

    def price(pair, days, clock, zone):
        ms, x = prices[pair]
        t = pd.DatetimeIndex([pd.Timestamp(f"{d:%Y-%m-%d} {clock}", tz=zone) for d in days]).as_unit("ms").asi8
        i = np.minimum(np.searchsorted(ms, t), len(ms) - 1)
        return np.where((ms[i] >= t) & (ms[i] - t < 300_000), x[i], np.nan)

    print(f"{first} to {last}, minute prices of another source, assumed costs, no stop")
    days, at = pd.bdate_range(f"{first - 1}-10-01", f"{last}-12-31"), lambda clock: price("EURUSD", days, clock, "Europe/London")
    rush = at("16:00") - at("15:50")
    d = pd.DataFrame({"day": days, "rush": rush, "gross": -np.sign(rush) * (at("18:00") - at("16:00"))})
    d = d[(np.abs(rush) > OVER * usual(rush)) & (d["day"].dt.year >= first)].dropna()
    net = d["gross"] - SEEN["EURUSD"]
    print(f"   London, EURUSD against the rush: before costs {text(d['gross'], d['day'])}, won {(net > 0).mean():.0%}, years up {(net.groupby(d['day'].dt.year).mean() > 0).sum()} of {d['day'].dt.year.nunique()} -> {held(net, d['day'])}")
    sundays, rows = pd.date_range(f"{first}-01-02", f"{last}-12-31", freq="W-SUN"), []
    for pair in names:
        friday, now, later = price(pair, sundays - pd.Timedelta(days=2), "16:45", "America/New_York"), *(price(pair, sundays, c, "America/New_York") for c in ("17:05", "18:05"))
        rows.append(pd.DataFrame({"pair": pair, "day": sundays, "size": np.abs(now - friday), "gross": -np.sign(now - friday) * (later - now)}).dropna())
    d = pd.concat(rows)
    print("   Sunday, the way back in an hour by the size of the gap, before costs: " + ", ".join(f"{a} to {b} pips {text(g['gross'], g['day'])} of {len(g)}" for a, b in ((0, 5), (5, 10), (10, 20), (20, 40), (40, 999)) for g in [d[d["size"].between(a, b, inclusive="right")]]))
    d = d[d["size"] > SPREADS * opening]
    net = d["gross"] - opening - LOT_FEE
    print(f"   Sunday, gaps over {SPREADS * opening:.0f} pips: before costs {text(d['gross'], d['day'])}, won {(net > 0).mean():.0%}, years up {(net.groupby(d['day'].dt.year).mean() > 0).sum()} of {d['day'].dt.year.nunique()} -> {held(net, d['day'])}")


def chosen(source, first, last, moments):
    """The trades that the rules ask for, in pips after spread and commission."""
    r = pd.read_csv(source, parse_dates=["day"]).sort_values("start", kind="stable")
    close = r[r["what"] == "Close"].set_index("day")["price"]
    r["five"] = r["day"].map((close - close.shift(5)).shift(1))  # the five days before today
    r["good"] = asked(r["side"], r["night"], r["five"], r["day"]) | ("TokyoAsked" not in moments)
    r = r[r["what"].isin([m.replace("Asked", "") for m in moments]) & (r["day"].dt.year <= int(last))]
    r["usual"] = r.groupby(["what", "pair"])["size"].transform(lambda size: usual(size.to_numpy()))
    rush = r["size"] > OVER * r["usual"]
    r = r[((r["what"] == "Tokyo") & r["good"]) | (r["what"].str.startswith("Month") & (r["size"] >= LEAST)) | ((r["what"] == "London") & rush) | ((r["what"] == "Morning") & rush & r["asia"])
          | ((r["what"] == "Sunday") & (r["size"] > PIPS) & (r["size"] > SPREADS * r["spread"]))]
    r = r.assign(pips=r["pips"] - np.where(r["pair"] == "usd_jpy", LOT_FEE * r["price"] / 100, LOT_FEE), year=r["day"].dt.year)
    return r[r["year"] >= int(first)]


def account(source, first=2016, last=2024, moments="TokyoAsked,London,Sunday"):
    r = chosen(source, first, last, moments.split(","))

    def show(name, g, a, b):
        g = g[g["year"].between(a, b)]
        day = (g.groupby("day")["pips"].sum() * RISK / STOP).reindex(pd.date_range(f"{a}-01-01", f"{b}-12-31"), fill_value=0)
        money, month = (1 + day).cumprod(), (1 + day).groupby([day.index.year, day.index.month]).prod() - 1
        m, t = by_week(g["pips"].to_numpy(), g["day"].to_numpy())
        print(f"   {name} {a}-{b}: {len(g) / (b - a + 1):.0f} trades a year, {m:+.2f} pip each (t {t:+.1f}), won {(g['pips'] > 0).mean():.0%}, stopped {g['stopped'].mean():.0%}, {g['pips'].sum() / (b - a + 1):+.0f} pips a year; "
              f"{RISK:.0%} of the account on a stop: {month.mean():+.2%} a month, months up {(month > 0).mean():.0%}, worst {month.min():+.1%}, deepest fall {(1 - money / money.cummax()).max():.0%}, yearly Sharpe {day.mean() / day.std() * np.sqrt(365):.2f}")

    print(f"stop {STOP} pips, real bid and ask, commission {LOT_FEE} pip")
    for name, g in [("all", r)] + list(r.groupby("what")):
        for a, b in ((2016, 2020), (2021, 2024)):
            if g["year"].between(a, b).any():
                show(name, g, a, b)
    print("   pips by year: " + ", ".join(f"{y} {v:+.0f}" for y, v in r.groupby("year")["pips"].sum().items()))


def judge(source, moment, first, last):
    r = chosen(source, first, last, moment.split(","))
    line = lambda g: f"{len(g)} trades, net {text(g['pips'], g['day'])}, won {(g['pips'] > 0).mean():.0%}, stopped {g['stopped'].mean():.0%}, spread {g['spread'].median():.1f}"
    print(f"{moment} {first} to {last}, real bid and ask, commission {LOT_FEE} pip, stop {STOP} pips: {line(r)}")
    by_year, by_pair, by_moment = (list(r.groupby(k)) for k in ("year", "pair", "what"))
    for k, g in by_year + by_pair + by_moment * (len(by_moment) > 1):
        print(f"   {k}: {line(g)}")
    m, t = by_week(r["pips"].to_numpy(), r["day"].to_numpy())
    good = sum(g["pips"].mean() > 0 for _, g in by_year), sum(g["pips"].mean() > 0 for _, g in by_pair)
    whole = all(g["pips"].mean() > 0 for _, g in by_moment)
    print(f"   -> {'PASS' if m > 0 and t >= 2 and good[0] >= len(by_year) - 1 and good[1] >= len(by_pair) - 1 and whole else 'NOT PROVEN' if m > 0 else 'DOES NOT PAY'} (mean {m:+.2f}, t {t:.2f}, years up {good[0]} of {len(by_year)}, pairs up {good[1]} of {len(by_pair)})")


if __name__ == "__main__":
    {"fills": fills, "account": account, "judge": judge, "old": old, "older": older}[sys.argv[1]](*sys.argv[2:])
