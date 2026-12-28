"""Moments with a cause in one account, at real bid and ask, every trade with a stop of 25 pips. See PREREG_moments.md.

Tokyo:  USDJPY on Japanese settlement days, bought at 09:00, turned one second before the fix of 09:55, closed at 11:00 (needs `pip install holidays`)
London: EURUSD against the rush into the fix of 16:00 (fix_burst.py), two hours
Sunday: EURUSD, GBPUSD, AUDUSD, USDJPY against the gap of the weekend (weekend_gap.py), one hour
Morning: the same four against a rush into 07:50 London, ten minutes before London opens, when it goes where Asia went, one hour

python3 moments.py fills <fills.csv>
python3 moments.py account <fills.csv> [first year] [last year] [moments, Tokyo,London,Sunday when not said]
python3 moments.py judge <fills.csv> <moment> <first year> <last year>"""
import datetime as dt
import sys

import holidays
import numpy as np
import pandas as pd

from fix_burst import BEFORE, LOT_FEE, OVER, by_week, text, usual
from fix_quotes import collect
from weekend_gap import FOUR, PIPS, SPREADS, early

STOP, RISK = 25, 0.01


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


def fills(target, first="2016-01", last="2024-12"):
    rows, seen, bank = [], set(), settlement_days(int(first[:4]), int(last[:4]))
    at = lambda day, clock, zone: pd.Timestamp(f"{day:%Y-%m-%d} {clock}", tz=zone).timestamp()

    def also(pair, month, sec, bid, ask):
        if pair not in FOUR or (pair, str(month)) in seen or not first <= str(month) <= last:
            return
        seen.add((pair, str(month)))
        pip = 0.01 if pair == "usd_jpy" else 0.0001

        def known(t):
            i = np.searchsorted(sec, t, side="right") - 1
            return (bid[i] + ask[i]) / 2 if i >= 0 and t - sec[i] <= 3600 else np.nan

        def trade(what, day, side, start, end, size=0.0, asia=True):
            i, j = np.searchsorted(sec, (start, end))
            if side == 0 or not np.isfinite(size) or j >= len(sec) or sec[i] - start > 60 or sec[j] - end > 60:
                return
            into, way = (ask[i], bid[i : j + 1]) if side > 0 else (bid[i], ask[i : j + 1])
            way = side * (way - into) / pip
            hit = np.flatnonzero(way <= -STOP)
            rows.append({"what": what, "pair": pair, "day": day.date(), "start": start, "side": side, "size": size, "spread": (ask[i] - bid[i]) / pip, "price": into,
                         "pips": way[hit[0]] if len(hit) else way[-1], "stopped": len(hit) > 0, "asia": asia})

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
            if pair == "usd_jpy" and day.date() in bank:
                opening, turn, close = (at(day, clock, "Asia/Tokyo") for clock in ("09:00:01", "09:54:59", "11:00:01"))
                trade("Tokyo", day, 1, opening, turn)
                trade("Tokyo", day, -1, turn, close)

    early(also, first, last)
    collect("/dev/null", also)
    pd.DataFrame(rows).to_csv(target, index=False)


def chosen(source, first, last, moments):
    """The trades that the rules ask for, in pips after spread and commission."""
    r = pd.read_csv(source, parse_dates=["day"]).sort_values("start", kind="stable")
    r = r[r["what"].isin(moments) & (r["day"].dt.year <= int(last))]
    r["usual"] = r.groupby(["what", "pair"])["size"].transform(lambda size: usual(size.to_numpy()))
    rush = r["size"] > OVER * r["usual"]
    r = r[(r["what"] == "Tokyo") | ((r["what"] == "London") & rush) | ((r["what"] == "Morning") & rush & r["asia"])
          | ((r["what"] == "Sunday") & (r["size"] > PIPS) & (r["size"] > SPREADS * r["spread"]))]
    r = r.assign(pips=r["pips"] - np.where(r["pair"] == "usd_jpy", LOT_FEE * r["price"] / 100, LOT_FEE), year=r["day"].dt.year)
    return r[r["year"] >= int(first)]


def account(source, first=2016, last=2024, moments="Tokyo,London,Sunday"):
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
    r = chosen(source, first, last, [moment])
    line = lambda g: f"{len(g)} trades, net {text(g['pips'], g['day'])}, won {(g['pips'] > 0).mean():.0%}, stopped {g['stopped'].mean():.0%}, spread {g['spread'].median():.1f}"
    print(f"{moment} {first} to {last}, real bid and ask, commission {LOT_FEE} pip, stop {STOP} pips: {line(r)}")
    by_year, by_pair = list(r.groupby("year")), list(r.groupby("pair"))
    for k, g in by_year + by_pair:
        print(f"   {k}: {line(g)}")
    m, t = by_week(r["pips"].to_numpy(), r["day"].to_numpy())
    good = sum(g["pips"].mean() > 0 for _, g in by_year), sum(g["pips"].mean() > 0 for _, g in by_pair)
    print(f"   -> {'PASS' if m > 0 and t >= 2 and good[0] >= len(by_year) - 1 and good[1] >= 3 else 'NOT PROVEN' if m > 0 else 'DOES NOT PAY'} (mean {m:+.2f}, t {t:.2f}, years up {good[0]} of {len(by_year)}, pairs up {good[1]} of {len(by_pair)})")


if __name__ == "__main__":
    {"fills": fills, "account": account, "judge": judge}[sys.argv[1]](*sys.argv[2:])
