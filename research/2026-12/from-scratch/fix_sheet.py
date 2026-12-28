"""The sheet of an analyst for the London fix: first what pushes the price, then the chart, the levels and the indicators. See PREREG_fix_sheet.md.

python3 fix_sheet.py years <dir of the m1 npz of cache.py> <news.csv of ../news/fetch.py>   2012 to 2020: every question, the count of yes, the same count at other hours
python3 fix_sheet.py judge <dir of the m1 npz> <fills.csv of fix_burst.py quotes>           2021 to 2024, real bid and ask, once
Needs TA-Lib. Everything on the sheet is known at 16:00:00 London."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import talib

from fix_burst import BEFORE, HOLD, LOT_FEE, SEEN, by_week, text, usual

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "news"))
PUSH, YES = 0.5, 4  # any rush of at least half its usual size; how many of the six must say yes
QUESTIONS = {
    "beyond the high or low of yesterday": lambda d: d["past"],
    "new high or low of the day": lambda d: d["extreme"],
    "RSI(14) of one hour over 65": lambda d: d["rsi"] > 65,
    "outside Bollinger(20, 2) of 15 minutes": lambda d: d["band"] > 1,
    "stochastic(14, 3) of four hours over 80": lambda d: d["stochastic"] > 80,
    "beyond EMA(50) of one hour": lambda d: d["average"] > 0,
}


def closed_candles(ms, high, low, close, width, at):
    """Candles of `width` minutes and the last one that has closed at each moment."""
    key = ms // (width * 60_000)
    a = np.flatnonzero(np.r_[True, np.diff(key) != 0])
    z = np.r_[a[1:], len(key)] - 1
    return np.maximum.reduceat(high, a), np.minimum.reduceat(low, a), close[z], np.searchsorted(key[a] * width * 60_000, at - width * 60_000, side="right") - 1


def sheet(folder, first, last, minute=960, news=None):
    days = pd.date_range(first, last, freq="B", tz="Europe/London")
    t, seven = ((days + pd.Timedelta(minutes=m)).as_unit("ms").asi8 for m in (minute, 420))
    rows = []
    for pair, cost in SEEN.items():
        z = np.load(Path(folder) / f"m1_{pair}.npz")
        ms, one = np.unique(z["ms"], return_index=True)
        O, H, L, C = (z[k][one] * (1e2 if pair == "USDJPY" else 1e4) for k in ("open", "high", "low", "close"))

        def known(at):
            i = np.maximum(np.searchsorted(ms, at) - 1, 0)
            return np.where((ms[i] < at) & (at - ms[i] <= 3_600_000), C[i], np.nan)

        def price(at):
            i = np.minimum(np.searchsorted(ms, at), len(ms) - 1)
            return np.where((ms[i] >= at) & (ms[i] - at < 300_000), O[i], np.nan)

        now, start = known(t), known(t - BEFORE * 60_000)
        rush = now - start
        up = np.sign(rush)
        toward = lambda x, middle=0.0: middle + up * (x - middle)  # as seen from the side the rush goes to
        d = pd.DataFrame({"pair": pair, "day": days.tz_localize(None), "rush": rush, "usual": usual(rush), "cost": cost})
        d["back"] = -up * (price(t + HOLD * 60_000) - price(t))
        a, b = np.searchsorted(ms, seven), np.searchsorted(ms, t - BEFORE * 60_000)
        far = np.array([(H[i:j].max() if s > 0 else L[i:j].min()) if j - i > 100 else np.nan for i, j, s in zip(a, b, up)])
        d["extreme"], d["way of the day"] = up * (now - far) > 0, up * (start - known(seven + 1)) > 0
        stamp = pd.to_datetime(ms, unit="ms", utc=True).tz_convert("America/New_York") + pd.Timedelta(hours=7)
        date = stamp.tz_localize(None).normalize().to_numpy().astype("datetime64[D]")
        a = np.flatnonzero(np.r_[True, date[1:] != date[:-1]])
        z = np.r_[a[1:], len(date)] - 1
        whole = z - a > 300
        high, low, close = np.maximum.reduceat(H, a)[whole], np.minimum.reduceat(L, a)[whole], C[z][whole]
        y = np.searchsorted(date[a][whole], d["day"].to_numpy().astype("datetime64[D]")) - 1  # the last finished day
        of = lambda x: np.where(y >= 60, x[np.maximum(y, 0)], np.nan)
        d["past"] = up * (now - np.where(up > 0, of(high), of(low))) > 0
        d["with 20 days"] = up * (now - of(talib.EMA(close, 20))) < 0
        d["strong trend"] = of(talib.ADX(high, low, close, 14)) > 25
        _, _, c, i = closed_candles(ms, H, L, C, 60, t)
        d["rsi"], d["average"] = toward(talib.RSI(c, 14)[i], 50), up * (c - talib.EMA(c, 50))[i]
        _, _, c, i = closed_candles(ms, H, L, C, 15, t)
        top, middle, _ = talib.BBANDS(c, 20, 2, 2)
        d["band"] = up * (now - middle[i]) / (top - middle)[i]
        h, l, c, i = closed_candles(ms, H, L, C, 240, t)
        d["stochastic"] = toward(talib.STOCH(h, l, c, 14, 3, 0, 3, 0)[0][i], 50)
        d["round"] = np.abs((now + 25) % 50 - 25) < 5
        if news is not None:
            release = np.sort(news.loc[news["Currency"].isin([pair[:3], pair[3:]]), "ms"].to_numpy())
            d["news before"] = np.searchsorted(release, t) > np.searchsorted(release, t - 75 * 60_000)
            d["news after"] = np.searchsorted(release, t + HOLD * 60_000) > np.searchsorted(release, t)
        rows.append(d[np.isfinite(rush) & np.isfinite(price(t)) & (up != 0)])
    d = pd.concat(rows, ignore_index=True)
    d["yes"] = sum(ask(d).astype(int) for ask in QUESTIONS.values())
    return d[d["rush"].abs() > PUSH * d["usual"]].assign(net=lambda x: x["back"] - x["cost"])


def years(folder, calendar):
    from releases import releases
    news = releases(calendar)
    news = news[news["Impact"].str.startswith("High")].assign(ms=lambda x: x["when"].dt.tz_localize(None).astype("datetime64[ms]").astype(np.int64))
    d = sheet(folder, "2012-01-02", "2020-12-31", news=news)
    say = lambda g: f"{len(g):,} {text(g['net'], g['day'])}"
    print(f"2012 to 2020, seven pairs, against the rush at 16:00 for two hours, net pips after assumed costs: {say(d)}")
    print("1. One question at a time: yes | no")
    others = {"trade goes with the average of 20 days": d["with 20 days"], "strong trend, ADX over 25": d["strong trend"], "high news in the 75 minutes before": d["news before"],
              "high news in the two hours after": d["news after"], "rush goes the way of the day": d["way of the day"], "within 5 pips of a round 00 or 50": d["round"]}
    for name, yes in [*((n, ask(d)) for n, ask in QUESTIONS.items()), *others.items()]:
        print(f"   {'*' if name in QUESTIONS else ' '} {name}: {say(d[yes])} | {say(d[~yes])}")
    print("2. How many of the six with a star say yes: all, 2012 to 2016, 2017 to 2020")
    old = d["day"].dt.year <= 2016
    for k in range(7):
        g = d["yes"] == k
        print(f"   {k}: {say(d[g])}, won {(d.loc[g, 'net'] > 0).mean():.0%} | {say(d[g & old])} | {say(d[g & ~old])}")
    print(f"3. The same sheet at other hours: 0 or 1 yes | {YES} or more")
    for minute in range(480, 1171, 30):
        g = d if minute == 960 else sheet(folder, "2012-01-02", "2020-12-31", minute)
        print(f"   {minute // 60:02d}:{minute % 60:02d} {say(g[g['yes'] <= 1])} | {say(g[g['yes'] >= YES])}")


def judge(folder, fills, first="2021-01-01", last="2024-12-31"):
    real = pd.read_csv(fills, parse_dates=["day"])
    real["pair"] = real["pair"].str.replace("_", "").str.upper()
    d = sheet(folder, "2020-01-01", last).merge(real[["pair", "day", "move", "spread", "price", "net", f"mid{HOLD}"]], on=["pair", "day"], suffixes=(" assumed", ""))
    d = d[d["day"].between(first, last) & (np.sign(d["move"]) == np.sign(d["rush"]))]
    d["net"] -= np.where(d["pair"] == "USDJPY", LOT_FEE * d["price"] / 100, LOT_FEE)
    show = lambda g: f"{len(g):,} trades, before costs {text(g[f'mid{HOLD}'], g['day'])}, net {text(g['net'], g['day'])}, won {(g['net'] > 0).mean():.0%}"
    print(f"{first} to {last}, five pairs, real bid and ask, commission {LOT_FEE} pip, two hours")
    for name, g in (("0 or 1 yes", d[d["yes"] <= 1]), ("2 or 3", d[d["yes"].between(2, 3)]), (f"{YES} or more", d[d["yes"] >= YES])):
        print(f"   {name}: {show(g)}")
    g = d[d["yes"] >= YES]
    by_year, by_pair = list(g.groupby(g["day"].dt.year)), list(g.groupby("pair"))
    for k, x in by_year + by_pair:
        print(f"      {k}: {show(x)}")
    m, t = by_week(g["net"].to_numpy(), g["day"].to_numpy())
    good = sum(x["net"].mean() > 0 for _, x in by_year), sum(x["net"].mean() > 0 for _, x in by_pair)
    print(f"   -> {'PASS' if m > 0 and t >= 2 and good[0] >= 3 and good[1] >= 4 else 'NOT PROVEN' if m > 0 else 'DOES NOT PAY'} (mean {m:+.2f}, t {t:.2f}, years up {good[0]} of {len(by_year)}, pairs up {good[1]} of {len(by_pair)})")


if __name__ == "__main__":
    {"years": years, "judge": judge}[sys.argv[1]](*sys.argv[2:])
