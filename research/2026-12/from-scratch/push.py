"""A push of ten minutes that comes back: where it is, how much of it is left after 2020, and which indicators point at it.

python3 push.py get <folder>       five-minute candles of 22 pairs, 2005 to 2024, from the public minute files that month_hour.py reads
python3 push.py changed <folder>   what changed after 2020
python3 push.py stack <folder>     the indicators one behind the other at the London fix (needs TA-Lib)

Middle prices, and what a trade costs is assumed per pair (COST). All twenty years were open when the questions were chosen: a look, not a test."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from month_hour import minutes
from open_calendar import month_ends, open_days, settlement_days

# Basis points there and back: a raw spread of London's afternoon and a commission of 6.5 dollars per lot
COST = {"EURGBP": 1.1, "EURCHF": 1.2, "EURJPY": 1.0, "GBPJPY": 1.0, "AUDJPY": 1.7, "NZDJPY": 2.2, "CADJPY": 1.6, "EURAUD": 1.15, "EURNZD": 1.5, "EURCAD": 1.2, "GBPAUD": 1.1, "GBPCHF": 1.4,
        "GBPCAD": 1.2, "AUDNZD": 1.9, "AUDCAD": 1.8, "EURUSD": 0.9, "GBPUSD": 0.9, "AUDUSD": 1.6, "NZDUSD": 2.2, "USDJPY": 0.85, "USDCHF": 1.2, "USDCAD": 1.0}
CROSSES, DOLLAR = [p for p in COST if "USD" not in p], ["EURUSD", "GBPUSD", "AUDUSD", "NZDUSD", "USDJPY"]
START, STEP = int(pd.Timestamp("2005-01-01", tz="UTC").timestamp()), 300
SLOTS = (int(pd.Timestamp("2025-01-01", tz="UTC").timestamp()) - START) // STEP
YEARS = [(2005, 2008), (2009, 2012), (2013, 2016), (2017, 2020), (2021, 2022), (2023, 2024)]
DAYS = pd.bdate_range("2005-01-03", "2024-12-31")
YEAR = DAYS.year.to_numpy()


def get(folder):
    for pair in COST:
        ms, *price = minutes([pair], "2005-01", "2024-12", ("open", "high", "low", "close"))[pair]
        slot = (ms // 1000 - START) // STEP
        a = np.flatnonzero(np.r_[True, np.diff(slot) != 0])
        z = np.r_[a[1:], len(slot)] - 1
        candles = np.full((SLOTS, 4), np.nan, "f4")
        candles[slot[a]] = np.stack([price[0][a], np.maximum.reduceat(price[1], a), np.minimum.reduceat(price[2], a), price[3][z]], 1)
        np.save(Path(folder) / f"{pair}.npy", candles)
        print(pair, f"{np.isfinite(candles[:, 0]).mean():.1%}", flush=True)


class Market:
    def __init__(self, folder):
        self.folder, self.kept = Path(folder), {}

    def candles(self, pair):
        if pair not in self.kept:
            self.kept[pair] = np.load(self.folder / f"{pair}.npy").astype(float)
        return self.kept[pair]

    def price(self, pair, minute, zone="Europe/London", days=DAYS):
        """Basis points: the first price from that minute of the day on, at most ten minutes old when that slot is empty."""
        slot = ((days.tz_localize(zone) + pd.Timedelta(minutes=minute)).as_unit("s").asi8 - START) // STEP
        x = self.candles(pair)[:, 0]
        return np.log(pd.DataFrame([x[np.clip(slot - k, 0, SLOTS - 1)] for k in range(3)]).bfill().to_numpy()[0]) * 1e4

    def back(self, pair, minute, push, ahead, over=1.5, zone="Europe/London"):
        """What came back after a push over `over` times its usual size (40 days), for each number of minutes in `ahead`."""
        now = self.price(pair, minute, zone)
        move = now - self.price(pair, minute - push, zone)
        side = np.where(np.abs(move) > over * usual(move), -np.sign(move), np.nan)
        return [side * (self.price(pair, minute + h, zone) - now) for h in ahead]


def usual(x):
    return pd.Series(np.abs(x)).rolling(40, min_periods=15).mean().shift(1).to_numpy()


def by_years(columns):
    """Mean of each period over the given series."""
    return " ".join(f"{np.nanmean([c[(YEAR >= a) & (YEAR <= b)] for c in columns]):+6.2f}" for a, b in YEARS)


def changed(folder):
    m, head = Market(folder), " ".join(f"{a % 100:02d}-{b % 100:02d}".rjust(6) for a, b in YEARS)

    def crowd(pairs, minute, zone, keep, years):
        """The ten minutes into the fix against the ten-minute moves around them: 1.00 when nobody has to trade then."""
        size = lambda pair, start: np.abs(m.price(pair, start + 10, zone) - m.price(pair, start, zone))
        found = []
        for a, b in years:
            q = keep & (YEAR >= a) & (YEAR <= b)
            found.append(np.mean([np.nanmean(size(p, minute - 10)[q]) / np.mean([np.nanmean(size(p, minute + k)[q]) for k in (-40, -30, -20, 10, 20, 30)]) for p in pairs]))
        return " ".join(f"{x:.2f}" for x in found)

    last, bank, single = DAYS.isin(month_ends(open_days(2005, 2024))), np.array([d.date() in settlement_days(2005, 2024) for d in DAYS]), YEARS[:4] + [(y, y) for y in range(2021, 2025)]
    print("1. Are the orders still at the fix? 2005-08, 09-12, 13-16, 17-20, 2021, 2022, 2023, 2024")
    print(f"   London 16:00, five dollar pairs, ordinary days  {crowd(DOLLAR, 960, 'Europe/London', ~last, single)}")
    print(f"   London 16:00, last day of the month             {crowd(DOLLAR, 960, 'Europe/London', last, single)}")
    print(f"   Tokyo 09:55, USDJPY, settlement days            {crowd(['USDJPY'], 595, 'Asia/Tokyo', bank, single)}")
    print(f"   Tokyo 09:55, USDJPY, other days                 {crowd(['USDJPY'], 595, 'Asia/Tokyo', ~bank, single)}")
    print(f"2. What comes back, fifteen crosses without the dollar, basis points before costs{'':9}{head}")
    for name, marks in (("London fix", [960]), ("every half hour 07:00 to 19:00", range(420, 1141, 30))):
        for push in (10, 30):
            back = [m.back(p, k, push, (5, 10, 30, 120)) for p in CROSSES for k in marks]
            for i, h in enumerate((5, 10, 30, 120)):
                print(f"   {name}, push of {push}, after {h:3d} minutes".ljust(82), by_years([b[i] for b in back]))
    print(f"3. Did the hour move? The same crosses, push of 10, back within 10{'':23}{head}")
    for k in (900, 930, 940, 945, 950, 955, 960, 965, 970, 975, 990, 1020):
        print(f"   {k // 60}:{k % 60:02d}".ljust(82), by_years([m.back(p, k, 10, (10,))[0] for p in CROSSES]))
    fix, fee = np.array([m.price("USDJPY", 595, "Asia/Tokyo")]), 0.85
    print(f"4. Tokyo, USDJPY sold at 09:55 on settlement days{'':40}{head}")
    for h in (5, 10, 20, 35):
        print(f"   after {h:2d} minutes, before costs of {fee}".ljust(82), by_years([np.where(bank, fix[0] - m.price("USDJPY", 595 + h, "Asia/Tokyo"), np.nan)]))


def stack(folder):
    import talib

    np.seterr(divide="ignore", invalid="ignore")  # candles in which nothing moved
    m, rows = Market(folder), []
    at = ((DAYS.tz_localize("Europe/London") + pd.Timedelta(hours=16)).as_unit("s").asi8 - START) // STEP
    for pair in COST:
        x = m.candles(pair)
        now, move = m.price(pair, 960), m.price(pair, 960) - m.price(pair, 950)
        up, d = np.sign(move), {"pair": pair, "day": DAYS, "rush": np.abs(move), "ratio": np.abs(move) / usual(move)}
        for h in (10, 120):
            d[f"after {h}"] = -up * (m.price(pair, 960 + h) - now) - COST[pair]
        for name, width in (("m5", 1), ("h4", 48)):
            part = pd.DataFrame(x, columns=list("ohlc")).groupby(np.arange(SLOTS) // width).agg({"o": "first", "h": "max", "l": "min", "c": "last"}).dropna()
            o, h, l, c = (part[k].to_numpy() for k in "ohlc")
            i = np.searchsorted(part.index.to_numpy(), at // width) - 1  # the last candle that has closed
            if name == "m5":
                size = talib.SMA(talib.TRANGE(h, l, c), 20)
                d["direct"] = (np.abs(c - np.r_[np.full(10, np.nan), c[:-10]]) / talib.SUM(np.abs(np.r_[np.nan, np.diff(c)]), 10))[i]
                d["ahead"], d["bodies"] = up * ((c - talib.EMA(c, 10)) / size)[i], up * talib.SMA((c - o) / np.maximum(h - l, 1e-9), 10)[i]
            else:
                top, middle, _ = talib.BBANDS(c, 20, 2, 2)
                for key, v in (("cci", talib.CCI(h, l, c, 20)), ("band", (c - middle) / (top - middle)), ("stochastic", talib.STOCH(h, l, c, 14, 3, 0, 3, 0)[0] - 50), ("rsi", talib.RSI(c, 14) - 50)):
                    d[key] = up * v[i]
        rows.append(pd.DataFrame(d))
    r = pd.concat(rows, ignore_index=True)
    r = r[r["ratio"] > 1].reset_index(drop=True)
    rank = lambda *names: sum(r.groupby("pair")[n].rank(pct=True) for n in names) / len(names)
    big, straight, stretched = rank("ratio", "rush"), rank("direct", "ahead", "bodies"), rank("cci", "band", "stochastic", "rsi")
    whole = (big + straight + stretched).groupby(r["pair"]).rank(pct=True)
    print("London fix, 22 pairs, against the push of ten minutes, basis points after the assumed costs, share that won. " + " | ".join(f"{a}-{b}" for a, b in YEARS))
    steps = (("every push over its usual size", big > 0), ("and it ran straight on the 5 minute chart, upper third", straight > 2 / 3), ("or the 4 hour chart is stretched that way, upper third", stretched > 2 / 3),
             ("or the 4 hour chart is against it, lower third", stretched < 1 / 3), ("size, straight and stretched together, best fifth", whole > 0.8), ("the best tenth", whole > 0.9))
    for h in (10, 120):
        print(f"   out after {h} minutes")
        for name, q in steps:
            found = []
            for a, b in YEARS:
                g = r[q & r["day"].dt.year.between(a, b)].dropna(subset=[f"after {h}"])
                v = g[f"after {h}"]
                error = np.sqrt(((v - v.mean()).groupby(g["day"]).sum() ** 2).sum()) / len(v)
                found.append(f"{v.mean():+.2f} (t {v.mean() / error:+.1f}) {(v > 0).mean():.0%}")
            print(f"      {name:58s} " + " | ".join(found))


if __name__ == "__main__":
    {"get": get, "changed": changed, "stack": stack}[sys.argv[1]](sys.argv[2])
