"""The pre-registered month-end hedging test (PREREG_month_end.md).

python3 month_end.py <folder with m1_*.npz of cache.py> <index-cache-dir>
"""
import datetime as dt, json, sys, urllib.parse, urllib.request
from pathlib import Path
from zoneinfo import ZoneInfo
import numpy as np

LON, UTC = ZoneInfo("Europe/London"), dt.timezone.utc
INDEX = {"USD": "^GSPC", "EUR": "^GDAXI", "GBP": "^FTSE", "JPY": "^N225", "AUD": "^AXJO", "CAD": "^GSPTSE", "CHF": "^SSMI", "NZD": "^NZ50"}
COST = {"EURUSD": 1.0, "GBPUSD": 1.4, "AUDUSD": 1.2, "NZDUSD": 1.6, "USDJPY": 1.1, "USDCHF": 1.35, "USDCAD": 1.45}
stamp = lambda y, m, d: int(dt.datetime(y, m, d, tzinfo=UTC).timestamp())


def closes(cache, symbol, first=dt.date(2011, 12, 1), last=dt.date(2024, 12, 31)):
    target = cache / f"{symbol.strip('^')}{'' if first.year == 2011 else f'_{first.year}'}.json"
    if not target.exists():
        url = f"https://query1.finance.yahoo.com/v8/finance/chart/{urllib.parse.quote(symbol)}?period1={stamp(*first.timetuple()[:3])}&period2={stamp(*last.timetuple()[:3])}&interval=1d"
        body = urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=60).read()
        r = json.loads(body)["chart"]["result"][0]
        zone = ZoneInfo(r["meta"]["exchangeTimezoneName"])
        rows = [
            (str(dt.datetime.fromtimestamp(t, zone).date()), c)
            for t, c in zip(r["timestamp"], r["indicators"]["quote"][0]["close"])
            if c
        ]
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(rows))
    return {dt.date.fromisoformat(d): c for d, c in json.loads(target.read_text())}


def last_before(series, day):
    """The latest close on or before `day`, at most five days old."""
    for back in range(6):
        if day - dt.timedelta(back) in series:
            return series[day - dt.timedelta(back)]
    return None


def workday(day, step):
    day += dt.timedelta(step)
    while day.weekday() > 4:
        day += dt.timedelta(step)
    return day


def main():
    index = {c: closes(Path(sys.argv[2]), s) for c, s in INDEX.items()}
    bars = {}
    for pair in COST:
        z = np.load(Path(sys.argv[1]) / f"m1_{pair}.npz")
        bars[pair] = z["ms"], z["open"]
    months, table, skipped = [], [], 0
    for y in range(2012, 2025):
        for m in range(1, 13):
            end = workday(dt.date(y + m // 12, m % 12 + 1, 1), -1)
            before, known = workday(end, -1), workday(workday(end, -1), -1)
            base = workday(dt.date(y, m, 1), -1)
            row = []
            for pair, cost in COST.items():
                ms, price = bars[pair]
                at = [int(dt.datetime(d.year, d.month, d.day, 16, tzinfo=LON).timestamp() * 1000) for d in (before, end)]
                i, j = np.searchsorted(ms, at)
                coin = pair.replace("USD", "")
                quotes = [last_before(index[c], d) for c in ("USD", coin) for d in (base, known)]
                if j >= len(ms) or ms[i] - at[0] > 900_000 or ms[j] - at[1] > 900_000 or None in quotes:
                    row.append(np.nan)
                    skipped += 1
                    continue
                lead = quotes[1] / quotes[0] - quotes[3] / quotes[2]
                side = np.sign(lead) * (1 if pair.endswith("USD") else -1)
                pip = 0.01 if "JPY" in pair else 0.0001
                row.append((side * (price[j] - price[i]) - cost * pip) / price[i] * 1e4)
            months.append(y)
            table.append(row)
    table, months = np.array(table), np.array(months)
    # The broken weeks of late 2014 leave two months without any pair.
    empty = np.isnan(table).all(1)
    whole = np.where(empty, np.nan, np.nansum(table, 1) / np.maximum((~np.isnan(table)).sum(1), 1))
    t = lambda x: x.mean() / x.std(ddof=1) * np.sqrt(len(x))
    show = lambda x: f"{len(x):3d} months, net {x.mean():+6.2f} bp a month, t {t(x):+.2f}, won {np.mean(x > 0):.0%}"
    ok = ~np.isnan(whole)
    print("skipped pair-months:", skipped)
    print("all        ", show(whole[ok]))
    print("2012-2018  ", show(whole[ok & (months <= 2018)]))
    print("2019-2024  ", show(whole[ok & (months >= 2019)]))
    good = t(whole[ok]) >= 2 and whole[ok & (months <= 2018)].mean() > 0 and whole[ok & (months >= 2019)].mean() > 0
    print("verdict     ", "PASS" if good else "FAIL")
    for k, pair in enumerate(COST):
        x = table[:, k]
        print(f"  {pair}  ", show(x[~np.isnan(x)]))


if __name__ == "__main__":
    main()
