"""C1 as an account whose margin is checked every hour (PREREG_carry_final.md).

python3 carry_hourly.py <cache-dir> <first-monday> <last-day> <dtb3.csv>

Downloads the hourly archives of these months only, and keeps them in the cache.
"""
import csv, json, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from fetch import rows

HOUR = 3_600_000
COINS = {"BTCUSDT": 0.0001, "ETHUSDT": 0.001}
COSTS = {"base": (0.0065, 0.0010), "stress": (0.0095, 0.0020)}  # spot, perpetual
CLOSE_OUT, TOP_UP = 0.25, 0.40
KINDS = {
    "spot": "spot/monthly/klines/{0}/1h/{0}-1h-{1}.zip",
    "perp": "futures/um/monthly/klines/{0}/1h/{0}-1h-{1}.zip",
    "mark": "futures/um/monthly/markPriceKlines/{0}/1h/{0}-1h-{1}.zip",
    "funding": "futures/um/monthly/fundingRate/{0}/{0}-fundingRate-{1}.zip",
}


def month_rows(cache, kind, name, month):
    target = cache / "hourly" / f"{kind}-{name}-{month}.json"
    if not target.exists():
        found = rows("data/" + KINDS[kind].format(name, month))
        columns = (0, 2) if kind == "funding" else (0, 1, 2)  # rate, or open and high
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps([[float(row[c]) for c in columns] for row in found]))
    # From 2025 the spot archives count microseconds.
    return [[int(t // 1000 if t > 1e14 else t), *rest] for t, *rest in json.loads(target.read_text())]


def load(cache, first, last):
    start = int(first.astype("datetime64[ms]").astype(np.int64))
    hours = int((last - first).astype(int)) * 24 + 1
    months = [str(m) for m in np.arange(first.astype("datetime64[M]"), last.astype("datetime64[M]") + 1)]
    jobs = [(kind, i, name, m) for kind in KINDS for i, name in enumerate(COINS) for m in months]
    book = {kind: np.full((2, hours, 2), np.nan) for kind in ("spot", "perp", "mark")}
    funding = np.zeros((2, hours))
    with ThreadPoolExecutor(12) as pool:
        for (kind, i, _, _), found in zip(jobs, pool.map(lambda j: month_rows(cache, j[0], j[2], j[3]), jobs)):
            for time, *values in found:
                h = round((time - start) / HOUR)
                if 0 <= h < hours:
                    if kind == "funding":
                        funding[i, h] += values[0]
                    else:
                        book[kind][i, h] = values
    return book, funding, hours


def replay(start, book, funding, hours, first, costs):
    spot_fee, perp_fee = costs
    steps = np.array(list(COINS.values()))
    cash, units = float(start), np.zeros(2)
    spot, perp = book["spot"][:, 0, 0].copy(), book["perp"][:, 0, 0].copy()
    lowest, fees, earned, resets, month = 9.0, 0.0, 0.0, 0, None
    equity = [float(start)]
    for h in range(hours):
        now_spot, now_perp = book["spot"][:, h, 0], np.where(np.isnan(book["perp"][:, h, 0]), perp, book["perp"][:, h, 0])
        cash -= units @ (now_perp - perp)
        perp = now_perp
        tradable = not np.isnan(now_spot).any()
        spot = np.where(np.isnan(now_spot), spot, now_spot)
        mark, high = book["mark"][:, h, 0], book["mark"][:, h, 1]
        mark = np.where(np.isnan(mark), perp, mark)
        # Without a mark price the spot high stands in, as in carry_account.py.
        high = np.where(np.isnan(high), np.fmax(book["spot"][:, h, 1], perp), high)
        paid = (units * mark) @ funding[:, h]
        cash, earned = cash + paid, earned + paid
        if h == hours - 1:
            fee = units @ (spot_fee * spot + perp_fee * perp)
            equity.append(cash + units @ spot - fee)
            break
        day = first + h // 24
        monthly = h % 24 == 0 and (day.astype(int) + 3) % 7 == 0 and day.astype("datetime64[M]") != month
        if tradable and (monthly or cash - units @ (mark - perp) < TOP_UP * (units @ mark)):
            month = day.astype("datetime64[M]") if monthly else month
            goal = np.floor((cash + units @ spot) / 3 / spot / steps) * steps
            fee = np.abs(goal - units) @ (spot_fee * spot + perp_fee * perp)
            cash += (units - goal) @ spot - fee
            fees, resets, units = fees + fee, resets + 1, goal
        lowest = min(lowest, (cash - units @ (high - perp)) / (units @ high))
        if lowest < CLOSE_OUT:
            return {"breach": f"{day} hour {h % 24}", "margin": lowest}
        if h % 24 == 23:
            equity.append(cash + units @ spot)
    return {"equity": np.array(equity), "margin": lowest, "fees": fees, "funding": earned, "resets": resets}


def bills(path, first, last):
    """Growth of money left in 3-month US bills, at each day's rate."""
    listed = {r["observation_date"]: float(r["DTB3"]) for r in csv.DictReader(open(path)) if r["DTB3"]}
    growth, rate = 1.0, None
    for day in np.arange(first - 10, last):
        rate = listed.get(str(day), rate)
        if day >= first:
            growth *= 1 + rate / 100 / 360
    return growth


def main():
    cache, first, last = Path(sys.argv[1]), np.datetime64(sys.argv[2]), np.datetime64(sys.argv[3])
    book, funding, hours = load(cache, first, last)
    missing = {kind: int(np.isnan(book[kind][:, :-1, 0]).sum()) for kind in book}
    years = (last - first).astype(int) / 365
    print(f"{first} to {last}, {hours} hours, missing {missing}, payments {[int((f != 0).sum()) for f in funding]}")
    safe = bills(sys.argv[4], first, last)
    print(f"3-month US bills {safe - 1:+.1%} in total, {safe ** (1 / years) - 1:+.1%} a year")
    for level, costs in COSTS.items():
        for start in (1_000, 10_000):
            r = replay(start, book, funding, hours, first, costs)
            if "breach" in r:
                print(f"{level:6s} {start:6d} FORCED CLOSE {r['breach']} margin {r['margin']:.2%}")
                continue
            e = r["equity"]
            drawdown = 1 - (e / np.maximum.accumulate(e)).min()
            print(
                f"{level:6s} {start:6d} end {e[-1]:9.2f} {e[-1] / start - 1:+.1%} in total, {(e[-1] / start) ** (1 / years) - 1:+.1%} a year, "
                f"maxDD {drawdown:.2%}, lowest margin {r['margin']:.2%}, fees {r['fees']:.0f}, funding {r['funding']:.0f}, resets {r['resets']}"
            )


if __name__ == "__main__":
    main()
