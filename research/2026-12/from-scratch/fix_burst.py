"""Against the rush into the London fix: the price runs into 16:00 and comes back when the fixing window closes. See PREREG_fix_burst.md.

python3 fix_burst.py years <dir of the m1 npz of cache.py>   what was seen on 2012 to 2020: the cause, the other hours, the pieces of the way
python3 fix_burst.py quotes <fills.csv>                      real bid and ask, 4/2020 to 12/2024, one row per pair and day
python3 fix_burst.py judge <fills.csv>                       2021 to 2024, once"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bucket"))
from evaluate import by_week  # mean and t with whole groups as the pieces, here days

BEFORE, OVER, DAYS, HOLD, STOP, LOT_FEE = 10, 1.5, 40, 120, 2.0, 0.65  # minutes, times its usual size, days, minutes, rushes, pips of a pair in dollars
SEEN = {"EURUSD": 0.95, "GBPUSD": 1.15, "AUDUSD": 1.15, "NZDUSD": 1.6, "USDJPY": 1.0, "USDCHF": 1.3, "USDCAD": 1.4}  # assumed costs for the minute prices


def text(x, day):
    x, day = np.asarray(x, float), np.asarray(day)
    good = np.isfinite(x)
    m, t = by_week(x[good], day[good])
    return f"{m:+.2f} (t {t:+.1f})"


def usual(move):
    """The usual size of the rush: the average of the last 40 days, today not among them."""
    return pd.Series(np.abs(move)).rolling(DAYS, min_periods=15).mean().shift(1).to_numpy()


def years(folder):
    days = pd.date_range("2012-01-02", "2020-12-31", freq="B", tz="Europe/London")
    day, wide = np.arange(len(days)), np.asarray(days >= pd.Timestamp("2015-02-16", tz="Europe/London"))
    prices = {}
    for pair in SEEN:
        z = np.load(Path(folder) / f"m1_{pair}.npz")
        ms, one = np.unique(z["ms"], return_index=True)
        prices[pair] = ms, z["open"][one] / (100 if pair == "USDJPY" else 1), z["close"][one] / (100 if pair == "USDJPY" else 1)

    def rushes(minute, over, ahead):
        """Every rush into that minute of the day, and the way of the price against it in pips up to each number of minutes in `ahead`."""
        t, found = (days + pd.Timedelta(minutes=minute)).as_unit("ms").asi8, []
        for pair, (ms, first, last) in prices.items():
            def known(at):
                i = np.searchsorted(ms, at) - 1
                return np.where(at - ms[np.maximum(i, 0)] <= 3_600_000, last[np.maximum(i, 0)], np.nan) * 1e4

            def price(at):
                i = np.minimum(np.searchsorted(ms, at), len(ms) - 1)
                return np.where((ms[i] >= at) & (ms[i] - at < 300_000), first[i], np.nan) * 1e4

            move = known(t) - known(t - BEFORE * 60_000)
            q = np.abs(move) > over * usual(move)
            way = np.stack([price(t + k * 60_000) - price(t) for k in ahead], 1) * -np.sign(move)[:, None]
            found.append(pd.DataFrame(way, columns=ahead).assign(day=day, wide=wide, cost=SEEN[pair])[q])
        return pd.concat(found)

    print("1. The cause. The fixing window was 15:59:30 to 16:00:30 until 13/2/2015 and 15:57:30 to 16:02:30 after. Pips per minute against the rush:")
    ahead = list(range(-5, 7))
    r = rushes(960, 1.0, ahead)
    for name, g in (("one minute  ", r[~r["wide"]]), ("five minutes", r[r["wide"]])):
        print(f"   {name}: " + ", ".join(f"16:{a:02d} {text(g[b] - g[a], g['day'])}" for a, b in zip(ahead, ahead[1:]) if a >= 0))
    print("2. The same rule at every half hour, seven pairs, net pips after assumed costs: two hours, and the two halves of the years")
    half = np.searchsorted(days, pd.Timestamp("2016-07-01", tz="Europe/London"))
    for minute in range(420, 1231, 30):
        hold = min(HOLD, 1305 - minute)
        g = rushes(minute, OVER, [hold])
        net, early = g[hold] - g["cost"], g["day"] < half
        print(f"   {minute // 60:02d}:{minute % 60:02d} {len(g):,} trades {text(net, g['day'])} | {text(net[early], g['day'][early])}, {text(net[~early], g['day'][~early])}")
    print("3. The pieces of the way after 16:00, before costs")
    ahead = [0, 3, 30, 60, 90, 120, 180, 240]
    g = rushes(960, OVER, ahead)
    print("   " + ", ".join(f"{a}-{b} min {text(g[b] - g[a], g['day'])}" for a, b in zip(ahead, ahead[1:])))


def quotes(target):
    from fix_quotes import collect
    rows, at = [], lambda day, hour, minute: pd.Timestamp(day.year, day.month, day.day, hour, minute, tz="Europe/London").timestamp()

    def also(pair, month, sec, bid, ask):
        pip = 0.01 if pair.endswith("jpy") else 0.0001
        for day in pd.date_range(month.start_time, month.end_time.normalize(), freq="B"):
            t = at(day, 16, 0)
            old, now = (np.searchsorted(sec, x, side="right") - 1 for x in (t - BEFORE * 60, t))
            enter, *later, leave = (np.searchsorted(sec, t + 1 + x * 60) for x in (0, 5, 30, 60, HOLD))
            if old < 0 or leave >= len(sec) or t - sec[old] > (BEFORE + 1) * 60 or t - sec[now] > 60 or sec[enter] - t > 61 or sec[leave] - t > HOLD * 60 + 61:
                continue
            points = [old, now, enter, *later, leave]
            mid = (bid[points] + ask[points]) / 2
            move = (mid[1] - mid[0]) / pip
            side = -np.sign(move)
            into, path = (ask[enter], bid[enter : leave + 1]) if side > 0 else (bid[enter], ask[enter : leave + 1])
            way = side * (path - into) / pip
            hit = np.flatnonzero(way <= -STOP * abs(move))
            rows.append({"pair": pair, "day": day.date(), "move": move, "spread": (ask[enter] - bid[enter]) / pip, "price": mid[2],
                         **{f"mid{k}": side * (m - mid[2]) / pip for k, m in zip((5, 30, 60, HOLD), mid[3:])},
                         "net": way[-1], "stopped": way[hit[0]] if len(hit) else way[-1]})

    collect("/dev/null", also)
    pd.DataFrame(rows).to_csv(target, index=False)


def judge(source, first="2021-01-01", last="2024-12-31"):
    r = pd.read_csv(source, parse_dates=["day"]).sort_values(["pair", "day"])
    r["usual"] = np.concatenate([usual(g["move"].to_numpy()) for _, g in r.groupby("pair")])
    r = r[(r["move"].abs() > OVER * r["usual"]) & r["day"].between(first, last)].copy()
    fee = np.where(r["pair"] == "usd_jpy", LOT_FEE * r["price"] / 100, LOT_FEE)
    r["net"], r["stopped"] = r["net"] - fee, r["stopped"] - fee
    show = lambda g: f"{len(g):,} trades, before costs 5 min {text(g['mid5'], g['day'])}, 30 min {text(g['mid30'], g['day'])}, 60 min {text(g['mid60'], g['day'])}, two hours {text(g[f'mid{HOLD}'], g['day'])}; net {text(g['net'], g['day'])}, won {(g['net'] > 0).mean():.1%}; with the stop {text(g['stopped'], g['day'])}"
    print(f"{first} to {last}, real bid and ask, commission {LOT_FEE} pip, median spread {r['spread'].median():.2f}\n   all: {show(r)}")
    by_year, by_pair = ([(k, g) for k, g in r.groupby(key)] for key in (r["day"].dt.year, "pair"))
    for k, g in by_year + by_pair:
        print(f"   {k}: {show(g)}")
    m, t = by_week(r["net"].to_numpy(), r["day"].to_numpy())
    good = sum(g["net"].mean() > 0 for _, g in by_year), sum(g["net"].mean() > 0 for _, g in by_pair)
    risk = (r["stopped"] / (STOP * r["move"].abs())).groupby(r["day"]).mean().reindex(pd.bdate_range(first, last), fill_value=0)
    money = (1 + 0.01 * risk).cumprod()
    monthly = (1 + 0.01 * risk).groupby([risk.index.year, risk.index.month]).prod() - 1
    print(f"   1% of the account a day, shared by the pairs of the day, with the stop: {monthly.mean():+.2%} a month, months up {(monthly > 0).mean():.0%}, deepest fall {(1 - money / money.cummax()).max():.0%}, yearly Sharpe {risk.mean() / risk.std() * np.sqrt(260):.2f}")
    print(f"   -> {'PASS' if m > 0 and t >= 2 and good[0] >= 3 and good[1] >= 4 else 'NOT PROVEN' if m > 0 else 'DOES NOT PAY'} (mean {m:+.2f}, t {t:.2f}, years up {good[0]} of {len(by_year)}, pairs up {good[1]} of {len(by_pair)})")


if __name__ == "__main__":
    {"years": years, "quotes": quotes, "judge": judge}[sys.argv[1]](*sys.argv[2:])
