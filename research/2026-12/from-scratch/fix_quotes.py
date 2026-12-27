"""The dollar around the fixes, filled at real bid and ask. See PREREG_fix_quotes.md.

python3 fix_quotes.py <table.csv>          downloads month by month and writes the fill prices
python3 fix_quotes.py <table.csv> report   reads them and prints the result
"""
import datetime as dt
import subprocess
import sys
import tempfile
from pathlib import Path
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd

SOURCE = "https://huggingface.co/datasets/expected-value/dukascopy-ticks/resolve/main"
PAIRS = {"eur_usd": -1, "gbp_usd": -1, "aud_usd": -1, "nzd_usd": -1, "usd_jpy": 1}  # sign of a dollar purchase
NY, TOKYO, LONDON, BERLIN = (ZoneInfo(z) for z in ("America/New_York", "Asia/Tokyo", "Europe/London", "Europe/Berlin"))
WAIT, LATE = 300, 60  # seconds a limit order waits on each side; oldest fill we accept
LEGS = ((1, "a", "b"), (-1, "b", "c"), (1, "c", "d"), (-1, "e", "f"))


def moments(day):
    at = lambda d, h, m, z: dt.datetime(d.year, d.month, d.day, h, m, tzinfo=z).timestamp()
    return dict(zip("abcdef", (
        at(day - dt.timedelta(days=1), 19, 0, NY), at(day, 9, 55, TOKYO), at(day, 7, 0, LONDON),
        at(day, 14, 15, BERLIN), at(day, 16, 0, LONDON), at(day, 16, 50, NY),
    )))


def fills(sec, bid, ask, when):
    """Market and patient fill for a buy and for a sell at one moment, or None without fresh quotes."""
    quote = lambda t: np.searchsorted(sec, t)
    first, now, last = quote(when - WAIT + 1), quote(when + 1), quote(when + WAIT)
    for i, t in ((first, when - WAIT + 1), (now, when + 1), (last, when + WAIT)):
        if i >= len(sec) or sec[i] - t > LATE:
            return None
    bought = np.flatnonzero(ask[first : last + 1] <= bid[first])
    sold = np.flatnonzero(bid[first : last + 1] >= ask[first])
    return {
        "mid": (bid[now] + ask[now]) / 2, "buy_market": ask[now], "sell_market": bid[now],
        "buy_passive": bid[first] if len(bought) else ask[last], "sell_passive": ask[first] if len(sold) else bid[last],
        "buy_waited": len(bought) > 0, "sell_waited": len(sold) > 0,
    }


def collect(target):
    rows = []
    for pair in PAIRS:
        kept = None
        for month in pd.period_range("2020-04", "2024-12", freq="M"):
            with tempfile.NamedTemporaryFile(suffix=".parquet") as f:
                subprocess.run(["curl", "-sSfL", "--retry", "4", "-m", "300", "-o", f.name, f"{SOURCE}/{pair}/{month.year}_{month.month:02d}.parquet"], check=True)
                ticks = pd.read_parquet(f.name, columns=["bid", "ask"])
            ticks = ticks[(ticks.bid > 0) & (ticks.ask >= ticks.bid)].sort_index(kind="stable")
            assert ticks.index[-1] < pd.Timestamp("2025-01-01")
            # The first evening of a month is in the file before it.
            joined = pd.concat([kept, ticks]) if kept is not None else ticks
            kept = ticks[ticks.index >= ticks.index[-1] - pd.Timedelta(days=4)]
            sec = joined.index.astype("datetime64[us]").astype(np.int64).to_numpy() / 1e6
            bid, ask = joined.bid.to_numpy(), joined.ask.to_numpy()
            for day in pd.date_range(month.start_time, month.end_time.normalize(), freq="B"):
                for name, when in moments(day).items():
                    got = fills(sec, bid, ask, when)
                    if got:
                        rows.append({"pair": pair, "day": day.date(), "moment": name, **got})
        print(pair, len(rows), flush=True)
    pd.DataFrame(rows).to_csv(target, index=False)


def describe(x):
    t = x.mean() / x.std() * np.sqrt(len(x))
    curve = x.cumsum()
    half = len(x) // 2
    return t, (
        f"{x.mean():+5.2f} bp a day (t {t:+.2f}, Sharpe {x.mean() / x.std() * np.sqrt(252):+.2f}), {x.mean() * 2.52:+5.1f}% a year without leverage, "
        f"halves {x.iloc[:half].mean():+.2f} {x.iloc[half:].mean():+.2f}, deepest fall {(curve - curve.cummax()).min() / 100:.1f}%"
    )


def report(source):
    table = pd.read_csv(source).pivot(index=["pair", "day"], columns="moment")
    result = {}
    for fill in ("mid", "market", "passive"):
        parts = []
        for side, start, end in LEGS:
            sign = side * pd.Series(PAIRS).reindex(table.index.get_level_values("pair")).to_numpy()
            get = lambda what, moment: table[what if fill == "mid" else f"{what}_{fill}"][moment].to_numpy(float)
            buy, sell = ("mid", "mid") if fill == "mid" else ("buy", "sell")
            enter = np.where(sign > 0, get(buy, start), get(sell, start))
            leave = np.where(sign > 0, get(sell, end), get(buy, end))
            parts.append(pd.Series(sign * (leave / enter - 1) * 1e4, index=table.index))
        result[fill] = pd.concat(parts, axis=1)
    whole = result["mid"].notna().all(axis=1)
    print(f"{whole.sum()} pair-days with all four legs, {(~whole).sum()} left out")
    mid = result["mid"][whole]
    print("by the middle price:", describe(mid.sum(axis=1).groupby("day").mean())[1])
    print("  per leg, bp:", mid.mean().round(2).tolist(), "t", (mid.groupby("day").mean().mean() / mid.groupby("day").mean().std() * np.sqrt(mid.groupby("day").ngroups)).round(1).tolist())
    for fill in ("market", "passive"):
        paid = (mid - result[fill][whole]).mean()
        print(f"{fill}: quotes cost {paid.mean():.2f} bp per leg, by leg {paid.round(2).tolist()}, by pair {(mid - result[fill][whole]).mean(axis=1).groupby('pair').mean().round(2).to_dict()}")
        for commission in (0.7, 0.4):
            net = (result[fill][whole] - commission).sum(axis=1)
            t, text = describe(net.groupby("day").mean())
            pairs, days = net.groupby("pair").mean(), net.groupby("day").mean()
            half = len(days) // 2
            ok = t >= 2.5 and days.iloc[:half].mean() > 0 and days.iloc[half:].mean() > 0 and (pairs > 0).sum() >= 3
            print(f"  commission {commission}: {text}, pairs {pairs.round(2).to_dict()} -> {'PASS' if ok else 'FAIL'}")
    waited = pd.read_csv(source)
    print("limit orders filled:", waited[["buy_waited", "sell_waited"]].mean().round(3).to_dict())


if __name__ == "__main__":
    report(sys.argv[1]) if sys.argv[2:] == ["report"] else collect(Path(sys.argv[1]))
