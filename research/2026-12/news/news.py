"""Does a pair go on or turn after scheduled news? See PREREG_news.md.

python3 news.py cost <news.csv> <spreads.csv> <fills.csv>   measures the spreads (and refills fix_quotes.py)
python3 news.py run <news.csv> <spreads.csv> <folder with m1_*.npz>
"""
import datetime as dt
import sys
from pathlib import Path
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE / "library"), str(HERE / "from-scratch")]
import fix_quotes
from library import tstat
from releases import releases

PAIR = {"EUR": "EURUSD", "GBP": "GBPUSD", "AUD": "AUDUSD", "NZD": "NZDUSD", "JPY": "USDJPY", "CHF": "USDCHF", "CAD": "USDCAD"}
NY = ZoneInfo("America/New_York")
SEEN, ENTER, EXITS = 5, 6, ("60m", "240m", "16:50")  # minutes after the release
WARM, SHRINK, COMMISSION = 12, 5.0, 0.65
SIGNALS = {"SURPRISE": 5, "GAP": 5, "MOVE": 10}


def groups(calendar):
    """One row per minute and currency: its surprises, each in units of its own past surprises."""
    r = releases(calendar)
    r = r[r.Impact.str.startswith("High") & r.actual.notna() & r.forecast.notna()].copy()
    miss = r.actual - r.forecast
    past = (miss**2).groupby([r.Currency, r.Event]).transform(lambda x: x.shift().expanding(WARM).mean())
    r["z"] = (miss / np.sqrt(past)).replace([np.inf, -np.inf], np.nan).clip(-4, 4)
    minute = (r.when.dt.tz_localize(None) - pd.Timestamp("1970")) // pd.Timedelta("1min")
    out = []
    for t, now in r.groupby(minute):
        for currency, g in now.groupby("Currency"):
            others = set(now.Currency) - {currency}
            if currency == "USD":
                pairs = [p for c, p in PAIR.items() if c not in others]
            else:
                pairs = [] if "USD" in others else [PAIR[currency]]
            g = g[g.z.notna()]
            if pairs and len(g):
                out.append((int(t), currency, pairs, dict(zip(g.Event, g.z))))
    return out


def day_end(minute):
    """The first 16:50 in New York that leaves at least half an hour."""
    now = dt.datetime.fromtimestamp((minute + 30) * 60, NY)
    end = now.replace(hour=16, minute=50, second=0, microsecond=0)
    if end <= now:
        end = (now + dt.timedelta(days=1)).replace(hour=16, minute=50, second=0, microsecond=0)
    return int(end.timestamp() // 60)


def exits(minute):
    last = day_end(minute + ENTER)
    return [min(minute + ENTER + 60, last), min(minute + ENTER + 240, last), last]


class Book:
    def __init__(self, folder):
        self.bars = {}
        for pair in PAIR.values():
            z = np.load(Path(folder) / f"m1_{pair}.npz")
            self.bars[pair] = (z["ms"] // 60_000, z["open"].copy())

    def open(self, pair, minute):
        t, o = self.bars[pair]
        i = np.searchsorted(t, minute)
        return o[i] if i < len(t) and t[i] - minute <= 3 else np.nan

    def move(self, currency, pair, start, end):
        """In basis points, positive when the currency gained."""
        up = pair.startswith(currency)
        return (self.open(pair, end) / self.open(pair, start) - 1) * (1e4 if up else -1e4)


def decide(news, book):
    """Every signal of every release, from what was known five minutes after it."""
    reaction, weight, count, rows = {}, {}, {}, []
    for minute, currency, pairs, z in news:
        moves = {p: book.move(currency, p, minute - 1, minute + SEEN) for p in pairs}
        moves = {p: m for p, m in moves.items() if np.isfinite(m)}
        if not moves:
            continue
        moved = np.mean(list(moves.values()))
        keys = [(currency, e) for e in z]
        if all(count.get(k, 0) >= WARM for k in keys):
            expected = sum(reaction[k] / (weight[k] + SHRINK) * v for k, v in zip(keys, z.values()))
            rows.append((minute, currency, tuple(moves), moved, expected))
        for k, v in zip(keys, z.values()):
            reaction[k] = reaction.get(k, 0) + moved * v
            weight[k] = weight.get(k, 0) + v * v
            count[k] = count.get(k, 0) + 1
    d = pd.DataFrame(rows, columns=["minute", "currency", "pairs", "moved", "expected"])
    strength = {"SURPRISE": d.expected, "GAP": d.expected - d.moved, "MOVE": d.moved}
    for name, least in SIGNALS.items():
        d[name] = np.where(strength[name].abs() >= least, np.sign(strength[name]), 0.0)
    return d


def outcomes(d, book, spread):
    """What a purchase of the currency makes until each exit, and what the round trip costs, in bp."""
    made, paid = np.full((len(d), 3), np.nan), np.full((len(d), 3), np.nan)
    for i, x in enumerate(d.itertuples()):
        for k, end in enumerate(exits(x.minute)):
            gain = [book.move(x.currency, p, x.minute + ENTER, end) for p in x.pairs]
            fee = [
                (spread.loc[p, "entry"] + spread.loc[p, EXITS[k]]) / 2 + COMMISSION * (100 if p.endswith("JPY") else 1) / book.open(p, x.minute + ENTER)
                for p in x.pairs
            ]
            both = np.isfinite(gain) & np.isfinite(fee)
            if both.any():
                made[i, k], paid[i, k] = np.mean(np.array(gain)[both]), np.mean(np.array(fee)[both])
    return made, paid


def report(d, made, paid):
    when = pd.to_datetime(d.minute, unit="m")
    for name in SIGNALS:
        for k, label in enumerate(EXITS):
            for turn, word in ((1, "with"), (-1, "against")):
                side = turn * d[name].to_numpy()
                use = (side != 0) & np.isfinite(made[:, k]) & (when.dt.year >= 2014).to_numpy()
                gross, net = (side * made[:, k])[use], (side * made[:, k] - paid[:, k])[use]
                day = pd.Series(net).groupby(when[use].dt.date.to_numpy()).sum().to_numpy()
                half, t = len(net) // 2, tstat(day)
                first, second = net[:half].mean(), net[half:].mean()
                ok = t >= 3 and first > 0 and second > 0 and net.mean() >= 1 and len(net) >= 100
                print(
                    f"{name:8s} {word:7s} {label:5s} {len(net):5d} trades | gross {gross.mean():+6.2f} bp, cost {paid[use, k].mean():.2f}, net {net.mean():+6.2f} (t {t:+.2f}), "
                    f"halves {first:+.2f} {second:+.2f}, won {np.mean(net > 0):.0%} -> {'PASS' if ok else 'FAIL'}"
                )


def cost(calendar, target, fills):
    news, rows = groups(calendar), []

    def record(pair, month, sec, bid, ask):
        name = pair.replace("_", "").upper()
        start, end = (int(x.timestamp() // 60) for x in (month.start_time, month.end_time))
        for minute, _, pairs, _ in news:
            if start <= minute <= end and name in pairs:
                for label, m in zip(("entry", *EXITS), (minute + ENTER, *exits(minute))):
                    i = np.searchsorted(sec, m * 60)
                    if i < len(sec) and sec[i] - m * 60 <= 60:
                        rows.append((name, label, (ask[i] / bid[i] - 1) * 1e4))

    fix_quotes.collect(fills, record)
    table = pd.DataFrame(rows, columns=["pair", "moment", "bp"]).groupby(["pair", "moment"]).bp.agg(["mean", "median", "size"])
    table.to_csv(target)
    print(table.round(2).to_string())


def main(calendar, spreads, folder):
    spread = pd.read_csv(spreads).pivot(index="pair", columns="moment", values="mean")
    for missing in ("USDCHF", "USDCAD"):
        spread.loc[missing] = spread.loc["GBPUSD"]
    news, book = groups(calendar), Book(folder)
    d = decide(news, book)
    made, paid = outcomes(d, book, spread)
    print(f"{len(news)} release minutes, {len(d)} with enough past, by currency {d.currency.value_counts().to_dict()}")

    cut = int(pd.Timestamp("2019-07-01").timestamp() // 60)
    rng, changed = np.random.default_rng(1), Book(folder)
    for t, o in changed.bars.values():
        o[t >= cut] *= 1 + rng.normal(0, 0.01, (t >= cut).sum())
    later = [(m, c, p, z if m < cut - 60 else {e: -3 * v for e, v in z.items()}) for m, c, p, z in news]
    again = decide(later, changed)
    early = lambda x: x[x.minute < cut - 60].drop(columns="pairs").to_numpy()
    before, after = early(d), early(again)
    print("decisions before a changed future are the same:", (before == after).all(), "| after it they differ:", len(d) != len(again) or bool((d.moved != again.moved).any()))

    grown = np.array([[min(1.0, (end - x.minute - ENTER) / 60) for end in exits(x.minute)] for x in d.itertuples()])
    print("-- planted: 30% of the expected reaction still to come within an hour")
    report(d, made + 0.3 * d.expected.to_numpy()[:, None] * grown, paid)
    print("-- real prices")
    report(d, made, paid)


if __name__ == "__main__":
    {"cost": cost, "run": main}[sys.argv[1]](*sys.argv[2:])
