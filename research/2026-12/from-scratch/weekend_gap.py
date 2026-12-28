"""The gap of the weekend closes in the first hour: against it on Sunday evening, at real bid and ask. See PREREG_weekend_gap.md.

python3 weekend_gap.py early <fills.csv>    2016 to 2020, where the rule was found
python3 weekend_gap.py late <fills.csv>     4/2020 to 12/2024, other mirror of the same quotes, five pairs: from March to November it has no Sunday before 18:00
python3 weekend_gap.py again <fills.csv> <late fills.csv>   2021 to 2024 from the mirror of 2016 to 2020, and from the other one what it lacks
python3 weekend_gap.py judge <fills.csv> [first day] [last day]"""
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd

from fix_burst import LOT_FEE, by_week, text
from fix_quotes import collect

EARLY = "https://huggingface.co/datasets/Henrik404/dukascopy-ticks/resolve/main/data"
SPREADS, PIPS, HOLD = 3, 5, 60  # the gap must be over three spreads and over five pips; minutes
FOUR = ["eur_usd", "gbp_usd", "aud_usd", "usd_jpy"]


def early(also, first="2016-01", last="2020-12"):
    """The mirror that goes back to 2016, month by month, handed over like collect() of fix_quotes.py does."""
    assert last <= "2024-12"
    for pair in FOUR:
        name, kept = pair.replace("_", "").upper(), None
        for month in pd.period_range(first, last, freq="M"):
            with tempfile.NamedTemporaryFile(suffix=".parquet") as f:
                if subprocess.run(["curl", "-sSfL", "--retry", "4", "-m", "300", "-o", f.name, f"{EARLY}/{name}/{name}_{month}.parquet"]).returncode:
                    print(name, month, "is not in the mirror", flush=True)
                    continue
                ticks = pd.read_parquet(f.name, columns=["timestamp", "bid", "ask"]).set_index("timestamp")
            ticks = ticks[(ticks["bid"] > 0) & (ticks["ask"] >= ticks["bid"])].sort_index(kind="stable") / (1_000 if pair == "usd_jpy" else 100_000)
            joined = pd.concat([kept, ticks]) if kept is not None else ticks
            kept = ticks[ticks.index >= ticks.index[-1] - pd.Timedelta(days=4)]
            also(pair, month, joined.index.astype("datetime64[us, UTC]").astype(np.int64).to_numpy() / 1e6, joined["bid"].to_numpy(), joined["ask"].to_numpy())


def fills(source, target, other=None):
    rows, at = [], lambda day, hour, minute: pd.Timestamp(day.year, day.month, day.day, hour, minute, tz="America/New_York").timestamp()

    def also(pair, month, sec, bid, ask):
        pip = 0.01 if pair == "usd_jpy" else 0.0001
        for sunday in pd.date_range(month.start_time, month.end_time.normalize(), freq="W-SUN"):
            friday, opening = at(sunday - pd.Timedelta(days=2), 16, 45), at(sunday, 17, 5) + 1
            old = np.searchsorted(sec, friday, side="right") - 1
            enter, leave, later = (np.searchsorted(sec, opening + 60 * m) for m in (0, HOLD, 2 * HOLD))
            if old < 0 or later >= len(sec) or friday - sec[old] > 3600 or max(sec[enter] - opening, sec[leave] - opening - 60 * HOLD, sec[later] - opening - 120 * HOLD) > 60:
                continue
            mid = lambda i: (bid[i] + ask[i]) / 2
            gap = (mid(enter) - mid(old)) / pip
            side = -np.sign(gap)
            into, way = (ask[enter], bid[enter : later + 1]) if side > 0 else (bid[enter], ask[enter : later + 1])
            way = side * (way - into) / pip
            rows.append({"pair": pair, "day": sunday.date(), "gap": gap, "spread": (ask[enter] - bid[enter]) / pip, "price": mid(enter), "mid": side * (mid(leave) - mid(enter)) / pip,
                         "net": way[leave - enter], "two_hours": way[-1], "worst": way[: leave - enter + 1].min()})

    {"early": lambda: early(also), "late": lambda: collect("/dev/null", also), "again": lambda: early(also, "2021-01", "2024-12")}[source]()
    found = pd.DataFrame(rows)
    if other:
        found = pd.concat([found.assign(day=found["day"].astype(str)), pd.read_csv(other)]).drop_duplicates(["pair", "day"])
    found.to_csv(target, index=False)


def judge(source, first="2021-01-01", last="2024-12-31"):
    r = pd.read_csv(source, parse_dates=["day"])
    r = r[r["day"].between(first, last)].copy()
    fee = np.where(r["pair"] == "usd_jpy", LOT_FEE * r["price"] / 100, LOT_FEE)
    r["net"], r["two_hours"], r["size"] = r["net"] - fee, r["two_hours"] - fee, r["gap"].abs()
    print(f"{first} to {last}, real bid and ask, commission {LOT_FEE} pip. The price an hour later, before costs, by the size of the gap:")
    for low, high in ((0, 3), (3, 6), (6, 10), (10, 15), (15, 25), (25, 999)):
        g = r[(r["size"] > low) & (r["size"] <= high) & r["pair"].isin(FOUR)]
        print(f"   {low}-{high} pips: {len(g)} gaps, {text(g['mid'], g['day'])} closed, spread {g['spread'].median():.1f}")
    r = r[(r["size"] > SPREADS * r["spread"]) & (r["size"] > PIPS)]
    show = lambda g: f"{len(g)} trades, spread {g['spread'].median():.1f}, before costs {text(g['mid'], g['day'])}, net {text(g['net'], g['day'])}, won {(g['net'] > 0).mean():.0%}, after two hours {text(g['two_hours'], g['day'])}, worst point on the way {g['worst'].quantile(0.05):.0f} pips in one of twenty"
    four = r[r["pair"].isin(FOUR)]
    print(f"   four pairs: {show(four)}")
    by_year, by_pair = [(k, g) for k, g in four.groupby(four["day"].dt.year)], [(k, g) for k, g in four.groupby("pair")]
    for k, g in by_year + by_pair + [("nzd_usd, not in the rule", r[r["pair"] == "nzd_usd"])]:
        if len(g):
            print(f"   {k}: {show(g)}")
    m, t = by_week(four["net"].to_numpy(), four["day"].to_numpy())
    good = sum(g["net"].mean() > 0 for _, g in by_year), sum(g["net"].mean() > 0 for _, g in by_pair)
    week = four.groupby("day")["net"].mean().reindex(pd.date_range(first, last, freq="W-SUN"), fill_value=0)
    print(f"   yearly Sharpe {week.mean() / week.std() * np.sqrt(52):.2f}, {week.ne(0).sum() / (len(week) / 52):.0f} weekends a year")
    print(f"   -> {'PASS' if m > 0 and t >= 2 and good[0] >= len(by_year) - 1 and good[1] >= 3 else 'NOT PROVEN' if m > 0 else 'DOES NOT PAY'} (mean {m:+.2f}, t {t:.2f}, years up {good[0]} of {len(by_year)}, pairs up {good[1]} of {len(by_pair)})")


if __name__ == "__main__":
    judge(*sys.argv[2:]) if sys.argv[1] == "judge" else fills(*sys.argv[1:4])
