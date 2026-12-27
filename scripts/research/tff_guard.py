"""TFF timing sensitivity for slow.py at a0bb53bc. Synthetic tests only.

Replace crowded with this version in a separate run. Keep the original
thresholds and compare TREND and VETO on the same post-warmup dates.
Require dated first releases for validation. A fixed delay is only a proxy.
CFTC 5857-10 announced TFF on 2010-07-22. TFF explanatory notes p.3
describe the historical reclassification. Exclude all pre-launch reports.
No I/O. Use physically isolated data through 2024 only.
"""
import numpy as np
import pandas as pd

PAST, LEAST = 156, 104
HIDDEN = (("2013-10-01", "2013-10-22"), ("2018-12-24", "2019-03-05"),
          ("2023-01-31", "2023-03-14"))


def crowded(funds, days):
    """Same seven-day proxy plus weights' one-day lag. No partner backfill."""
    if not len(funds) or not len(days):
        raise ValueError("empty input")
    for dates in (funds.index, days):
        if (dates.hasnans or not dates.is_unique or not dates.is_monotonic_increasing
                or dates[-1].year > 2024):
            raise ValueError("invalid or out-of-period dates")
    clean = funds.astype(float).copy()
    clean.loc[clean.index <= pd.Timestamp("2010-07-22")] = np.nan
    for a, b in HIDDEN:
        clean.loc[a:b] = np.nan
    values = clean.to_numpy()
    result = np.full(values.shape, np.nan)
    for i, current in enumerate(values):
        prior = values[max(0, i - PAST):i]
        valid = np.isfinite(prior)
        n = valid.sum(axis=0)
        use = np.isfinite(current) & (n >= LEAST)
        less = ((prior < current) & valid).sum(axis=0)
        result[i, use] = less[use] / n[use]
    ranks = pd.DataFrame(result, index=clean.index + pd.Timedelta(days=7), columns=clean.columns)
    return ranks.reindex(days, method="ffill", tolerance=pd.Timedelta(days=7))


def check():
    dates = pd.date_range("2006-06-13", "2014-03-25", freq="W-TUE")
    days = dates + pd.Timedelta(days=7)
    f = pd.DataFrame({"EUR": np.arange(len(dates), dtype=float), "JPY": 0.}, index=dates)
    f.iloc[-1, 0] = np.nan
    out = crowded(f, days)
    assert out.EUR.first_valid_index() == pd.Timestamp("2012-07-31")
    assert out.EUR.iloc[-2] == 1 and np.isnan(out.EUR.iloc[-1])
    assert out.JPY.iloc[-1] == 0
    assert out.loc["2013-10-08":"2013-10-29"].isna().all().all()
    other = f.copy()
    other.loc[:"2010-07-22"] = 1e4
    other.loc["2013-10-01":"2013-10-22"] = 1e4
    assert out.equals(crowded(other, days))
    assert out.iloc[:-1].equals(crowded(f.iloc[:-1], days[:-1]))
    print("TFF launch, missing values, hidden history and prefix checks passed")


if __name__ == "__main__":
    check()
