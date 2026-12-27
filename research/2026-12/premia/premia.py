"""Two published equity risk premia after their publication. See PREREG_premia.md.

python3 premia.py <cache-dir>    asks Yahoo and FRED for 2005 to 2024 only.
"""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE / "library"), str(HERE / "rotation")]
from library import tstat
from rotation import fetch

FIRST, LAST = 1104537600, 1735689600  # 2005-01-01 and 2025-01-01 UTC
YEAR = 252


def yahoo(cache, name):
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{name.replace('^', '%5E')}?period1={FIRST}&period2={LAST}&interval=1d&events=div"
    r = json.loads(fetch(cache / f"{name.strip('^')}_ohlc.json", url))["chart"]["result"][0]
    day = lambda t: pd.to_datetime(t, unit="s").normalize()
    d = pd.DataFrame({k: r["indicators"]["quote"][0][k] for k in ("open", "close")}, index=day(r["timestamp"])).dropna()
    paid = r.get("events", {}).get("dividends", {}).values()
    d["dividend"] = pd.Series({day(x["date"]): x["amount"] for x in paid}, dtype=float).reindex(d.index).fillna(0.0)
    assert d.index[-1] < pd.Timestamp("2025-01-01")
    return d


def bills(cache, days):
    fetch(cache / "DTB3.csv", "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DTB3&cosd=2004-12-20&coed=2024-12-31")
    rate = pd.read_csv(cache / "DTB3.csv", index_col=0, parse_dates=True).iloc[:, 0].dropna()
    gap = pd.Series(days, index=days).diff().dt.days.fillna(1)
    return rate.reindex(days, method="ffill").shift().bfill() / 100 / 360 * gap


def alpha(x, market):
    """Daily return that the market does not explain, and what is left each day."""
    beta = np.cov(x, market)[0, 1] / market.var(ddof=1)
    return x - beta * market, beta


def judge(name, x, market):
    rest, beta = alpha(x, market)
    half, sharpe = len(x) // 2, lambda y: y.mean() / y.std() * YEAR**0.5
    t = tstat(rest.to_numpy())
    ok = t >= 2.3 and rest[:half].mean() > 0 and rest[half:].mean() > 0 and sharpe(x) > sharpe(market)
    curve = (1 + x).cumprod()
    print(
        f"{name:6s} {x.index[0].date()} to {x.index[-1].date()}: {curve.iloc[-1] ** (YEAR / len(x)) - 1:+.1%} a year above bills, Sharpe {sharpe(x):+.2f} (SPY {sharpe(market):+.2f}), "
        f"deepest fall {(curve / curve.cummax() - 1).min():.0%} | beta {beta:+.2f}, alpha {rest.mean() * YEAR:+.1%} a year (t {t:+.2f}), halves {rest[:half].mean() * YEAR:+.1%} {rest[half:].mean() * YEAR:+.1%} -> {'PASS' if ok else 'FAIL'}"
    )
    print("       by year " + " ".join(f"{y}:{(1 + v).prod() - 1:+.0%}" for y, v in x.groupby(x.index.year)))
    for lever in (1, 2, 3, 5, 8):
        c = (1 + (lever * x).clip(lower=-1)).cumprod()
        month = c.iloc[-1] ** (21 / len(x)) - 1 if c.iloc[-1] > 0 else -1
        print(f"       size x{lever}: {month:+.2%} a month, deepest fall {(c / c.cummax() - 1).min():.0%}")


def main(cache):
    cache = Path(cache)
    spy = yahoo(cache, "SPY")
    cash = bills(cache, spy.index)
    whole = (spy.close + spy.dividend) / spy.close.shift() - 1 - cash
    night = (spy.open + spy.dividend) / spy.close.shift() - 1 - cash - 0.0002
    judge("NIGHT", night["2009":"2024"], whole["2009":"2024"])

    fear, calm, fund = (yahoo(cache, n).close.reindex(spy.index) for n in ("^VIX", "^VIX3M", "VIXY"))
    move = fund / fund.shift() - 1
    size = (0.10 / (move.rolling(60).std() * YEAR**0.5)).clip(upper=0.5)
    wanted = (size * (fear < calm)).fillna(0.0)
    held = wanted.shift(1)  # decided at one close, traded at the next, so it earns from the day after that
    earned = held.shift(1) * -move.fillna(0.0)
    vol = earned - held.shift(1) * 0.05 / YEAR - 0.001 * held.diff().abs()
    print(f"days with a short position {(held['2015':'2024'] > 0).mean():.0%}, average size {held['2015':'2024'].mean():.0%}, days without a price {int(fund['2015':'2024'].isna().sum())}")
    judge("VOL", vol["2015":"2024"], whole["2015":"2024"])


if __name__ == "__main__":
    main(sys.argv[1])
