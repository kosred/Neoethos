"""Textbook daily trend following (signs of 1, 3 and 12 month returns, volatility sized, weekly
rebalance) on 13 pairs, 2012-2024 only. Shown before and after costs."""
import json, datetime as dt
import numpy as np, pandas as pd, vortex

PAIRS = {"EURUSD": 1.0, "GBPUSD": 1.4, "AUDUSD": 1.2, "NZDUSD": 1.6, "USDJPY": 1.1, "USDCHF": 1.35, "USDCAD": 1.45,
         "EURGBP": 1.4, "EURJPY": 1.5, "GBPJPY": 2.2, "EURCHF": 1.7, "EURAUD": 2.2, "EURCAD": 2.2}
meta = json.load(open("/home/claude/data/dl/symbol_metadata.json"))["entries"]
close = {}
for s in PAIRS:
    root = "/home/claude/data/x" if s == "EURUSD" else f"/home/claude/data/syms/{s}/x"
    t = vortex.open(f"{root}/symbol={s}/timeframe=D1/data.vortex").to_arrow().read_all()
    stamp = pd.to_datetime(t["timestamp"].to_numpy().astype(np.int64), unit="ms")
    if stamp[0].hour >= 20:  # UTC files: a day starts at 17:00 New York
        stamp = stamp + pd.Timedelta(hours=7)
    elif stamp.hour.max() >= 20:
        stamp = stamp + pd.Timedelta(hours=7)
    c = pd.Series(t["close"].to_numpy().astype(float), index=stamp.normalize())
    c = c[(c.index < "2025-01-01") & (c.index.dayofweek < 5) & (c > 0)]
    close[s] = c[~c.index.duplicated(keep="last")]
px = pd.DataFrame(close).sort_index()
ret = px.ffill().pct_change().where(px.notna())
vol = ret.rolling(60, min_periods=40).std() * np.sqrt(252)
signal = sum(np.sign(px.ffill() / px.ffill().shift(n) - 1).where(px.shift(n).notna()) for n in (21, 63, 252)) / 3
weight = (signal / vol).where(px.notna())
weekly = weight[weight.index.dayofweek == 4].reindex(weight.index).ffill(limit=6)
held = weekly.shift(1).fillna(0.0)  # decided at Friday's close, earns from Monday
n_active = (held != 0).sum(axis=1).clip(lower=1)
held = held.div(n_active, axis=0)
pip = pd.Series({s: 0.01 if s.endswith("JPY") else 0.0001 for s in PAIRS})
trade_cost = (held - held.shift(1)).abs() * (pd.Series(PAIRS) * pip / 2) / px.ffill()  # half the round trip per change
night = pd.Series(px.index.to_series().diff().dt.days.fillna(1), index=px.index)
sw_l = pd.Series({s: meta[s]["daily_swap_long_pips"] for s in PAIRS})
sw_s = pd.Series({s: meta[s]["daily_swap_short_pips"] for s in PAIRS})
swap = (held.clip(lower=0) * (sw_l * pip) + (-held.clip(upper=0)) * (sw_s * pip)) / px.ffill()
swap = swap.mul(night, axis=0)
gross = (held * ret.fillna(0.0)).sum(axis=1)
after_trading = gross - trade_cost.fillna(0.0).sum(axis=1)
after_swap = after_trading + swap.fillna(0.0).sum(axis=1)
gross = gross[gross.index >= "2013-01-01"]
scale = 0.10 / (gross.std() * np.sqrt(252))  # show everything at about 10% yearly volatility
print("pairs:", len(PAIRS), "| rule fixed beforehand | returns shown at ~10% yearly volatility")
for name, series in (("before costs", gross), ("after spread+commission", after_trading), ("also after this broker's swap", after_swap)):
    for label, a, b in (("2013-19", "2013", "2019"), ("2020-24", "2020", "2024")):
        x = series.loc[a:b] * scale
        eq = (1 + x).cumprod()
        dd = (1 - eq / eq.cummax()).max()
        print(f"{name:30s} {label}: per year {x.mean() * 252:+6.1%}  Sharpe {x.mean() / x.std() * np.sqrt(252):+.2f}  worst drop {dd:.0%}")
print("\nby year, after spread+commission (before swap):")
print("  " + "  ".join(f"{y}: {((1 + after_trading.loc[str(y)] * scale).prod() - 1):+.1%}" for y in range(2013, 2025)))
print("yearly swap drag at this size:", f"{(swap.fillna(0).sum(axis=1).loc['2013':'2024'] * scale).mean() * 252:+.1%}")
pd.DataFrame({"trend_after_costs": after_trading * scale, "trend_after_swap": after_swap * scale}).to_csv("trend_daily.csv")
