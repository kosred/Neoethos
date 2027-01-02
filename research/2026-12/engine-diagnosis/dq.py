"""Data-quality facts per symbol: week-open hour, garbage volume, broken prices (M5)."""
import sys, glob, pandas as pd, numpy as np, vortex
for path in sorted(glob.glob("/home/claude/data/x/symbol=*") + glob.glob("/home/claude/data/syms/*/x/symbol=*")):
    sym = path.split("symbol=")[1]
    f = f"{path}/timeframe=M5/data.vortex"
    try:
        t = vortex.open(f).to_arrow().read_all()
    except Exception as e:
        print(sym, "M5 not available:", str(e)[:60]); continue
    d = pd.DataFrame({k: t[k].to_numpy() for k in ("timestamp", "open", "high", "low", "close", "volume")})
    d["t"] = pd.to_datetime(d.timestamp, unit="ms")
    d = d[(d.t < "2025-01-01") & (d.close > 0)].reset_index(drop=True)
    gap = d.t.diff() > pd.Timedelta(hours=30)
    opens = d.t[gap]
    wk = opens.dt.strftime("%a %H").value_counts().head(3).to_dict()
    med = d.volume[d.t.dt.year.isin([2013, 2019, 2023])].median()
    junk = d.volume > 1000 * max(med, 1)
    pipv = 0.01 if "JPY" in sym else (0.1 if sym == "XAUUSD" else 0.0001)
    jump = (d.open - d.close.shift()).abs() / pipv
    inner = (d.t.diff() == pd.Timedelta(minutes=5))
    big = (jump > 30) & inner
    bym = big.groupby(d.t.dt.to_period("M")).sum()
    bad_months = {str(k): int(v) for k, v in bym[bym > 100].items()}
    print(f"{sym}: {d.t.iloc[0]:%Y-%m} to {d.t.iloc[-1]:%Y-%m}; week opens {wk}; junk-volume bars {100*junk.mean():.1f}%"
          + (f" ({d.t[junk].iloc[0]:%Y-%m}..{d.t[junk].iloc[-1]:%Y-%m})" if junk.any() else "")
          + f"; months with >100 broken opens: {bad_months or 'none'}")
