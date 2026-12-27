import os, numpy as np, pandas as pd, vortex
import pyarrow as pa
pa.set_cpu_count(1); pa.set_io_thread_count(1)
CUT = np.datetime64("2025-01-01").astype("datetime64[ms]").astype("int64")
def path(sym, tf):
    base = "/home/claude/data/x" if sym == "EURUSD" else f"/home/claude/data/syms/{sym}/x"
    return f"{base}/symbol={sym}/timeframe={tf}/data.vortex"
for sym, tf in [("EURUSD","M15"),("EURUSD","M5"),("EURGBP","M15"),("USDJPY","M15"),("XAUUSD","M15"),("EURUSD","H1"),("EURUSD","D1")]:
    t = vortex.open(path(sym, tf)).to_arrow().read_all()
    ts = t["timestamp"].to_numpy()
    print(sym, tf, t.schema.names, t.schema.types if sym=="EURUSD" and tf=="M15" else "")
    keep = ts < CUT
    ts = ts[keep]
    d = pd.to_datetime(ts, unit="ms")
    o = t["open"].to_numpy()[keep]; h=t["high"].to_numpy()[keep]; l=t["low"].to_numpy()[keep]; c=t["close"].to_numpy()[keep]; v=t["volume"].to_numpy()[keep]
    print("  n", len(ts), d[0], d[-1], "nonpos", int(((o<=0)|(h<=0)|(l<=0)|(c<=0)).sum()), "nonmono", int((np.diff(ts)<=0).sum()))
    s = pd.Series(1, index=d)
    print("  bars per year", s.groupby(s.index.year).sum().to_dict())
    print("  weekday counts", s.groupby(s.index.dayofweek).sum().to_dict())
    print("  server hour counts", s.groupby(s.index.hour).sum().to_dict())
