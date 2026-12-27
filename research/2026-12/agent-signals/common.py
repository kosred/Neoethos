import os, numpy as np, pandas as pd, vortex
import pyarrow as pa
pa.set_cpu_count(1); pa.set_io_thread_count(1)
CUT = np.datetime64("2025-01-01").astype("datetime64[ms]").astype("int64")   # sealed period, server time (stricter than UTC)
SYMS = "EURUSD GBPUSD AUDUSD NZDUSD USDCAD USDCHF USDJPY EURGBP EURCHF EURCAD EURAUD EURJPY GBPJPY XAUUSD".split()
def path(sym, tf):
    base = "/home/claude/data/x" if sym == "EURUSD" else f"/home/claude/data/syms/{sym}/x"
    return f"{base}/symbol={sym}/timeframe={tf}/data.vortex"
def load_raw(sym, tf):
    """server-time bars strictly before 2025-01-01; sealed rows are dropped before anything else looks at them"""
    t = vortex.open(path(sym, tf)).to_arrow().read_all()
    ts = t["timestamp"].to_numpy()
    keep = ts < CUT
    d = pd.DataFrame({k: t[k].to_numpy()[keep] for k in ("timestamp", "open", "high", "low", "close", "volume")})
    return d

def load_clean(sym, tf):
    d = load_raw(sym, tf)
    d = d[(d[["open","high","low","close"]] > 0).all(axis=1)].reset_index(drop=True)
    return d
def server_to_utc_ms(ts_ms):
    server = pd.to_datetime(ts_ms, unit="ms")
    ny = (server - pd.Timedelta(hours=7)).dt.tz_localize("America/New_York", ambiguous=True, nonexistent="shift_forward")
    return ny.dt.tz_convert("UTC").dt.tz_localize(None).astype("datetime64[ms]").astype("int64")

SERVER_SYMS = {"EURUSD","GBPUSD","AUDUSD","EURGBP","EURJPY","XAUUSD"}          # stamped NY+7 (checked: tzcheck*.py)
UTC_SYMS    = {"NZDUSD","USDCAD","USDCHF","USDJPY","EURCHF","EURCAD","EURAUD","GBPJPY"}  # already true UTC
def load_utc(sym, tf="M15"):
    d = load_clean(sym, tf)
    if sym in SERVER_SYMS:
        utc = server_to_utc_ms(d.timestamp).values
    else:
        utc = d.timestamp.values
    d = d.assign(utc=utc)
    d = d[d.utc.diff().fillna(1) > 0].reset_index(drop=True)
    assert d.utc.max() < CUT
    return d
