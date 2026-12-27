"""Cache M1 bars as UTC arrays (open/high/low/close), 2012-2024 only."""
import datetime as dt, collections, os, sys
from zoneinfo import ZoneInfo
import numpy as np, pandas as pd, vortex

UTC, NY = dt.timezone.utc, ZoneInfo("America/New_York")
SEAL = 1735689600000
DATA = os.environ.get("NEO_DATA", "/home/claude/data")
SYMS = ["EURUSD", "GBPUSD", "AUDUSD", "NZDUSD", "USDJPY", "USDCHF", "USDCAD"]

def to_utc_if_broker(ms):
    gaps = np.nonzero(np.diff(ms) > 30 * 3600 * 1000)[0]
    opens = collections.Counter(dt.datetime.fromtimestamp(ms[i + 1] / 1000, UTC).strftime("%a %H") for i in gaps)
    if not opens.most_common(1)[0][0].startswith("Mon"):
        return ms, False
    stamp = pd.to_datetime(ms, unit="ms").tz_localize("Europe/Athens", ambiguous=True, nonexistent="shift_forward")
    return stamp.tz_convert("UTC").tz_localize(None).astype("datetime64[ms]").astype("int64").to_numpy(), True

for sym in SYMS:
    root = f"{DATA}/x" if sym == "EURUSD" else f"{DATA}/syms/{sym}/x"
    t = vortex.open(f"{root}/symbol={sym}/timeframe=M1/data.vortex").to_arrow().read_all()
    ms = t["timestamp"].to_numpy().astype(np.int64)
    px = {k: t[k].to_numpy().astype(np.float64) for k in ("open", "high", "low", "close")}
    keep = (ms < SEAL) & (px["open"] > 0)
    ms = ms[keep]
    px = {k: v[keep] for k, v in px.items()}
    ms, broker = to_utc_if_broker(ms)
    if broker:  # late-2014 broken weeks
        ok = ~((ms >= 1416873600000) & (ms < 1420070400000))
        ms = ms[ok]
        px = {k: v[ok] for k, v in px.items()}
    order = np.argsort(ms, kind="stable")
    np.savez(f"m1_{sym}.npz", ms=ms[order], **{k: v[order] for k, v in px.items()})
    print(sym, "broker" if broker else "UTC", len(ms),
          dt.datetime.fromtimestamp(ms[0] / 1000, UTC).date(), dt.datetime.fromtimestamp(ms[-1] / 1000, UTC).date())
