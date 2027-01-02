"""Export one symbol's H4/D1 bars from the release and relabel them in UTC.

The release is in New-York-close broker time (NY + 7h); the engine reads UTC.
usage: python3 -I prep_sym.py DATASET_DIR OUT_DIR SYMBOL
"""
import sys
import numpy as np
import pandas as pd
import vortex

data, out, symbol = sys.argv[1:4]
for tf in ("H4", "D1"):
    table = vortex.open(f"{data}/symbol={symbol}/timeframe={tf}/data.vortex").to_arrow().read_all()
    d = pd.DataFrame({k: table[k].to_numpy() for k in ("timestamp", "open", "high", "low", "close", "volume")})
    d = d[(d[["open", "high", "low", "close"]] > 0).all(axis=1)]
    server = pd.to_datetime(d.timestamp, unit="ms")
    ny = (server - pd.Timedelta(hours=7)).dt.tz_localize("America/New_York", ambiguous=True, nonexistent="shift_forward")
    d["timestamp_ms"] = ny.dt.tz_convert("UTC").dt.tz_localize(None).astype("datetime64[ms]").astype("int64")
    d = d[d.timestamp_ms.diff().fillna(1) > 0]
    d[["timestamp_ms", "open", "high", "low", "close", "volume"]].to_csv(f"{out}/{tf}.csv", index=False, float_format="%.6f")
    print(symbol, tf, len(d), str(server.iloc[0])[:10], str(server.iloc[-1])[:10])
