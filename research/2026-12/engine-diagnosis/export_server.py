"""H4/D1 of one symbol from the release, in its own broker-server stamps."""
import sys, pandas as pd, vortex
data, out, symbol = sys.argv[1:4]
for tf in ("H4", "D1"):
    t = vortex.open(f"{data}/symbol={symbol}/timeframe={tf}/data.vortex").to_arrow().read_all()
    d = pd.DataFrame({k: t[k].to_numpy() for k in ("timestamp", "open", "high", "low", "close", "volume")})
    d = d[(d[["open", "high", "low", "close"]] > 0).all(axis=1)]
    d = d[d.timestamp.diff().fillna(1) > 0].rename(columns={"timestamp": "timestamp_ms"})
    d.to_csv(f"{out}/{tf}.csv", index=False, float_format="%.6f")
    print(symbol, tf, len(d), pd.to_datetime(d.timestamp_ms.iloc[0], unit="ms"))
