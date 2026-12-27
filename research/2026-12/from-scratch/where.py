import sys, pandas as pd, numpy as np
from zoneinfo import ZoneInfo
names=["EURUSD","GBPUSD","AUDUSD","NZDUSD","USDJPY","USDCHF","USDCAD","EURGBP","EURJPY","GBPJPY","EURCHF","EURAUD","EURCAD"]
r=pd.read_csv(f"panel_trades_h{sys.argv[1]}_{sys.argv[2]}.csv", parse_dates=["t"])
r["hour_ny"]=r.t.dt.tz_convert(ZoneInfo("America/New_York")).dt.hour
r["year"]=r.t.dt.year
g=r.groupby("hour_ny").agg(n=("net","size"),gross=("gross","mean"),net=("net","sum"))
print("by New York hour (trades, gross/trade, net total):"); print("  "+"  ".join(f"{h}:{a.n},{a.gross:+.1f},{a.net:+.0f}" for h,a in g.iterrows()))
g=r.groupby("pair").agg(n=("net","size"),gross=("gross","mean"),net=("net","sum"))
print("by pair:"); print("  "+"  ".join(f"{names[p]}:{a.n},{a.gross:+.1f},{a.net:+.0f}" for p,a in g.iterrows()))
q=r[~r.hour_ny.isin([16,17,18,19,20])]
print("without entries 16:00-20:59 New York: trades",len(q),"gross",round(q.gross.mean(),2),"net",round(q.net.mean(),2))
print("  year net: "+"  ".join(f"{y}:{v:+.0f}" for y,v in q.groupby("year").net.sum().items()))
