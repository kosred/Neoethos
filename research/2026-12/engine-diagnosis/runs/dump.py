import sys, numpy as np, vortex, datetime as dt
root="/home/claude/data/x/symbol=EURUSD"
for tf in ["M15","H1","H4","D1","M5","M1"]:
    t=vortex.open(f"{root}/timeframe={tf}/data.vortex").to_arrow().read_all()
    a={k:t[k].to_numpy() for k in t.column_names}
    bad=(a["open"]<=0)|(a["high"]<=0)|(a["low"]<=0)|(a["close"]<=0)
    good=~bad
    incons=(a["high"][good]<np.maximum(a["open"][good],a["close"][good])-1e-9)|(a["low"][good]>np.minimum(a["open"][good],a["close"][good])+1e-9)
    ts=a["timestamp"]
    print(tf,"rows",len(ts),"nonpositive",int(bad.sum()),"ohlc_inconsistent",int(incons.sum()),
          "dup_ts",int(len(ts)-len(np.unique(ts))),"unsorted",int((np.diff(ts)<=0).sum()),
          dt.datetime.fromtimestamp(ts[0]/1000,dt.UTC).date(),dt.datetime.fromtimestamp(ts[-1]/1000,dt.UTC).date())
    if bad.any():
        i=np.flatnonzero(bad)[:3]; print("   sample bad:",[(str(dt.datetime.fromtimestamp(ts[j]/1000,dt.UTC)),a["open"][j],a["high"][j],a["low"][j],a["close"][j]) for j in i])
        print("   bad years:",sorted(set(dt.datetime.fromtimestamp(x/1000,dt.UTC).year for x in ts[bad])))
    np.save(f"/home/claude/work/{tf}.npy", np.stack([ts[good].astype(np.float64),a["open"][good],a["high"][good],a["low"][good],a["close"][good],a["volume"][good]]))
