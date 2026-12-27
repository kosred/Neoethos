from common import *
d = load_utc("EURGBP")
t = pd.to_datetime(d.utc, unit="ms")
m = (t >= "2014-12-18 15:00") & (t < "2014-12-18 17:00")
print(d[m].assign(t=t[m])[["t","open","high","low","close","volume"]].to_string(index=False))
# scan: days where M15 close jumps back and forth
for sym in ["EURUSD","GBPUSD","AUDUSD","EURGBP","EURJPY"]:
    d = load_utc(sym); t = pd.to_datetime(d.utc, unit="ms")
    r = np.log(d.close).diff()
    thr = 0.003
    flip = (r.abs()>thr) & (r.shift(-1).abs()>thr) & (np.sign(r)!=np.sign(r.shift(-1))) & ((r+r.shift(-1)).abs() < 0.3*r.abs())
    days = t[flip].dt.date.value_counts().sort_index()
    print(sym, "flip bars", int(flip.sum()), "days with >=3:", [(str(k), int(v)) for k,v in days.items() if v>=3][:40])
