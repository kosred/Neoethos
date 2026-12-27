from common import *
def s(sym):
    d = load_utc(sym); return pd.Series(np.log(d.close.values), index=d.utc.values)
eur = (s("EURCHF") - s("USDCHF"))
j = pd.concat([s("EURUSD").rename("a"), eur.rename("b")], axis=1, join="inner").dropna()
r = pd.Series((j.a - j.b).abs().values*1e4, index=pd.to_datetime(j.index, unit="ms"))
big = r[r>10]
for y in (2016, 2018, 2022):
    b = big[big.index.year==y]
    print(y, "n>10bp", len(b), "top days", b.index.date.astype(str).tolist() and pd.Series(b.index.date.astype(str)).value_counts().head(8).to_dict())
# flips (bar up then fully down) per ISO week near the corrupted patch
for sym in ["EURUSD","AUDUSD","EURGBP","EURJPY","GBPUSD"]:
    d = load_utc(sym); t = pd.to_datetime(d.utc, unit="ms")
    lr = np.log(d.close).diff()
    flip = (lr.abs()>0.002) & (lr.shift(-1).abs()>0.002) & (np.sign(lr)!=np.sign(lr.shift(-1))) & ((lr+lr.shift(-1)).abs() < 0.3*lr.abs())
    m = (t>="2014-10-01") & (t<"2015-03-01")
    w = t[flip & m].dt.to_period("W").value_counts().sort_index()
    print(sym, {str(k).split("/")[0]: int(v) for k,v in w.items()})
