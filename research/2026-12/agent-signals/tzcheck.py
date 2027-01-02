from common import *
# 1) triangular consistency at matched raw timestamps, trying hour shifts
def closes(sym):
    d = load_clean(sym, "M15")
    return pd.Series(d.close.values, index=d.timestamp.values)
C = {s: closes(s) for s in ["EURUSD","GBPUSD","AUDUSD","EURGBP","EURJPY","NZDUSD","USDCAD","USDCHF","USDJPY","EURCHF","EURCAD","EURAUD","GBPJPY"]}
tri = [("EURJPY","EURUSD","USDJPY",1),("EURGBP","EURUSD","GBPUSD",-1),("EURCHF","EURUSD","USDCHF",1),
       ("EURCAD","EURUSD","USDCAD",1),("EURAUD","EURUSD","AUDUSD",-1),("GBPJPY","GBPUSD","USDJPY",1)]
for x,a,b,sg in tri:
    for shift in (-3,-2,0,2,3):
        sb = C[b].copy(); sb.index = sb.index + shift*3600_000
        j = pd.concat([C[x].rename("x"), C[a].rename("a"), sb.rename("b")], axis=1, join="inner").dropna()
        r = np.log(j.x) - (np.log(j.a) + sg*np.log(j.b))
        yr = pd.to_datetime(j.index, unit="ms").year
        med = r.abs().median()*1e4
        print(f"{x} vs {a},{b}: shift of {b} by {shift:+d}h  n={len(j)}  median|resid|={med:.2f}bp  by-year", {int(k): round(float(v)*1e4,2) for k,v in r.abs().groupby(yr).median().items() if k in (2016,2019,2022,2024)})
