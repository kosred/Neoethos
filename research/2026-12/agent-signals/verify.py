from common import *
def s(sym, col="close"):
    d = load_utc(sym); return pd.Series(np.log(d[col].values), index=d.utc.values)
eur = (s("EURCHF") - s("USDCHF"))                      # EURUSD implied, group B only
eur2 = (s("EURCAD") - s("USDCAD"))
implied = {"EURUSD": eur, "GBPUSD": s("GBPJPY") - s("USDJPY"), "EURJPY": eur + s("USDJPY")}
implied["AUDUSD"] = eur - s("EURAUD")
implied["EURGBP"] = eur - implied["GBPUSD"]
implied["EURUSD2"] = eur2
for sym, imp in implied.items():
    a = s(sym[:6]); j = pd.concat([a.rename("a"), imp.rename("b")], axis=1, join="inner").dropna()
    r = (j.a - j.b).abs()*1e4
    q = pd.to_datetime(j.index, unit="ms").to_period("Q")
    g = r.groupby(q)
    tab = pd.DataFrame({"med": g.median(), "p99": g.quantile(.99), "f10": g.apply(lambda x:(x>10).mean())})
    print(sym, " ".join(f"{str(i)}:{v.med:.1f}/{v.p99:.0f}/{v.f10*100:.1f}%" for i, v in tab.iterrows() if i.year<2019 or i.quarter==2))
