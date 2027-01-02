from common import *
def closes(sym):
    d = load_clean(sym, "M15")
    return pd.Series(d.close.values, index=d.timestamp.values)
def utc_to_server_ms(ts):
    u = pd.DatetimeIndex(pd.to_datetime(ts, unit="ms")).tz_localize("UTC")
    ny = u.tz_convert("America/New_York").tz_localize(None)
    return (ny + pd.Timedelta(hours=7)).astype("datetime64[ms]").astype("int64")
B = ["NZDUSD","USDCAD","USDCHF","USDJPY","EURCHF","EURCAD","EURAUD","GBPJPY"]
C = {s: closes(s) for s in SYMS if s!="XAUUSD"}
tri = [("EURJPY","EURUSD","USDJPY",1),("EURCHF","EURUSD","USDCHF",1),("EURCAD","EURUSD","USDCAD",1),("EURAUD","EURUSD","AUDUSD",-1),("GBPJPY","GBPUSD","USDJPY",1),("EURGBP","EURUSD","GBPUSD",-1)]
for name, conv in [("B is raw==server", lambda s: s), ("B is UTC", utc_to_server_ms), ("B is UTC+2 fixed", lambda t: utc_to_server_ms(t-2*3600_000)), ("B is UTC+3 fixed", lambda t: utc_to_server_ms(t-3*3600_000))]:
    D = dict(C)
    for s in B:
        x = C[s]; y = x.copy(); y.index = conv(x.index.values); D[s] = y[~y.index.duplicated()]
    out = []
    for x,a,b,sg in tri:
        j = pd.concat([D[x].rename("x"), D[a].rename("a"), D[b].rename("b")], axis=1, join="inner").dropna()
        r = (np.log(j.x) - (np.log(j.a) + sg*np.log(j.b))).abs()*1e4
        m = pd.to_datetime(j.index, unit="ms").month
        out.append(f"{x}: med {r.median():.2f}bp p90 {r.quantile(.9):.2f} (DecFeb {r[m.isin([12,1,2])].median():.2f}, May-Sep {r[m.isin([5,6,7,8,9])].median():.2f}, Mar/Nov {r[m.isin([3,11])].median():.2f})")
    print(name); print("   " + "\n   ".join(out))
