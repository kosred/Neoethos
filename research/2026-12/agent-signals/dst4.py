from common import *
exec(open("dst.py").read().split("for sym in")[0])
def in_mm(utc_ms):
    day = pd.DatetimeIndex(pd.to_datetime(utc_ms, unit="ms")).date
    mm = np.zeros(len(day), bool)
    for x,y in spans: mm |= (day > x) & (day < y)
    return mm
def server(sym):
    d = load_clean(sym, "M15")
    srv = pd.DatetimeIndex(pd.to_datetime(d.timestamp.values, unit="ms"))
    utc = srv.tz_localize("Europe/Athens", ambiguous="NaT", nonexistent="NaT").tz_convert("UTC").tz_localize(None)
    s = pd.Series(np.log(d.close.values), index=utc); return s[s.index.notna()]
def utc_sym(sym):
    d = load_clean(sym, "M15"); return pd.Series(np.log(d.close.values), index=pd.to_datetime(d.timestamp.values, unit="ms"))
eur = utc_sym("EURCHF") - utc_sym("USDCHF"); jpy = utc_sym("USDJPY")
for name, a, b in [("EURUSD", server("EURUSD"), eur), ("GBPUSD", server("GBPUSD"), utc_sym("GBPJPY")-jpy), ("EURJPY", server("EURJPY"), eur+jpy), ("AUDUSD", server("AUDUSD"), eur-utc_sym("EURAUD"))]:
    j = pd.concat([a.rename("a"), b.rename("b")], axis=1, join="inner").dropna()
    r = (j.a-j.b).abs().values*1e4; mm = in_mm((j.index.values.astype("datetime64[ms]")).astype("int64"))
    print(f"{name} with server=EET: mismatch weeks median {np.median(r[mm]):.2f}bp  p99 {np.quantile(r[mm],.99):.1f} | other weeks median {np.median(r[~mm]):.2f}bp p99 {np.quantile(r[~mm],.99):.1f}")
