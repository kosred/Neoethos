from common import *
exec(open("dst.py").read().split("for sym in")[0])
def s(sym):
    d = load_utc(sym); return pd.Series(np.log(d.close.values), index=d.utc.values)
a = s("EURUSD"); ec, uc = s("EURCHF"), s("USDCHF")
def in_mm(idx):
    day = pd.DatetimeIndex(pd.to_datetime(idx, unit="ms")).date
    mm = np.zeros(len(idx), bool)
    for x,y in spans: mm |= (day > x) & (day < y)
    return mm
imp = ec - uc
for shift in (-1,0,1):
    b = imp.copy(); b.index = b.index + shift*3600_000
    j = pd.concat([a.rename("a"), b.rename("b")], axis=1, join="inner").dropna()
    r = (j.a-j.b).abs().values*1e4; mm = in_mm(j.index.values)
    print(f"B shifted {shift:+d}h: mismatch weeks median {np.median(r[mm]):.2f}bp   other weeks median {np.median(r[~mm]):.2f}bp")
# B-only and A-only checks: the 8:30 NY spike by week type, per year
for sym in ["EURUSD","USDJPY","USDCAD"]:
    d = load_utc(sym); t = pd.DatetimeIndex(pd.to_datetime(d.utc, unit="ms"))
    mm = in_mm(d.utc.values)
    g = pd.DataFrame({"hm": t.hour*100+t.minute, "r": (d.high-d.low).values, "dom": t.day, "wd": t.dayofweek})
    nfp = (g.wd==4)&(g.dom<=7)&mm        # first-Friday payrolls inside mismatch weeks
    top = g[nfp].groupby("hm").r.mean().sort_values(ascending=False).head(3)
    print(sym, "payroll Fridays inside mismatch weeks: biggest M15 bars at", [int(k) for k in top.index], "n days", int(nfp.sum()/80))
