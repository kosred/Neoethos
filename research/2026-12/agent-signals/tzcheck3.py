from common import *
for sym in ["EURUSD","EURGBP","USDJPY","USDCAD","NZDUSD","XAUUSD"]:
    d = load_clean(sym, "M15")
    t = pd.DatetimeIndex(pd.to_datetime(d.timestamp.values, unit="ms"))
    rng = (d.high - d.low).values
    v = d.volume.values
    month = t.month
    hm = t.hour*100 + t.minute
    print(sym)
    for lab, mm in (("Jan/Dec", [1,12]), ("Jun/Jul", [6,7])):
        m = np.isin(month, mm)
        g = pd.DataFrame({"hm": hm[m], "r": rng[m], "v": v[m]}).groupby("hm").median()
        top = g.r.sort_values(ascending=False).head(5)
        print("  ", lab, "largest median M15 range at (raw stamp):", [f"{int(k):04d}:{x/g.r.median():.2f}x" for k, x in top.items()])
    # weekly first/last bar of week
    w = pd.Series(t, index=t).groupby(t.to_period("W-SAT"))
    first = w.min(); last = w.max()
    for lab, mm in (("Jan/Dec", [1,12]), ("Jun/Jul", [6,7])):
        f = first[first.dt.month.isin(mm)]; l = last[last.dt.month.isin(mm)]
        print("  ", lab, "week first", f.dt.strftime("%a %H:%M").value_counts().head(3).to_dict(), "last", l.dt.strftime("%a %H:%M").value_counts().head(3).to_dict())
