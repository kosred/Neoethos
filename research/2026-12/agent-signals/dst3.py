from common import *
exec(open("dst.py").read().split("for sym in")[0])
for sym in ["EURUSD","EURGBP","XAUUSD","EURJPY"]:
    d = load_clean(sym, "M15")                                   # raw server stamps
    t = pd.DatetimeIndex(pd.to_datetime(d.timestamp.values, unit="ms"))
    day = t.date
    mm = np.zeros(len(d), bool)
    for a,b in spans: mm |= (day > a) & (day < b)
    for lab, sel in (("mismatch", mm), ("other", ~mm)):
        s = pd.Series(t[sel], index=t[sel])
        fri = s[s.dt.dayofweek==4]; mon = s[s.dt.dayofweek==0]
        last = fri.groupby(fri.dt.date).max().dt.strftime("%H:%M").value_counts().head(3).to_dict()
        first = mon.groupby(mon.dt.date).min().dt.strftime("%H:%M").value_counts().head(3).to_dict()
        print(f"{sym} {lab}: Friday last bar {last}  Monday first bar {first}")
