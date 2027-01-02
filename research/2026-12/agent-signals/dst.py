from common import *
import datetime as dt
def nth_sunday(y, m, n):
    d = dt.date(y, m, 1); d += dt.timedelta((6 - d.weekday()) % 7); return d + dt.timedelta(7*(n-1))
def last_sunday(y, m):
    d = dt.date(y, m+1, 1) - dt.timedelta(1); return d - dt.timedelta((d.weekday()+1) % 7)
spans = []
for y in range(2012, 2025):
    spans.append((nth_sunday(y,3,2), last_sunday(y,3)))      # US on DST, EU not yet
    spans.append((last_sunday(y,10), nth_sunday(y,11,1)))    # EU off DST, US not yet
for sym in ["EURUSD","GBPUSD","USDCAD","USDCHF","NZDUSD","USDJPY"]:
    d = load_utc(sym); t = pd.DatetimeIndex(pd.to_datetime(d.utc, unit="ms"))
    day = t.date
    mm = np.zeros(len(d), bool)
    for a,b in spans: mm |= (day > a) & (day < b)
    g = pd.DataFrame({"hm": t.hour*100+t.minute, "r": (d.high-d.low).values, "wd": t.dayofweek})[mm]
    med = g.groupby("hm").r.mean()
    base = med.median()
    print(f"{sym}: DST-mismatch weeks, mean range / typical:  12:30 {med.get(1230)/base:.2f}  13:30 {med.get(1330)/base:.2f}  | 14:00 {med.get(1400)/base:.2f} 15:00 {med.get(1500)/base:.2f}  07:00 {med.get(700)/base:.2f} 08:00 {med.get(800)/base:.2f}")
