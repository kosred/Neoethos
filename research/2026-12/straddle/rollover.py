# Is the hour-23 "edge" the spread widening at the daily rollover (bid-only bars)?
import csv, statistics as st, datetime as dt
SEALED = 1735689600000
rows = []
with open("../csv/M5.csv") as f:
    next(f)
    for line in f:
        t, o, h, l, c, v = line.split(",")
        t = int(t)
        if t >= SEALED: break
        rows.append((t, float(o), float(h), float(l), float(c)))
by = {}
for t, o, h, l, c in rows:
    m = (t // 60000) % 1440            # minute of the server day
    by.setdefault(m, []).append(((o - l) * 1e4, (h - o) * 1e4, (c - o) * 1e4))
print("server time | median dip below open | median rise above open (pips)")
for m in (23*60+45, 23*60+50, 23*60+55, 0, 5, 10, 15, 30, 60, 12*60):
    if m in by:
        d = [x[0] for x in by[m]]; u = [x[1] for x in by[m]]
        print(f"  {m//60:02d}:{m%60:02d}      {st.median(d):5.1f}  (p90 {sorted(d)[int(.9*len(d))]:5.1f})   {st.median(u):5.1f}  (p90 {sorted(u)[int(.9*len(u))]:5.1f})   n={len(d)}")
