"""The broker clock is Europe/Athens (EU daylight saving), checked against UTC-stamped files (Berlin before 24/11/2014). Write M5 bars with
London minute-of-day; drop December 2014 (broken prices) and 2025+ (sealed)."""
import csv, datetime as dt, pathlib, sys
from zoneinfo import ZoneInfo

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "common"))
from m1_bars import athens

NY, LON = ZoneInfo("America/New_York"), ZoneInfo("Europe/London")
END_MS = 1735689600000  # 2025-01-01
cache, out, kept = {}, open("m5.txt", "w"), 0
with open("../csv/M5.csv") as f:
    r = csv.reader(f); next(r)
    for row in r:
        ms = int(row[0])
        if ms >= END_MS:
            break
        t = dt.datetime(1970, 1, 1) + dt.timedelta(milliseconds=athens(ms))
        if t.year < 2012 or (t.year == 2014 and t.month == 12):
            continue
        d = t.date()
        if d not in cache:
            noon = dt.datetime.combine(d, dt.time(12))
            cache[d] = 120  # London is always 2 h behind the broker clock
        lm = t.hour * 60 + t.minute - cache[d]
        out.write(f"{d.toordinal()} {d.year} {lm} {row[1]} {row[2]} {row[3]} {row[4]}\n")
        kept += 1
print("bars", kept, "server minus London (min):", sorted(set(cache.values())))
