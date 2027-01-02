"""M1 bars -> EURUSD/GBPUSD .bin files for gen.c; pad holds the New York minute + 420."""
import datetime as dt, pathlib, sys
from zoneinfo import ZoneInfo
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "common"))
import m1_bars

NY, ATH = ZoneInfo("America/New_York"), ZoneInfo("Europe/Athens")
for sym in ("EURUSD", "GBPUSD"):
    ms, px = m1_bars.load(sym)
    uniq, idx = np.unique(ms // 86400000, return_inverse=True)
    ahead = []  # minutes the server clock is ahead of New York: 420, or 360 when US and EU differ
    for d in uniq:
        noon = dt.datetime.combine(dt.date(1970, 1, 1) + dt.timedelta(days=int(d)), dt.time(12))
        ny = noon.replace(tzinfo=ATH).astimezone(NY)
        ahead.append(int((noon - ny.replace(tzinfo=None)).total_seconds() // 60))
    pad = ((ms % 86400000) // 60000 - np.array(ahead)[idx] + 420) % 1440
    m1_bars.write(sym, ms, px, pad)
