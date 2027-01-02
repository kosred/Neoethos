# how far the bid stretches in the bars around the server-day change (EURUSD, pips from previous close)
from build import *
srv = pd.DatetimeIndex(GRID).tz_convert("Europe/Athens")
srv_min = np.asarray(srv.hour) * 60 + np.asarray(srv.minute)
yr = np.asarray(GRID.year)
for sym in ["EURUSD", "EURGBP", "EURJPY"]:
    A = derived(grid_arrays(sym)); pip = PIP[sym]
    H, L, CFF, EX = A["H"], A["L"], A["CFF"], A["EX"]
    for hh, mm in ((21, 0), (23, 0), (23, 45), (0, 0), (0, 15), (0, 30), (1, 0)):
        s = np.flatnonzero((srv_min == hh * 60 + mm) & EX); s = s[s > 10]
        out = [f"{lab}: up {np.nanmean(H[s[m]]-CFF[s[m]-1])/pip:4.1f} down {np.nanmean(CFF[s[m]-1]-L[s[m]])/pip:4.1f}"
               for lab, m in (("12-19", (yr[s] >= 2012) & (yr[s] <= 2019)), ("20-24", yr[s] >= 2020))]
        print(f"{sym} server {hh:02d}:{mm:02d}", " | ".join(out))
