# bid behaviour in the first bar of the server day (SERVER feed) and at 17:00 NY (UTC feed)
from build import *
TOD = (UMIN.astype(int))
ny_h = (NYMIN - TOD) % 1440            # NY offset in minutes (mod 1440): 1200 = EDT, 1140 = EST
srv = pd.DatetimeIndex(GRID).tz_convert("Europe/Athens")
srv_min = np.asarray(srv.hour) * 60 + np.asarray(srv.minute)
yr = np.asarray(GRID.year)
for sym in ["EURUSD", "GBPUSD", "AUDUSD", "EURGBP", "EURJPY", "USDJPY", "GBPJPY", "USDCHF"]:
    A = derived(grid_arrays(sym)); pip = PIP[sym]
    O, CFF, EX = A["O"], A["CFF"], A["EX"]
    t0 = np.flatnonzero(((srv_min == 0) if sym in SERVER_SYMS else (NYMIN == 17 * 60)) & EX)
    t0 = t0[(t0 > 10) & (t0 < NG - 100)]
    t0 = t0[EX[t0 + 1]]
    out = []
    for lab, m in (("12-19", (yr[t0] >= 2012) & (yr[t0] <= 2019)), ("20-24", yr[t0] >= 2020)):
        s = t0[m]
        jump = np.nanmean(O[s] - CFF[s - 1]) / pip          # previous close -> first open
        back = np.nanmean(O[s + 1] - O[s]) / pip            # first open -> 15 min later
        h1 = np.nanmean(CFF[s + 7] - CFF[s - 1]) / pip      # previous close -> 2 h later
        out.append(f"{lab}: jump {jump:+5.1f}  next15m {back:+5.1f}  2h net {h1:+5.1f}  n={len(s)}")
    print(f"{sym:7s} {'server-day 1st bar' if sym in SERVER_SYMS else '17:00 NY bar (UTC feed)':24s}", " | ".join(out))
