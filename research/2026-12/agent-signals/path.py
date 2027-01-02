from build import *
def O(sym): return grid_arrays(sym)["O"]
ej = O("EURJPY"); imp = O("EURCHF")/O("USDCHF")*O("USDJPY"); gj = O("GBPJPY"); uj = O("USDJPY")
ucls = {"summer": (NYMIN - UMIN.astype(int)) % 1440 == 1200, "winter": (NYMIN - UMIN.astype(int)) % 1440 == 1140}
yr = np.asarray(GRID.year)
marks = [(18,0),(19,0),(20,0),(20,30),(20,45),(21,0),(21,15),(21,30),(22,0),(22,30),(23,0)]
nd = NG // 96
for season, m in ucls.items():
    sd = np.flatnonzero(m.reshape(nd, 96)[:, 72]); sd = sd[(yr[sd*96] >= 2016) & (yr[sd*96] <= 2024) & (sd < nd-1)]
    print(season, "mean bid-open change from 18:00 UTC, pips (days with all sources)")
    base = 72
    rows = {}
    for name, x in (("EURJPY(server feed)", ej), ("EURJPY implied (UTC feed)", imp), ("USDJPY", uj), ("GBPJPY", gj)):
        X = x.reshape(nd, 96)[sd]
        cols = [h*4 + mm//15 for h, mm in marks]
        Y = (X[:, cols] - X[:, [base]]) / 0.01
        ok = ~np.isnan(Y).any(1)
        rows[name] = (np.nanmean(Y[ok], 0), int(ok.sum()))
    print("  time " + " ".join(f"{h:02d}:{mm:02d}" for h, mm in marks))
    for k, (v, n) in rows.items():
        print(f"  {k:27s}" + " ".join(f"{a:5.1f}" for a in v), " n", n)
