# EURJPY long from 19:00 UTC: exit at 21:00 UTC (as in F2a) against exit 30 min before 17:00 New York
from build import *
A = derived(grid_arrays("EURJPY")); O, EX = A["O"], A["EX"]
ie = np.flatnonzero((UMIN == 19 * 60) & EX); ie = ie[ie < NG - 16]
day = ie // 96
pre = np.full(NG // 96, -1); m = np.flatnonzero(NYMIN == 16 * 60 + 30); pre[m // 96] = m
yr = np.asarray(GRID.year)[ie]
for lab, ix in (("exit 21:00 UTC (touches rollover)", ie + 8), ("exit 16:30 New York", pre[day])):
    ok = (ix > ie) & EX[ix]
    g = (O[ix] - O[ie]) / 0.01
    for p, mm in (("2012-19", (yr >= 2012) & (yr <= 2019)), ("2020-24", yr >= 2020)):
        s = ok & mm
        print(f"{lab:36s} {p}: n={s.sum()} gross {g[s].mean():5.2f}  net {g[s].mean()-1.35:5.2f}")
