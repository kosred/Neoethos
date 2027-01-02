import numpy as np
cost = 0.8 + 2*0.1 + 2*3.0/9.2  # spread + slippage + commission, pips per round trip
for tf in ["M5","M15","M30","H1","H4"]:
    d = np.loadtxt(f"/home/claude/work/csv/{tf}.csv", delimiter=",", skiprows=1, usecols=(0,2,3,4))
    d = d[(d[:,0] >= 1546300800000) & (d[:,0] < 1735689600000)]
    h, l, c = d[:,1], d[:,2], d[:,3]
    prev = np.r_[c[0], c[:-1]]
    tr = np.maximum(h-l, np.maximum(abs(h-prev), abs(l-prev)))
    atr = np.convolve(tr, np.ones(14)/14, "valid") / 0.0001
    m = np.median(atr)
    print(f"{tf:4} bars={len(c):7d} median ATR={m:5.1f} pips  cost/ATR={cost/m*100:4.0f}%")
print(f"round-trip cost {cost:.2f} pips")
