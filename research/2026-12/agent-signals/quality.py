from common import *
for sym in SYMS:
    d = load_utc(sym)
    bad_hl = int(((d.high < d[["open","close"]].max(axis=1)-1e-9) | (d.low > d[["open","close"]].min(axis=1)+1e-9)).sum())
    r = np.log(d.close).diff()
    big = r.abs() > 0.01
    rev = big & (np.sign(r) != np.sign(r.shift(-1))) & (r.shift(-1).abs() > 0.8*r.abs())
    gap_o = (np.log(d.open) - np.log(d.close.shift())).abs()
    flat = ((d.high==d.low)).mean()
    print(f"{sym}: hl_bad {bad_hl}  |M15 ret|>1% {int(big.sum())}  spike-and-revert {int(rev.sum())}  flat bars {flat:.4f}  first {pd.to_datetime(d.utc.iloc[0],unit='ms')}")
    if rev.sum(): print(pd.DataFrame({"t":pd.to_datetime(d.utc[rev],unit="ms"),"r":r[rev], "r_next": r.shift(-1)[rev]}).head(6).to_string(index=False))
