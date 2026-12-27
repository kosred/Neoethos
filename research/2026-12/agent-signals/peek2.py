from common import *
for sym in SYMS:
    d = load_raw(sym, "M15")
    bad = ~(d[["open","high","low","close"]] > 0).all(axis=1)
    nbad = int(bad.sum()); d = d[~bad]
    s = pd.to_datetime(d.timestamp, unit="ms")
    yrs = s.dt.year.value_counts().sort_index().to_dict()
    print(sym, "bars", len(d), "bad", nbad, str(s.iloc[0]), str(s.iloc[-1]))
    print("   per year", yrs)
    print("   dow", s.dt.dayofweek.value_counts().sort_index().to_dict(), " dup ts", int(s.duplicated().sum()))
