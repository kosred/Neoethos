from common import *
for sym in ["XAUUSD","USDJPY","EURUSD"]:
    for tf in ["M5","H1","D1"]:
        d = load_clean(sym, tf)
        s = pd.to_datetime(d.timestamp, unit="ms")
        print(sym, tf, len(d), str(s.iloc[0]), str(s.iloc[-1]), s.dt.year.value_counts().sort_index().to_dict())
