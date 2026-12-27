from common import *
for sym in SYMS:
    d = load_utc(sym); t = pd.to_datetime(d.utc, unit="ms")
    big = d.volume > 1e6
    q = d.volume[~big].quantile([.5,.99,.9999]).round().tolist()
    days = t[big].dt.date.value_counts().sort_index()
    yrs = t[big].dt.year.value_counts().sort_index().to_dict()
    print(f"{sym}: vol q50/99/99.99 {q}  garbage-volume bars {int(big.sum())} by year {yrs}  days {len(days)}", (str(days.index.min()), str(days.index.max())) if len(days) else "")
