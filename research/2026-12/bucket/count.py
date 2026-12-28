"""Every trade of the replay counted: won, lost, by day, week, month, year, and where the pips go. python3 count.py [latency.csv]"""
import sys

import numpy as np
import pandas as pd

from replay import one_at_a_time

r = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else "latency.csv")
r = r[(r["arm"] == "standing") & (r["bucket"] == "triples_dir10") & (r["path"] != "no entry")]
for ex, g in r.groupby("exit"):
    g = g.sort_values("decision_us")
    g = g[one_at_a_time(g["decision_us"].to_numpy(np.int64), g["exit_us"].to_numpy(np.int64))]
    print(f"\n{ex}, one position at a time: {len(g):,} trades")
    for path in ("target", "stop", "time"):
        p = g.loc[g["path"] == path, "pips"]
        extra = f", of them above 0: {(p > 0).sum():,}" if path == "time" else ""
        print(f"   {path}: {len(p):,}, on average {p.mean():+.2f}, together {p.sum():+,.0f} pips{extra}")
    total = g["pips"].sum()
    print(f"   all together {total:+,.0f}")
    for fee in (0.30, 0.65):
        print(f"   commission {fee:.2f}: {-fee * len(g):+,.0f} -> {total - fee * len(g):+,.0f} pips")
        net, when = (g["pips"] - fee).to_numpy(), pd.to_datetime(g["utc"])
        print(f"      trades above 0: {(net > 0).sum():,} of {len(net):,} ({(net > 0).mean():.1%})")
        for name, freq in (("days", "D"), ("weeks", "W"), ("months", "M"), ("years", "Y")):
            s = pd.Series(net, index=pd.PeriodIndex(when, freq=freq)).groupby(level=0).sum()
            print(f"      {name}: {(s > 0).sum()} won, {(s <= 0).sum()} lost of {len(s)} ({(s > 0).mean():.0%}); average {s.mean():+.1f}, best {s.max():+.0f}, worst {s.min():+.0f}"
                  + (f"; {', '.join(f'{k}: {v:+.0f}' for k, v in s.items())}" if freq == "Y" else ""))
