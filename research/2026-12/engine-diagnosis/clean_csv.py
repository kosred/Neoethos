"""DIAGNOSTIC: drop broken December 2014, replace junk tick volume with the usual
volume of that weekday and hour. usage: clean_csv.py IN_DIR OUT_DIR"""
import sys
import pandas as pd

src, out = sys.argv[1:3]
for tf in ("H4", "D1"):
    d = pd.read_csv(f"{src}/{tf}.csv")
    t = pd.to_datetime(d.timestamp_ms, unit="ms")
    keep = ~((t >= "2014-12-01") & (t < "2015-01-01"))
    d, t = d[keep].copy(), t[keep]
    usual = d.volume[t.dt.year == 2013].median()
    junk = d.volume > 100 * usual
    clean = ~junk & ((t < "2014-11-01") | (t >= "2017-10-01")) & (t < "2020-01-01")
    slot = t.dt.dayofweek * 24 + (t.dt.hour if tf == "H4" else 0)
    typical = d.volume[clean].groupby(slot[clean]).median()
    d.loc[junk, "volume"] = slot[junk].map(typical).fillna(usual).values
    d.to_csv(f"{out}/{tf}.csv", index=False, float_format="%.6f")
    print(tf, "rows", len(d), "junk volume replaced", int(junk.sum()), "usual", usual, "max now", d.volume.max())
