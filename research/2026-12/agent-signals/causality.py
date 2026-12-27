"""Look-ahead test: scramble every price after a cut time; trades whose entry is at or before the cut must keep
the same entry slot and direction."""
import numpy as np
from build import *

rng = np.random.default_rng(1)
for sym in ("EURUSD", "USDJPY"):
    base = grid_arrays(sym)
    for cut_date in ("2016-03-16T10:15", "2018-10-31T16:00", "2021-06-30T07:45", "2023-09-05T15:00"):
        cut = int((np.datetime64(cut_date, "ms") - T0).astype("int64") // BAR)
        alt = {k: v.copy() for k, v in base.items()}
        noise = np.exp(np.cumsum(rng.normal(0, 0.003, NG - cut - 1)))
        for k in "OHLC":
            alt[k][cut + 1:] *= noise          # bars after the cut
        for k in "HLC":                         # the cut bar is the fill bar: only its open is known
            alt[k][cut] = alt["O"][cut] * (1.02 if k == "H" else 0.98 if k == "L" else 1.01)
        outs = []
        for arrs in (base, alt):
            A = derived({k: v.copy() for k, v in arrs.items()})
            got = {}
            def emit(fam, name, ie, ix, d, px):
                m = ie <= cut
                got[(fam, name)] = (ie[m].copy(), d[m].copy())
            generate(sym, A, emit)
            outs.append(got)
        bad = [k for k in outs[0] if not (np.array_equal(outs[0][k][0], outs[1][k][0]) and np.array_equal(outs[0][k][1], outs[1][k][1]))]
        print(sym, cut_date, "variants", len(outs[0]), "mismatching", len(bad), bad[:4])
