"""Do strategies that use the planted column actually do better, and does the GA notice?"""
import json, sys, glob
import numpy as np
import pandas as pd

for run in sys.argv[1:]:
    g = json.load(open(glob.glob(f"{run}/*-genes.json")[0]))
    cand, name = g["candidates"], g["replaced"]
    uses = np.array([name in c["names"] for c in cand])
    fit = np.array([c["fitness"] for c in cand])
    order = sorted(range(len(cand)), key=lambda i: -fit[i])
    step = max(len(order) // 1500, 1)
    pick = order[:500] + order[500::step]
    d = pd.read_csv(glob.glob(f"{run}/*-pips.csv")[0])
    assert len(d) == len(pick)
    d["uses"] = uses[pick]
    print(f"{run.split('/')[-1]}: planted column = {name!r}; used by {uses.sum()} of {len(cand)} "
          f"({100*uses.mean():.1f}%); in top500 by fitness: {uses[order[:500]].sum()}")
    for u in (True, False):
        s = d[d.uses == u]
        out = [f"   {'uses it   ' if u else 'without it'} n={len(s):4d}"]
        for w in ("train", "unseen", "hold"):
            m = s[s[f"n_{w}"] > 0]
            out.append(f"{w} {(m[f'pips_{w}']/m[f'n_{w}']).median():+6.1f}p")
        out.append(f"median fitness {np.median(fit[pick][d.uses.values == u]):.4f}")
        print("  ".join(out))
    q = np.quantile(fit, [0.5, 0.99, 1])
    print(f"   fitness quantiles 50/99/100%: {q.round(5)}; top500 spread {fit[order[0]] - fit[order[499]]:.6f}")
