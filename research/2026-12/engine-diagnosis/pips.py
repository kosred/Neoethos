"""Summarise the per-trade pip diagnostic of one run."""
import sys
import numpy as np
import pandas as pd

for path in sys.argv[1:]:
    d = pd.read_csv(path)
    top = d.head(500)  # ranked by GA fitness
    for label, g in (("top500", top), ("sample", d)):
        out = [f"{path.split('/')[-2]:14s} {label:6s}"]
        for w in ("train", "unseen", "hold"):
            n, p = g[f"n_{w}"], g[f"pips_{w}"]
            per = p[n > 0] / n[n > 0]
            out.append(f"{w}: pips/trade median {per.median():+6.1f} | >=8p: {100*(per >= 8).mean():4.1f}% | trades {n.median():.0f}")
        print("  ".join(out))
    big = top[(top.n_train > 0) & (top.pips_train / top.n_train >= 8)]
    if len(big):
        u = big[big.n_unseen > 0]
        print(f"   of {len(big)} top500 with >=8p in training: unseen median {np.median(u.pips_unseen/u.n_unseen):+.1f}p, "
              f"still >=8p {100*(u.pips_unseen/u.n_unseen >= 8).mean():.0f}%, positive {100*(u.pips_unseen > 0).mean():.0f}%")
