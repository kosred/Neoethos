"""Long/short split of the top-500 strategies' trades, per window."""
import sys
import pandas as pd

for run in sys.argv[1:]:
    d = pd.read_csv(f"{run}/real-0.1-trades.csv") if not run.endswith(".csv") else pd.read_csv(run)
    d["hours"] = (d.exit_ms - d.entry_ms) / 3.6e6
    out = [f"{run.split('/')[-1]:14s} zero-dir={int((d.dir == 0).sum())}"]
    for w, name in enumerate(("train", "unseen", "hold")):
        g = d[d.window == w]
        lg, sh = g[g.dir > 0], g[g.dir < 0]
        out.append(f"{name}: long {100*len(lg)/max(len(g),1):4.1f}% | pips/trade long {lg.pips.mean():+6.1f} short {sh.pips.mean():+6.1f} | hold {g.hours.median():.0f}h")
    print("  ".join(out))
