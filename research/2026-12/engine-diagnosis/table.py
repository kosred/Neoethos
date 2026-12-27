"""One TSV row per finished run: best strategy and top-500 (mean pips per trade)."""
import csv, glob, math, sys
import numpy as np

print("run\tbest_tr\tbest_un\tbest_un_t\tbest_late\ttop_tr\ttop_un\ttop_late\ttop_un_pos")
for run in sys.argv[1:]:
    try:
        rows = list(csv.DictReader(open(glob.glob(f"{run}/*-trades.csv")[0])))
        pips = list(csv.DictReader(open(glob.glob(f"{run}/*-pips.csv")[0])))
    except IndexError:
        continue
    best = []
    for w in "012":
        v = np.array([float(x["pips"]) for x in rows if x["rank"] == "0" and x["window"] == w])
        t = v.mean() / (v.std(ddof=1) / math.sqrt(len(v))) if len(v) > 1 else float("nan")
        best.append((v.mean() if len(v) else float("nan"), t))
    top = pips[:500]
    per = {w: np.array([float(x[f"pips_{w}"]) / float(x[f"n_{w}"]) for x in top if float(x[f"n_{w}"]) > 0])
           for w in ("train", "unseen", "hold")}
    print(f"{run.split('/')[-1]}\t{best[0][0]:+.1f}\t{best[1][0]:+.1f}\t{best[1][1]:+.2f}\t{best[2][0]:+.1f}\t"
          f"{np.median(per['train']):+.1f}\t{np.median(per['unseen']):+.1f}\t{np.median(per['hold']):+.1f}\t"
          f"{100*np.mean(per['unseen'] > 0):.0f}%")
