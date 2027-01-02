"""One block per run: best strategy, top-500 median, planted-column use."""
import csv, glob, json, math, sys
import numpy as np

for run in sys.argv[1:]:
    try:
        rows = list(csv.DictReader(open(glob.glob(f"{run}/*-trades.csv")[0])))
        pips = list(csv.DictReader(open(glob.glob(f"{run}/*-pips.csv")[0])))
        g = json.load(open(glob.glob(f"{run}/*-genes.json")[0]))
    except IndexError:
        print(f"{run.split('/')[-1]}: not finished")
        continue
    out = [f"{run.split('/')[-1]:16s}"]
    for w, name in (("0", "train"), ("1", "unseen"), ("2", "late")):
        v = [float(x["pips"]) for x in rows if x["rank"] == "0" and x["window"] == w]
        if len(v) < 2:
            out.append(f"{name} -")
            continue
        n, m = len(v), sum(v) / len(v)
        sd = math.sqrt(sum((p - m) ** 2 for p in v) / (n - 1))
        out.append(f"{name} {n:4d}tr {100*sum(p > 0 for p in v)/n:3.0f}% {m:+6.1f}p t{m/(sd/math.sqrt(n) or 1):+5.2f}")
    top = pips[:500]
    med = []
    for w in ("train", "unseen", "hold"):
        per = [float(x[f"pips_{w}"]) / float(x[f"n_{w}"]) for x in top if float(x[f"n_{w}"]) > 0]
        med.append(np.median(per) if per else float("nan"))
    cand = g["candidates"]
    order = sorted(range(len(cand)), key=lambda i: -cand[i]["fitness"])[:500]
    k = np.mean([len(cand[i]["names"]) for i in order])
    line = f"  best: {' | '.join(out[1:])}\n  top500 median pips train {med[0]:+.1f} unseen {med[1]:+.1f} late {med[2]:+.1f}; indicators {k:.1f}"
    if "_p0" in run:
        line += f"; planted used {100*np.mean([g['replaced'] in cand[i]['names'] for i in order]):.0f}%"
    print(out[0] + "\n" + line)
