"""Best strategy per run: long/short split, holding time, per-year pips."""
import csv, glob, sys, datetime as dt
import numpy as np

for run in sys.argv[1:]:
    try:
        rows = list(csv.DictReader(open(glob.glob(f"{run}/*-trades.csv")[0])))
    except IndexError:
        continue
    r = [x for x in rows if x["rank"] == "0" and x["window"] in "12"]
    pips = np.array([float(x["pips"]) for x in r])
    d = np.array([int(float(x["dir"])) for x in r])
    hold = np.array([(int(x["exit_ms"]) - int(x["entry_ms"])) / 3.6e6 for x in r])
    years = np.array([dt.datetime.fromtimestamp(int(x["entry_ms"]) / 1000, dt.UTC).year for x in r])
    line = f"{run.split('/')[-1]:14s} long {int((d>0).sum()):3d} {pips[d>0].mean() if (d>0).any() else 0:+6.1f}p | short {int((d<0).sum()):3d} {pips[d<0].mean() if (d<0).any() else 0:+6.1f}p | hold med {np.median(hold):.0f}h |"
    line += " ".join(f" {y}:{pips[years==y].sum():+.0f}" for y in sorted(set(years)))
    print(line)
