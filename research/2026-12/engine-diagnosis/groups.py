"""All long runs grouped into real / coin-flip / planted: unseen result of the best strategy and gate outcome."""
import csv, glob, json, math
import numpy as np

groups = {"real": [], "coin": [], "planted": []}
for d in sorted(glob.glob("tf/[mlcx]_*")):
    name = d[3:]
    f = glob.glob(f"{d}/*-funnel.json")
    t = glob.glob(f"{d}/*-trades.csv")
    if not f or not t:
        continue
    kind = "coin" if "null" in name else "planted" if "_p0" in name else "real"
    rows = list(csv.DictReader(open(t[0])))
    w = {k: np.array([float(x["pips"]) for x in rows if x["rank"] == "0" and x["window"] == k]) for k in "01"}
    st = {s["name"]: s["count_out"] for s in json.load(open(f[0]))["stages"]}
    groups[kind].append((name, w["0"].mean(), w["1"].mean(), st.get("passed_luck_test", 0), st.get("export_ready", 0)))
for kind, g in groups.items():
    tr = np.array([x[1] for x in g]); un = np.array([x[2] for x in g])
    print(f"{kind:8s} runs {len(g):2d} | train {tr.min():+.0f}..{tr.max():+.0f} | unseen {un.min():+.1f}..{un.max():+.1f}, median {np.median(un):+.1f}, >0 {int((un > 0).sum())} | "
          f"runs with any luck-test pass {sum(x[3] > 0 for x in g)} | runs that exported {sum(x[4] > 0 for x in g)}")
    print("          ", " ".join(f"{n}:{u:+.1f}" for n, _, u, _, _ in g))
