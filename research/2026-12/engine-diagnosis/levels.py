"""Which features are really just the price level? Uses the full feature dump."""
import json, glob, sys
import numpy as np

d = "tf/dump_full"
names = open(f"{d}/names.txt").read().split("\n")
meta = np.genfromtxt(f"{d}/meta.csv", delimiter=",", skip_header=1)
close = meta[:, 4]
F, A = len(names), len(close)
m = np.memmap(f"{d}/features.f32", dtype=np.float32, mode="r").reshape(F, A)
corr = np.full(F, np.nan)
for k in range(F):
    x = np.asarray(m[k], dtype=np.float64)
    ok = np.isfinite(x)
    if ok.sum() < 1000 or x[ok].std() == 0:
        continue
    corr[k] = np.corrcoef(x[ok], close[ok])[0, 1]
level = np.abs(corr) > 0.9
print(f"{F} features; price-level (|corr with close| > 0.9): {level.sum()} ({100*level.sum()/F:.0f}%)")
print("examples:", [names[k] for k in np.flatnonzero(level)[:12]])
lv = {names[k] for k in np.flatnonzero(level)}
np.save("an/level_names.npy", np.array(sorted(lv)))
for run in sys.argv[1:]:
    g = json.load(open(glob.glob(f"tf/{run}/*-genes.json")[0]))
    c = sorted(g["candidates"], key=lambda x: -x["fitness"])
    top = c[:500]
    share = np.mean([any(n in lv for n in x["names"]) for x in top])
    best = c[0]["names"]
    print(f"{run:16s} top500 using a price level: {100*share:3.0f}% | best uses: "
          + ", ".join(n + (" [LEVEL]" if n in lv else "") for n in best))
