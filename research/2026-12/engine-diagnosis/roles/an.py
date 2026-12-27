"""Summarise roles.c output: an.py all.tsv (H4, three pairs) or an.py h1.tsv (H1, EURUSD)."""
import numpy as np, collections, sys
rows = [l.rstrip("\n").split("\t") for l in open(sys.argv[1] if len(sys.argv) > 1 else "all.tsv")]
res = collections.defaultdict(dict)
for r in rows:
    key = tuple(r[2:8])
    v = list(map(float, r[8:]))
    res[(r[0], r[1])][key] = {"tr": v[0:3], "un": v[3:6], "la": v[6:9]}
print("pair     data  n>=100  train>0  unseen>0  tr&un>0  tr>=8p&un>=8p | top10-by-train-t: train  unseen  late")
for (pair, ds), d in res.items():
    ok = {k: x for k, x in d.items() if x["tr"][0] >= 100 and x["un"][0] >= 40}
    top = sorted(ok, key=lambda k: -ok[k]["tr"][2])[:10]
    f = lambda cond: 100 * np.mean([cond(x) for x in ok.values()])
    print(f"{pair} {ds:5s} {len(ok):6d}  {f(lambda x: x['tr'][1] > 0):6.0f}%  {f(lambda x: x['un'][1] > 0):7.0f}%  "
          f"{f(lambda x: x['tr'][1] > 0 and x['un'][1] > 0):6.0f}%  {sum(x['tr'][1] >= 8 and x['un'][1] >= 8 for x in ok.values()):6d}       | "
          f"{np.mean([ok[k]['tr'][1] for k in top]):+6.1f}p {np.mean([ok[k]['un'][1] for k in top]):+6.1f}p {np.mean([ok[k]['la'][1] for k in top]):+6.1f}p")
if len({p for p, _ in res}) == 3:  # the cross-pair tables need all three pairs
    print()
    print("Selected on one pair's train, applied to the other two (mean pips/trade, unseen):")
    for ds in ("real", "coin"):
        for src in ("EURUSD", "GBPUSD", "AUDUSD"):
            d = res[(src, ds)]
            ok = [k for k, x in d.items() if x["tr"][0] >= 100]
            top = sorted(ok, key=lambda k: -d[k]["tr"][2])[:10]
            out = [f"{p} {np.mean([res[(p, ds)][k]['un'][1] for k in top]):+.1f}" for p in ("EURUSD", "GBPUSD", "AUDUSD")]
            print(f"  {ds} chosen on {src}: " + "  ".join(out))
    print()
    print("Strategies positive on train AND unseen AND late in all three real pairs:")
    keys = res[("EURUSD", "real")].keys()
    for ds in ("real", "coin"):
        hit = [k for k in keys if all(res[(p, ds)][k][w][1] > 0 and res[(p, ds)][k]["tr"][0] >= 100
                                      for p in ("EURUSD", "GBPUSD", "AUDUSD") for w in ("tr", "un", "la"))]
        print(f"  {ds}: {len(hit)}")
        for k in sorted(hit, key=lambda k: -min(res[(p, ds)][k]["un"][1] for p in ("EURUSD", "GBPUSD", "AUDUSD")))[:5]:
            print("   ", " ".join(k), " | ".join(f"{p[:3]} " + "/".join(f"{res[(p, ds)][k][w][1]:+.1f}" for w in ("tr", "un", "la")) for p in ("EURUSD", "GBPUSD", "AUDUSD")))

print()
print("Average over ALL combos (mean pips/trade). An unbiased simulation gives about -cost on coin flips:")
for (pair, ds), d in res.items():
    tot = {w: (sum(x[w][0] * x[w][1] for x in d.values()) / max(1, sum(x[w][0] for x in d.values()))) for w in ("tr", "un", "la")}
    print(f"  {pair} {ds:5s} train {tot['tr']:+.2f}  unseen {tot['un']:+.2f}  late {tot['la']:+.2f}")
