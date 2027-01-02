"""What the search's own sizing does to an account after training (from the ledger)."""
import json, sys
import numpy as np
exec(open("/home/claude/work/an/lucktest.py").read().split("def per_equity")[0])
run = sys.argv[1]
M = int(sys.argv[2]) if len(sys.argv) > 2 else 15  # training months
ids, r = load(run)
cand = json.load(open(next(__import__("glob").iglob(f"{run}/*-genes.json"))))["candidates"]
fit = {g["strategy_id"]: g["fitness"] for g in cand}
order = sorted(range(len(ids)), key=lambda i: -fit.get(ids[i], -1e18))[:500]
eq = 1.0 + np.cumsum(r[order], axis=1)
start, end = eq[:, M-1], eq[:, -1]
ok = start > 0
mult = np.where(ok, np.maximum(end, 0) / np.where(ok, start, 1), 0)
low = np.min(np.maximum(eq[:, M-1:], 0), axis=1) / np.where(ok, start, 1)
print(f"{run.split('/')[-1]}: top500 after training month {M}: account in training x{np.median(start):.1f} (median) | "
      f"then over {r.shape[1]-M} months: median x{np.median(mult):.2f}, lost >=50% {100*(mult<=0.5).mean():.0f}%, "
      f"ever fell >=90% {100*(low<=0.1).mean():.0f}%, doubled {100*(mult>=2).mean():.0f}%")
