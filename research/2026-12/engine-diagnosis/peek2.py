import json, numpy as np
exec(open("/home/claude/work/an/lucktest.py").read().split("run, unseen =")[0])
ids, r = load("tf/m15_oracle")
cand = json.load(open("tf/m15_oracle/oracle-0.1-genes.json"))["candidates"]
pure = [g for g in cand if g.get("names") == ["rsi"]]
pure_ids = {g["strategy_id"] for g in pure}
rows = [k for k, i in enumerate(ids) if i in pure_ids]
print("single-indicator oracle genes:", len(pure), "in matrix:", len(rows))
x = r[:, -15:]
sd = x.std(1, ddof=1); s = np.where(sd > 0, x.mean(1)/np.where(sd>0, sd, 1), -9)
planted = {g["strategy_id"] for g in cand if "rsi" in g.get("names", [])}
k = max((k for k, i in enumerate(ids) if i in planted), key=lambda k: s[k])
g = next(g for g in cand if g["strategy_id"] == ids[k])
print("best planted row:", g["names"], "trades(stage1)", g["trades_count"], "PF", round(g["profit_factor"],2))
print("monthly returns (x initial):", [round(float(v), 2) for v in r[k]])
