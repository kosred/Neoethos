# Where do 100 trades of "fade +/-10, target 10, stop 30, 8 h" end up? 2012-2019.
SEALED, SPLIT = 1735689600000, 1569888000000
P = 1e-4
rows = []
with open("../csv/M5.csv") as f:
    next(f)
    for line in f:
        t, o, h, l, c, v = line.split(",")
        t = int(t)
        if t >= SPLIT: break
        rows.append((t, float(o), float(h), float(l), float(c)))
x, tp, sl, w, cost = 10, 10, 30, 96, 1.0
out = {"target": [], "stop": [], "time_win": [], "time_loss": []}
for i, (t, o, *_) in enumerate(rows):
    if t % 3600000 or i + w > len(rows) or rows[i + w - 1][0] - t != (w - 1) * 300000: continue
    j = next((j for j in range(i, i + w) if rows[j][2] >= o + x * P or rows[j][3] <= o - x * P), None)
    if j is None: continue
    up, dn = rows[j][2] >= o + x * P, rows[j][3] <= o - x * P
    if up and dn: out["stop"].append(-sl - cost); continue
    side = -1 if up else 1
    e = o - side * x * P
    for k in range(j, i + w):
        _, _, h, l, _ = rows[k]
        adverse = (e - l if side > 0 else h - e) / P
        favour = (h - e if side > 0 else e - l) / P
        if adverse >= sl: out["stop"].append(-sl - cost); break
        if favour >= tp and k != j: out["target"].append(tp - cost); break
    else:
        r = side * (rows[i + w - 1][4] - e) / P - cost
        out["time_win" if r > 0 else "time_loss"].append(r)
n = sum(map(len, out.values()))
total = sum(map(sum, out.values()))
print(f"trades {n}, mean {total/n:+.2f} pips, win {100*(len(out['target'])+len(out['time_win']))/n:.1f}%")
for k, v in out.items():
    print(f"  per 100 trades: {k:9s} {100*len(v)/n:5.1f}  average {sum(v)/max(len(v),1):+6.1f} pips  contribution {100*sum(v)/n:+7.1f}")
