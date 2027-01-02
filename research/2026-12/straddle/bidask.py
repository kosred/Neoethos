# Fade from server hour 23 on EURUSD M5, with a real bid/ask: bars are bid prices,
# ask = bid + spread; spread 0.35 pips normally, wider between 23:55 and 00:59.
# Commission 0.6 pips per round trip on top. 2025+ never read.
import math, sys
SEALED, SPLIT = 1735689600000, 1569888000000
P = 1e-4
rows = []
with open("../csv/M5.csv") as f:
    next(f)
    for line in f:
        t, o, h, l, c, v = line.split(",")
        t = int(t)
        if t >= SEALED: break
        rows.append((t, float(o), float(h), float(l), float(c)))

def run(x, tp, sl, w, roll_spread, hour=23):
    res = {0: [], 1: []}
    sides = {0: [], 1: []}
    for i, (t, o, *_) in enumerate(rows):
        if t % 3600000 or (t // 3600000) % 24 != hour or i + w > len(rows): continue
        if rows[i + w - 1][0] - t != (w - 1) * 300000: continue
        p0, e, side, fill = o, None, 0, None
        for j in range(i, i + w):
            tj, _, h, l, _ = rows[j]
            m = (tj // 60000) % 1440
            s = (roll_spread if (m >= 23 * 60 + 55 or m < 60) else 0.35) * P
            if side == 0:
                sell = h >= p0 + x * P            # sell limit fills on the bid
                buy = l + s <= p0 - x * P         # buy limit fills on the ask
                if not (sell or buy): continue
                side = 1 if buy else -1
                e = p0 - side * x * P
                fill = j
                if sell and buy: res_v = -(sl) ; break
            bid_h, bid_l = h, l
            if side > 0:
                if bid_l <= e - sl * P: res_v = -sl; break
                if bid_h >= e + tp * P and j > fill: res_v = tp; break
            else:
                if bid_h + s >= e + sl * P: res_v = -sl; break
                if bid_l + s <= e - tp * P and j > fill: res_v = tp; break
        else:
            if side == 0: continue
            last = rows[i + w - 1]
            m = (last[0] // 60000) % 1440
            s = (roll_spread if (m >= 23 * 60 + 55 or m < 60) else 0.35) * P
            exit_price = last[4] if side > 0 else last[4] + s
            res_v = side * (exit_price - e) / P
        k = int(t >= SPLIT)
        res[k].append(res_v - 0.6)
        sides[k].append(side)
    return res, sides

def show(label, res, sides):
    out = [f"{label:34s}"]
    for k, name in ((0, "2012-19"), (1, "2019-24")):
        v = res[k]; n = len(v)
        m = sum(v) / n; sd = math.sqrt(sum((a - m) ** 2 for a in v) / (n - 1))
        longs = [a for a, s in zip(v, sides[k]) if s > 0]; shorts = [a for a, s in zip(v, sides[k]) if s < 0]
        out.append(f"{name}: n={n} win {100*sum(a > 0 for a in v)/n:.0f}% {m:+.2f}p t={m/(sd/math.sqrt(n)):+.1f} "
                   f"(long {sum(longs)/max(len(longs),1):+.2f} / short {sum(shorts)/max(len(shorts),1):+.2f})")
    print(" | ".join(out))

print("X=5 pips, 8 h from 23:00 server")
for tp, sl in ((10, 18), (10, 30)):
    for spread in (0.35, 2.0, 4.0):
        show(f"TP={tp} SL={sl} rollover spread {spread}", *run(5, tp, sl, 96, spread))
