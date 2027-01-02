"""Null market: same bar sizes, volume and volatility clustering as real EURUSD,
but every H4 bar's direction is a coin flip (the bar is mirrored around the
previous close). Nothing in it can be predicted. D1 is rebuilt from that H4."""
import sys
import numpy as np

src, out, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
a = np.loadtxt(f"{src}/H4.csv", delimiter=",", skiprows=1)
t, o, h, l, c, v = a.T
flip = np.random.default_rng(seed).random(len(t)) < 0.5
no, nh, nl, nc = o.copy(), h.copy(), l.copy(), c.copy()
prev_new, prev_old = c[0], c[0]
for i in range(1, len(t)):
    # Differences in price, not ratios, so that pips keep their size.
    do, dh, dl, dc = o[i] - prev_old, h[i] - prev_old, l[i] - prev_old, c[i] - prev_old
    if flip[i]:
        do, dh, dl, dc = -do, -dl, -dh, -dc
    no[i], nh[i], nl[i], nc[i] = (prev_new + do, prev_new + dh, prev_new + dl, prev_new + dc)
    prev_new, prev_old = nc[i], c[i]

def write(path, rows):
    with open(path, "w") as f:
        f.write("timestamp_ms,open,high,low,close,volume\n")
        for r in rows:
            f.write("%d,%.6f,%.6f,%.6f,%.6f,%.2f\n" % r)

write(f"{out}/H4.csv", zip(t.astype(np.int64), no, nh, nl, nc, v))
day = (t // 86_400_000).astype(np.int64)
starts = np.flatnonzero(np.r_[True, day[1:] != day[:-1]])
ends = np.r_[starts[1:], len(t)]
real = np.loadtxt(f"{src}/D1.csv", delimiter=",", skiprows=1)
real_days = set((real[:, 0] // 86_400_000).astype(np.int64).tolist())
# Only the days the real D1 has, so the structure matches exactly.
write(f"{out}/D1.csv", [(day[s] * 86_400_000, no[s], nh[s:e].max(), nl[s:e].min(), nc[e - 1], v[s:e].sum())
                        for s, e in zip(starts, ends) if day[s] in real_days])

# Check the D1 rebuild against the real D1 (unflipped).
agg = {day[s] * 86_400_000: (o[s], h[s:e].max(), l[s:e].min(), c[e - 1]) for s, e in zip(starts, ends)}
both = [(r[1:5], agg[int(r[0])]) for r in real if int(r[0]) in agg]
diff = np.abs(np.array([x for x, _ in both]) - np.array([y for _, y in both])) / 0.0001
print(f"bars H4={len(t)} D1={len(starts)} real_D1={len(real)} matched={len(both)} "
      f"median|diff| pips={np.median(diff, axis=0).round(2)} >1pip={np.mean(diff > 1, axis=0).round(3)}")
print(f"real  H4 range median={np.median(h - l) / 1e-4:.1f}p  null={np.median(nh - nl) / 1e-4:.1f}p  "
      f"null close first/last={nc[0]:.4f}/{nc[-1]:.4f}")
