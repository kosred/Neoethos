import sys, csv, math, collections
# t-statistic of pips per trade, per (rank, window), from a *-trades.csv
rows = collections.defaultdict(list)
for path in sys.argv[1:]:
    with open(path) as f:
        for r in csv.DictReader(f):
            rows[(path, int(r["rank"]), int(r["window"]))].append(float(r["pips"]))
for key in sorted(rows):
    v = rows[key]
    n = len(v)
    m = sum(v) / n
    var = sum((x - m) ** 2 for x in v) / (n - 1) if n > 1 else 0
    t = m / math.sqrt(var / n) if var > 0 else float("nan")
    print(f"{key[1]:4d} w{key[2]} n={n:5d} mean={m:+7.1f} sd={math.sqrt(var):6.1f} t={t:+6.2f}")
