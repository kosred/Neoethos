import sys, glob, struct, math, json
import numpy as np
from statistics import NormalDist
N01 = NormalDist()

def load(run):
    path = glob.glob(f"{run}/ledger/canonical-search-state/*/*/trial_returns.v1.bin")[0]
    b = open(path, "rb").read()
    trials, periods = struct.unpack_from("<II", b, 12)
    off = 40 + 8 * periods
    ids, rows = [], []
    for _ in range(trials):
        n = struct.unpack_from("<H", b, off)[0]; off += 2
        ids.append(b[off:off+n].decode()); off += n + 8
        rows.append(np.frombuffer(b, "<f8", periods, off)); off += 8 * periods
    return ids, np.array(rows)

def per_equity(r):
    # month return = month P&L / equity at month start (compounding account)
    eq = 1.0 + np.concatenate([np.zeros((len(r), 1)), np.cumsum(r, axis=1)[:, :-1]], axis=1)
    out = np.where(eq > 0, r / np.where(eq > 0, eq, 1), -1.0)
    return out

def luck(x):
    mean = x.mean(1); sd = x.std(1, ddof=1)
    ok = sd > 0
    s = np.where(ok, mean / np.where(ok, sd, 1), np.nan)
    v = np.nanvar(s, ddof=1); n = len(x)
    g = 0.5772156649015329
    sr0 = math.sqrt(v) * ((1-g)*N01.inv_cdf(1-1/n) + g*N01.inv_cdf(1-1/(n*math.e)))
    d = x - mean[:, None]; m2 = (d**2).mean(1)
    skew = (d**3).mean(1) / np.where(m2 > 0, m2, 1)**1.5
    kurt = (d**4).mean(1) / np.where(m2 > 0, m2, 1)**2
    T = x.shape[1]
    den = np.sqrt(np.clip(1 - skew*s + (kurt-1)/4*s**2, 1e-12, None))
    z = (s - sr0) * math.sqrt(T-1) / den
    p = np.array([N01.cdf(v) if math.isfinite(v) else 0.0 for v in z])
    return s, sr0, p

run, unseen = sys.argv[1], int(sys.argv[2])
ids, r = load(run)
use = None
genes = glob.glob(f"{run}/*-genes.json")
if genes:
    cand = json.load(open(genes[0]))["candidates"]
    planted = {g["strategy_id"] for g in cand if "rsi" in g.get("names", [])}
    use = np.array([i in planted for i in ids])
for name, x in [("of initial balance", r), ("of month-start equity", per_equity(r))]:
    x = x[:, -unseen:]
    s, sr0, p = luck(x)
    line = f"{name:22}: luck bar {sr0:.2f}/mo, best {np.nanmax(s):.2f}, pass {int((p>=0.95).sum())} of {len(x)}"
    if use is not None and use.any():
        line += f" | planted-signal rows {use.sum()}: best {np.nanmax(s[use]):.2f}, pass {int((p[use]>=0.95).sum())}"
    print(line)
