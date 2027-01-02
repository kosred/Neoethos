"""Independent check: can a strong learner extract anything from the exact
features discovery searches, walking forward and paying the same costs?

usage: python3 ceiling.py DUMP_DIR PIP_SIZE COST_PIPS H1,H4,... [models]
"""
import sys, time
import numpy as np
import pandas as pd
import lightgbm as lgb

dump, pip, cost = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
horizons = [int(h) for h in sys.argv[4].split(",")]
models = sys.argv[5].split(",") if len(sys.argv) > 5 else ["lgbm", "ridge"]

meta = pd.read_csv(f"{dump}/meta.csv")
names = open(f"{dump}/names.txt").read().split("\n")
rows, cols = len(meta), len(names)
X = np.memmap(f"{dump}/features.f32", dtype=np.float32, mode="r", shape=(cols, rows))
X = np.ascontiguousarray(X.T)
when = pd.to_datetime(meta.timestamp, unit="ms", utc=True)
op, hi, lo, cl = (meta[k].to_numpy() for k in ("open", "high", "low", "close"))
prev = np.concatenate([[cl[0]], cl[:-1]])
tr = np.maximum(hi - lo, np.maximum(abs(hi - prev), abs(lo - prev)))
atr = pd.Series(tr).rolling(14).mean().to_numpy()

# Test blocks of six months from 2021; train on everything before (purged).
edges = [pd.Timestamp(f"{y}-{m:02d}-01", tz="UTC") for y in range(2021, 2025) for m in (1, 7)]
edges.append(pd.Timestamp("2025-01-01", tz="UTC"))
blocks = [np.flatnonzero((when >= a) & (when < b)) for a, b in zip(edges, edges[1:])]

full = None
if "lgbm" in models:
    full = lgb.Dataset(X, label=np.zeros(rows), params={"max_bin": 63, "verbosity": -1}, free_raw_data=False).construct()
if "ridge" in models:
    first = blocks[0][0]
    head = X[:first]
    mu = np.nan_to_num(np.nanmean(head, axis=0))
    sd = np.nanstd(head, axis=0)
    keep = np.flatnonzero(np.isfinite(sd) & (sd > 1e-6))
    Z = np.clip((X[:, keep] - mu[keep]) / sd[keep], -5, 5)
    np.nan_to_num(Z, copy=False)

def evaluate(pred_by_block, h, label, delay=0):
    """Non-overlapping trades every h bars; position = sign(prediction).
    delay=0 enters at the next bar's open (what live would do); delay=1 enters
    one whole bar later, at that bar's close (what the engine does)."""
    ics = []
    res = {}
    for q in (0.0, 0.5, 0.9):
        res[q] = []
    for test, pred, train_abs in pred_by_block:
        ok = test[test + 1 + delay + h < rows]
        p = pred[: len(ok)]
        move = (op[ok + 1 + h] - op[ok + 1]) / pip if delay == 0 else (cl[ok + 1 + h] - cl[ok + 1]) / pip
        if len(ok) > 30 and np.std(p) > 0:
            ics.append(pd.Series(p).rank().corr(pd.Series(move).rank()))
        for q in res:
            thr = np.quantile(train_abs, q) if q > 0 else 0.0
            i = 0
            while i < len(ok):
                if abs(p[i]) > thr or (q == 0 and p[i] != 0):
                    side = np.sign(p[i])
                    res[q].append((when.iloc[ok[i]], side * move[i], side * move[i] - cost))
                    i += h
                else:
                    i += 1
    out = [f"{label:6s} h={h:<4d} IC={np.mean(ics):+.3f}±{np.std(ics)/np.sqrt(len(ics)):.3f}"]
    for q, trades in res.items():
        if not trades:
            out.append(f"| q{int(q*100):02d}: no trades")
            continue
        t = pd.DataFrame(trades, columns=["when", "gross", "net"])
        month = t.groupby(t.when.dt.strftime("%Y-%m")).net.sum()
        month = month.reindex(pd.period_range("2021-01", "2024-12", freq="M").astype(str), fill_value=0.0)
        sharpe = month.mean() / month.std() if month.std() > 0 else 0.0
        tstat = t.net.mean() / t.net.std() * np.sqrt(len(t))
        out.append(
            f"| q{int(q*100):02d}: n={len(t):5d} gross={t.gross.mean():+6.2f} net={t.net.mean():+6.2f}p "
            f"t={tstat:+.1f} mSharpe={sharpe:+.2f}"
        )
    print(" ".join(out), flush=True)

for h in horizons:
    y = np.full(rows, np.nan)
    idx = np.arange(rows - 1 - h)
    y[idx] = (op[idx + 1 + h] - op[idx + 1]) / (atr[idx] * np.sqrt(h))
    y = np.clip(y, -5, 5)
    y[:14] = np.nan
    for model in models:
        t0 = time.time()
        preds = []
        if model == "ridge":
            lam = 3000.0
            G = np.zeros((Z.shape[1] + 1, Z.shape[1] + 1))
            g = np.zeros(Z.shape[1] + 1)
            done = 0
        for test in blocks:
            end = test[0] - h - 1
            train = np.flatnonzero(np.isfinite(y[:end]))
            if model == "lgbm":
                full.set_label(np.nan_to_num(y))  # a subset copies the parent's labels
                sub = full.subset(train)
                booster = lgb.train(
                    {"objective": "huber", "alpha": 1.0, "num_leaves": 15, "learning_rate": 0.02,
                     "feature_fraction": 0.15, "bagging_fraction": 0.7, "bagging_freq": 1,
                     "min_data_in_leaf": 600, "lambda_l2": 20.0, "max_bin": 63,
                     "seed": 7, "verbosity": -1, "num_threads": 2},
                    sub, num_boost_round=200,
                )
                pred_train = booster.predict(X[train[::4]])
                pred = booster.predict(X[test])
                assert np.std(pred_train) > 0, "the model made no split"
                center = 0.0
            else:
                new = train[train >= done]
                A = np.concatenate([Z[new], np.ones((len(new), 1), dtype=np.float32)], axis=1)
                G += A.T @ A
                g += A.T @ y[new].astype(np.float32)
                done = end
                pen = lam * np.ones(G.shape[0])
                pen[-1] = 0.0
                w = np.linalg.solve(G + np.diag(pen), g)
                pred_train = Z[train[::4]] @ w[:-1] + w[-1]
                pred = Z[test] @ w[:-1] + w[-1]
                center = 0.0
            preds.append((test, pred - center, np.abs(pred_train - center)))
        evaluate(preds, h, model)
        evaluate(preds, h, f"{model[:3]}+1b", delay=1)
        print(f"   ({model} h={h}: {time.time()-t0:.0f}s)", flush=True)
