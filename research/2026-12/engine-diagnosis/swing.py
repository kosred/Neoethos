"""Walk-forward test of multi-day predictability on the features discovery sees.

For one symbol: H4 base bars with D1 features, yearly retrain, entry at the next
bar's open, non-overlapping holds of h bars. Writes every out-of-sample trade.

usage: python3 -I swing.py DUMP_DIR SYMBOL PIP COST_PIPS OUT_CSV
"""
import sys
import numpy as np
import pandas as pd
import lightgbm as lgb

dump, symbol, pip, cost, out_csv = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4]), sys.argv[5]
SWAP_PIPS_PER_DAY = 0.3

meta = pd.read_csv(f"{dump}/meta.csv")
names = open(f"{dump}/names.txt").read().split("\n")
rows, cols = len(meta), len(names)
X = np.ascontiguousarray(np.memmap(f"{dump}/features.f32", dtype=np.float32, mode="r", shape=(cols, rows)).T)
when = pd.to_datetime(meta.timestamp, unit="ms")
op, hi, lo, cl = (meta[k].to_numpy() for k in ("open", "high", "low", "close"))
prev = np.concatenate([[cl[0]], cl[:-1]])
atr = pd.Series(np.maximum(hi - lo, np.maximum(abs(hi - prev), abs(lo - prev)))).rolling(14).mean().to_numpy()
year = when.dt.year.to_numpy()
first_year = max(year[0] + 3, 2015)

data = lgb.Dataset(X, label=np.zeros(rows), params={"max_bin": 63, "verbosity": -1}, free_raw_data=False).construct()
trades = []
for h in (6, 30):  # one day and one week of H4 bars
    days = h / 6
    y = np.full(rows, np.nan)
    idx = np.arange(rows - 1 - h)
    y[idx] = (op[idx + 1 + h] - op[idx + 1]) / (atr[idx] * np.sqrt(h))
    y = np.clip(y, -5, 5)
    y[:30] = np.nan
    preds = {}
    for test_year in range(first_year, 2025):
        test = np.flatnonzero(year == test_year)
        if not len(test):
            continue
        end = test[0] - h - 1
        train = np.flatnonzero(np.isfinite(y[:end]))
        data.set_label(np.nan_to_num(y))  # a subset copies the parent's labels
        sub = data.subset(train)
        booster = lgb.train(
            {"objective": "huber", "alpha": 1.0, "num_leaves": 7, "learning_rate": 0.02,
             "feature_fraction": 0.15, "bagging_fraction": 0.7, "bagging_freq": 1,
             "min_data_in_leaf": max(200, len(train) // 40), "lambda_l2": 20.0, "max_bin": 63,
             "seed": 7, "verbosity": -1, "num_threads": 2},
            sub, num_boost_round=150)
        for t, p in zip(test, booster.predict(X[test])):
            preds[t] = p
    momentum = {
        "mom20d": np.sign(cl - pd.Series(cl).shift(20 * 6).to_numpy()),
        "rev1d": -np.sign(cl - pd.Series(cl).shift(6).to_numpy()),
    }
    signals = {"lgbm": preds}
    for name, sig in momentum.items():
        signals[name] = {t: sig[t] for t in preds if np.isfinite(sig[t])}
    for model, by_row in signals.items():
        busy_until = -1
        for t in sorted(by_row):
            p = by_row[t]
            if t <= busy_until or t + 1 + h >= rows or p == 0 or not np.isfinite(atr[t]):
                continue
            side = np.sign(p)
            gross = side * (op[t + 1 + h] - op[t + 1]) / pip
            expected = abs(p) * atr[t] * np.sqrt(h) / pip if model == "lgbm" else np.nan
            trades.append((symbol, model, int(days), meta.timestamp.iloc[t], int(side), expected,
                           gross, gross - cost - SWAP_PIPS_PER_DAY * days))
            busy_until = t + h - 1

out = pd.DataFrame(trades, columns=["symbol", "model", "days", "time", "side", "expected", "gross", "net"])
out.to_csv(out_csv, index=False)
for (model, days), g in out.groupby(["model", "days"]):
    t = g.net.mean() / g.net.std() * np.sqrt(len(g))
    print(f"{symbol} {model:6s} {days}d n={len(g):5d} win={100*(g.net>0).mean():4.1f}% net={g.net.mean():+6.1f}p t={t:+.1f}")
    if model == "lgbm":
        big = g[g.expected >= 8]
        if len(big) > 20:
            t = big.net.mean() / big.net.std() * np.sqrt(len(big))
            print(f"{symbol} {model:6s} {days}d predicted>=8p n={len(big):5d} win={100*(big.net>0).mean():4.1f}% net={big.net.mean():+6.1f}p t={t:+.1f}")
