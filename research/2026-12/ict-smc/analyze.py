"""Do ICT/SMC conditions and indicators predict 1:2 trades? Discovery 2012-2018,
check 2019-2024, plus a walk-forward model. Trades are the generator's candidates."""
import itertools, sys
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

d = pd.concat([pd.read_csv("eur.csv"), pd.read_csv("gbp.csv")]).sort_values(["t", "sym", "tf"]).reset_index(drop=True)
f = d[d.filled == 1]
A, B = (f.year <= 2018).to_numpy(), (f.year >= 2019).to_numpy()
print(f"candidates {len(d)}, filled trades {len(f)}; win rate A {f.win[A].mean():.3f} B {f.win[B].mean():.3f}; "
      f"net R A {f.net_r[A].mean():+.3f} B {f.net_r[B].mean():+.3f}; reach 1R {f.hit1r[A].mean():.3f}/{f.hit1r[B].mean():.3f}")

def conditions(x):
    c = {}
    for n in ("kz_london", "kz_ny", "sb_london", "sb_nyam", "asia_sweep_against", "asia_sweep_with",
              "pd_sweep_against", "pd_sweep_with", "pw_sweep_against", "eq_pool_sweep", "mss", "sweep_then_mss",
              "order_block", "in_h1_fvg", "in_m15_fvg", "in_opp_h1_fvg", "in_h1_ob", "rsi_divergence"):
        c[n] = x[n] > 0
    for n in ("bos_m15", "bos_h1", "bos_h4", "prev_day_dir", "day_break", "prev_week_dir", "smt", "asia_direction",
              "ema200_h1", "ema50_m15", "macd_m15"):
        c[n + "_with"] = x[n] > 0
        c[n + "_against"] = x[n] < 0
    c.update({
        "discount_day": x.discount_day < 0.5, "premium_day": x.discount_day >= 0.5,
        "discount_h1": x.discount_h1 < 0.5, "ote_62_79": x.ote_retrace.between(0.62, 0.79),
        "big_displacement": x.displacement > 1.5, "gap_over_1.5": x.gap_pips > 1.5,
        "rsi_m5_over_50": x.rsi_m5 > 50, "rsi_h1_over_50": x.rsi_h1 > 50, "rsi_h1_under_40": x.rsi_h1 < 40,
        "adx_h1_over_25": x.adx_h1 > 25, "bb_lower_half": x.bb_m15 < 0.5, "stoch_oversold": x.stoch_m5 < 0.2,
        "high_volatility": x.atr_regime > 1.2, "low_volatility": x.atr_regime < 0.8, "adr_under_half": x.adr_used < 0.5,
        "below_london_open": x.from_london_open < 0, "below_midnight_open": x.from_midnight_open < 0,
        "room_to_pdh_2R": x.room_to_pd > 2, "room_to_pwh_2R": x.room_to_pw > 2, "sweep_last_60m": x.mins_since_sweep <= 60,
        "stop_over_10p": x.risk_pips > 10, "m5_signal": x.tf == 5, "gbpusd": x.sym == 1,
        "monday": x.dow == 0, "tue_to_thu": x.dow.between(1, 3), "friday": x.dow == 4,
    })
    return pd.DataFrame({k: np.asarray(v, bool) for k, v in c.items()})

C = conditions(f)
names = list(C.columns)
M = C.to_numpy()
win, net, ya = f.win.to_numpy(float), f.net_r.to_numpy(float), A

# 1) one condition at a time
rows = []
for j, n in enumerate(names):
    m = M[:, j]
    if (m & A).sum() < 500 or (m & B).sum() < 500:
        continue
    rows.append((n, int(m.sum()), win[m & A].mean(), win[m & B].mean(), net[m & A].mean(), net[m & B].mean()))
u = pd.DataFrame(rows, columns=["condition", "trades", "winA", "winB", "netA", "netB"])
u["worst_net"] = u[["netA", "netB"]].min(axis=1)
print("\nSINGLE CONDITIONS, best by the worse of the two periods")
print(u.sort_values("worst_net", ascending=False).head(10).to_string(index=False, float_format=lambda v: f"{v:+.3f}" if abs(v) < 0.25 else f"{v:.3f}"))
print("win rate range across all single conditions: A %.3f-%.3f, B %.3f-%.3f" % (u.winA.min(), u.winA.max(), u.winB.min(), u.winB.max()))

# 2) every combination of up to three conditions, chosen on A only
MA = M[A].astype(np.float32)
wa, na = win[A].astype(np.float32), net[A].astype(np.float32)
found = []
base = [(j,) for j in range(len(names))] + list(itertools.combinations(range(len(names)), 2))
for combo in base:
    m = MA[:, combo].all(axis=1)
    if m.sum() < 400:
        continue
    sub = MA[m]
    cnt = sub.sum(axis=0); s = na[m] @ sub
    n0, s0 = m.sum(), na[m].sum()
    found.append((s0 / n0, n0, combo))
    ok = np.nonzero((cnt >= 400) & (cnt < n0))[0]
    for k in ok:
        if k > combo[-1]:
            found.append((s[k] / cnt[k], cnt[k], combo + (int(k),)))
found.sort(key=lambda r: -r[0])
print(f"\nCOMBINATIONS tried {len(found)}; positive after costs on 2012-18: {sum(r[0] > 0 for r in found)}")

def one_per_day(frame, mask):
    """First qualifying signal per pair and day; an unfilled order frees the slot after 60 minutes."""
    out = []
    free = {}
    sub = frame[mask]
    for idx, day, sym, t, filled in zip(sub.index, sub.day, sub.sym, sub.t, sub.filled):
        key = (sym, day)
        if t < free.get(key, 0):
            continue
        if filled:
            out.append(idx); free[key] = 10**12
        else:
            free[key] = t + 60
    return frame.loc[out]

Cd = conditions(d).to_numpy()
top, seen = [], []
for r in found:
    s = set(r[2])
    if any(len(s & q) >= max(1, len(s) - 1) and len(s) == len(q) for q in seen):
        continue
    seen.append(s); top.append(r)
    if len(top) == 30:
        break
res = []
for score, cnt, combo in top:
    t = one_per_day(d, Cd[:, list(combo)].all(axis=1))
    a, b = t[t.year <= 2018], t[t.year >= 2019]
    res.append((" + ".join(names[j] for j in combo), len(a), a.win.mean(), a.net_r.mean(), len(b), b.win.mean(), b.net_r.mean()))
r = pd.DataFrame(res, columns=["combo", "nA", "winA", "netA", "nB", "winB", "netB"])
print(r.head(12).to_string(index=False, float_format=lambda v: f"{v:.3f}"))
print(f"top 30 picks, one trade per pair per day: win A {r.winA.mean():.3f} -> B {r.winB.mean():.3f}; "
      f"net R A {r.netA.mean():+.3f} -> B {r.netB.mean():+.3f}; positive in B: {(r.netB > 0).sum()}/30")

# 3) walk-forward model on all features
feats = list(d.columns[4:-7])

def walk(frame, extra=None, label=""):
    X = frame[feats].to_numpy(np.float32)
    if extra is not None:
        X = np.column_stack([X, extra.astype(np.float32)])
    y, filled, year = frame.win.to_numpy(), frame.filled.to_numpy() == 1, frame.year.to_numpy()
    score = np.full(len(frame), np.nan)
    thr = {q: np.full(len(frame), np.nan) for q in (5, 10, 25)}
    aucs = []
    for Y in range(2015, 2025):
        tr, te = (year < Y) & filled, year == Y
        m = HistGradientBoostingClassifier(max_depth=4, learning_rate=0.03, max_iter=300, min_samples_leaf=1000,
                                           l2_regularization=1.0, early_stopping=False, random_state=0)
        m.fit(X[tr], y[tr])
        p_tr = m.predict_proba(X[tr])[:, 1]
        score[te] = m.predict_proba(X[te])[:, 1]
        for q in thr:
            thr[q][te] = np.quantile(p_tr, 1 - q / 100)
        aucs.append(roc_auc_score(y[te & filled], score[te & filled]))
    print(f"\nWALK-FORWARD{label}: AUC per year 2015-2024 " + " ".join(f"{a:.3f}" for a in aucs) + f" (0.500 = no information), mean {np.mean(aucs):.3f}")
    for q in thr:
        t = one_per_day(frame, score >= thr[q])
        per_year = t.groupby("year").net_r.sum()
        print(f"  best {q:2d}% of signals: {len(t)} trades ({len(t) / 10 / 52:.1f}/week, both pairs), win {t.win.mean():.3f}, "
              f"net R {t.net_r.mean():+.3f}, reach 1R {t.hit1r.mean():.3f}, years positive {(per_year > 0).sum()}/10")

test = d.year >= 2015
rng = np.random.default_rng(0)
t = one_per_day(d, pd.Series(rng.random(len(d)) < 0.1, index=d.index).to_numpy() & test.to_numpy())
print(f"\nRANDOM pick, 2015-2024: {len(t)} trades, win {t.win.mean():.3f}, net R {t.net_r.mean():+.3f}, reach 1R {t.hit1r.mean():.3f}")
walk(d)
# positive control: a deliberately noisy peek at the outcome must be found
leak = np.where(rng.random(len(d)) < 0.30, 1 - d.win.to_numpy(), d.win.to_numpy())
walk(d, leak, label=" CONTROL with a planted noisy signal (not a strategy)")
