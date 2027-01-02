"""Named ICT models, and whether the model's small AUC is about direction or trade mechanics."""
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

src = open("analyze.py").read()
exec(src.split("C = conditions(f)")[0])
exec("def one_per_day" + src.split("def one_per_day")[1].split("Cd = conditions(d)")[0])

C = conditions(d)
kz = C.kz_london | C.kz_ny
models = {
    "Judas London: Asia sweep + MSS": C.kz_london & C.asia_sweep_against & C.mss,
    "ICT 2022: sweep + MSS + displacement": kz & C.sweep_then_mss & C.big_displacement,
    "Silver Bullet: window + sweep": (C.sb_london | C.sb_nyam) & (C.asia_sweep_against | C.pd_sweep_against),
    "OTE 62-79% with M15 structure": kz & C.ote_62_79 & C.bos_m15_with,
    "SMT divergence + sweep": kz & C.smt_with & (C.asia_sweep_against | C.pd_sweep_against),
    "Order block + BOS H1 + discount": kz & C.order_block & C.bos_h1_with & C.discount_h1,
    "All aligned: H4+H1+daily, discount, sweep, MSS": kz & C.bos_h4_with & C.bos_h1_with & C.day_break_with & C.discount_day & C.sweep_then_mss,
    "Judas + below midnight open + H1 bias": C.kz_london & C.asia_sweep_against & C.mss & C.below_midnight_open & C.bos_h1_with,
}
print(f"{'model':48s} trades  win12-18  win19-24  netR12-18 netR19-24  1R first")
for name, m in models.items():
    t = one_per_day(d, m.to_numpy())
    a, b = t[t.year <= 2018], t[t.year >= 2019]
    print(f"{name:48s} {len(t):6d}  {a.win.mean():.3f}     {b.win.mean():.3f}     {a.net_r.mean():+.3f}    {b.net_r.mean():+.3f}    {t.hit1r.mean():.3f}")

feats = list(d.columns[4:-7])
MECH = ["lm", "dow", "tf", "sym", "kz_london", "kz_ny", "sb_london", "sb_nyam", "risk_pips", "gap_pips",
        "displacement", "asia_size", "adx_h1", "atr_regime", "adr_used", "mins_since_sweep"]
DIRECTION = [c for c in feats if c not in MECH]
for label, cols in (("size/time/volatility only", MECH), ("direction features only", DIRECTION)):
    X = d[cols].to_numpy(np.float32)
    aucs = []
    for Y in range(2015, 2025):
        tr, te = ((d.year < Y) & (d.filled == 1)).to_numpy(), ((d.year == Y) & (d.filled == 1)).to_numpy()
        m = HistGradientBoostingClassifier(max_depth=4, learning_rate=0.03, max_iter=300, min_samples_leaf=1000,
                                           l2_regularization=1.0, early_stopping=False, random_state=0)
        m.fit(X[tr], d.win.to_numpy()[tr])
        aucs.append(roc_auc_score(d.win.to_numpy()[te], m.predict_proba(X[te])[:, 1]))
    print(f"AUC 2015-2024, {label} ({len(cols)} features): mean {np.mean(aucs):.3f}, range {min(aucs):.3f}-{max(aucs):.3f}")

t = f.groupby((f.exit_t - f.fill_t > 0) & (f.gross_r.between(-0.999, 1.999))).size()
print("time exits share:", round(float(t.get(True, 0) / len(f)), 3))
