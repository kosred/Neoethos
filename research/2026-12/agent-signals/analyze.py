"""Stats per variant: choose on 2012-2019, report 2020-2024. t-stats cluster by NY trading date."""
import os, pickle, sys
import numpy as np
import pandas as pd

DELAY = int(os.environ.get("DELAY", "0"))
M = np.load(f"daily_d{DELAY}.npy")                     # variants x (gross,cost,n,wins) x days
K = pickle.load(open(f"keys_d{DELAY}.pkl", "rb"))
keys, DAY0, ND = K["keys"], K["DAY0"], K["ND"]
dates = DAY0 + np.arange(ND).astype("timedelta64[D]")
year = dates.astype("datetime64[Y]").astype(int) + 1970
IS = (year >= 2012) & (year <= 2019)
OOS = (year >= 2020) & (year <= 2024)
G, C, N, W = (M[:, i, :].astype(np.float64) for i in range(4))

def stats(mask):
    g, c, n, w = G[:, mask], C[:, mask], N[:, mask], W[:, mask]
    x = g - c
    m = (n > 0).sum(1)
    trades = n.sum(1)
    with np.errstate(all="ignore"):
        def t(v):
            mu = v.sum(1) / m
            var = ((v ** 2).sum(1) - m * mu ** 2) / (m - 1)
            return mu / np.sqrt(var / m)
        return dict(trades=trades, days=m, net=x.sum(1) / trades, gross=g.sum(1) / trades, cost=c.sum(1) / trades,
                    win=100 * w.sum(1) / trades, t=t(x), tg=t(g))

si, so = stats(IS), stats(OOS)
T = pd.DataFrame(keys, columns=["fam", "sym", "name", "roll"])
for k in ("trades", "days", "net", "gross", "cost", "win", "t", "tg"):
    T["is_" + k] = si[k]; T["oos_" + k] = so[k]
years_is = np.stack([N[:, year == y].sum(1) > 0 for y in range(2012, 2020)]).sum(0)
T["is_years"] = years_is
ysum = {y: (G[:, year == y] - C[:, year == y]).sum(1) for y in range(2020, 2025)}
yn = {y: N[:, year == y].sum(1) for y in range(2020, 2025)}
with np.errstate(all="ignore"):
    for y in ysum:
        T[f"net{y}"] = ysum[y] / yn[y]
T["pos_years"] = sum((ysum[y] > 0).astype(int) for y in ysum)
T["gpos_years"] = sum((G[:, year == y].sum(1) > 0).astype(int) for y in range(2020, 2025))
T["elig"] = (T.is_trades >= 50) & (T.is_years >= 4) & (T.roll <= 0.01) & (T.sym != "XAUUSD") & (T.oos_trades >= 30)
T.to_csv(f"stats_d{DELAY}.csv", index=False, float_format="%.4f")
if __name__ == "__main__" and DELAY == 0:
    pd.set_option("display.width", 250)
    cols = ["fam", "sym", "name", "is_trades", "is_win", "is_gross", "is_net", "is_t", "oos_trades", "oos_win", "oos_gross", "oos_net", "oos_t", "pos_years"]
    fmt = lambda d: d[cols].to_string(index=False, float_format=lambda v: f"{v:.2f}")
    print("variants total", len(T), "| eligible", int(T.elig.sum()), "| by family", T.fam.value_counts().sort_index().to_dict())
    E = T[T.elig]
    print("\n== per family: eligible, share IS net>0, share OOS net>0, IS-best by net t")
    for f, d in E.groupby("fam"):
        print(f, len(d), f"IS>0 {100*(d.is_net>0).mean():.1f}%  OOS>0 {100*(d.oos_net>0).mean():.1f}%  median gross IS {d.is_gross.median():.2f} cost {d.is_cost.median():.2f}")
        print(fmt(d.nlargest(3, "is_t")))
    print("\n== top 15 eligible by IS net t")
    top = E.nlargest(15, "is_t")
    print(fmt(top))
    print(top[["sym", "name"] + [f"net{y}" for y in range(2020, 2025)]].to_string(index=False, float_format=lambda v: f"{v:.2f}"))

    print("\n== best IS GROSS |t| (predictability before cost), eligible")
    print(fmt(E.assign(a=E.is_tg).nlargest(12, "a")))

    # ---- random-sign null: one sign per trading date shared by every variant (keeps cross-correlation)
    ids = np.flatnonzero(T.elig.values)
    rng = np.random.default_rng(12345)
    B = 500
    def null(mask):
        g, c = G[ids][:, mask].T, C[ids][:, mask].T
        m = (N[ids][:, mask] > 0).sum(1)
        S = rng.choice([-1.0, 1.0], size=(B, mask.sum()))
        sg = S @ g
        g2, c2, gc = (g ** 2).sum(0), (c ** 2).sum(0), S @ (g * c)
        def t(sx, sx2):
            mu = sx / m
            return mu / np.sqrt((sx2 - m * mu ** 2) / (m - 1) / m)
        return S, t(sg - c.sum(0), g2 + c2 - 2 * gc), t(sg, g2 * np.ones((B, 1)))
    S_is, tn_is, tg_is = null(IS)
    mx = tn_is.max(1); gx = tg_is.max(1)
    obs, gobs = E.is_t.max(), E.is_tg.max()
    print(f"\n== null (500 draws), {len(ids)} eligible variants")
    print(f"max IS net t:   observed {obs:.2f} | null median {np.median(mx):.2f} 95% {np.quantile(mx,.95):.2f} 99% {np.quantile(mx,.99):.2f} p={np.mean(mx>=obs):.3f}")
    print(f"max IS gross t: observed {gobs:.2f} | null median {np.median(gx):.2f} 95% {np.quantile(gx,.95):.2f} 99% {np.quantile(gx,.99):.2f} p={np.mean(gx>=gobs):.3f}")
    for thr in (3, 4, 5):
        print(f"   variants with IS gross t>{thr}: observed {int((E.is_tg>thr).sum())} | null mean {np.mean((tg_is>thr).sum(1)):.1f} 95% {np.quantile((tg_is>thr).sum(1),.95):.0f}")
    for thr in (1, 2, 3):
        print(f"   variants with IS net t>{thr}:   observed {int((E.is_t>thr).sum())} | null mean {np.mean((tn_is>thr).sum(1)):.2f} 95% {np.quantile((tn_is>thr).sum(1),.95):.0f}")

    # ---- survivors (post-hoc, uses OOS) against the same null
    days_oos = [year == y for y in range(2020, 2025)]
    S_o = [rng.choice([-1.0, 1.0], size=(B, d.sum())) for d in days_oos]
    pos_n = sum(((S @ G[ids][:, d].T - C[ids][:, d].sum(1)) > 0).astype(int) for S, d in zip(S_o, days_oos))
    pos_g = sum(((S @ G[ids][:, d].T) > 0).astype(int) for S, d in zip(S_o, days_oos))
    for lab, obs_s, nul in (("IS net t>2 & OOS net positive >=4/5 years", int(((E.is_t > 2) & (E.pos_years >= 4)).sum()), ((tn_is > 2) & (pos_n >= 4)).sum(1)),
                            ("IS gross t>3 & OOS gross positive >=4/5 years", int(((E.is_tg > 3) & (E.gpos_years >= 4)).sum()), ((tg_is > 3) & (pos_g >= 4)).sum(1))):
        print(f"{lab}: observed {obs_s} | null mean {nul.mean():.2f} 95% {np.quantile(nul,.95):.0f}")
    print("\n== persistence")
    for thr in (0, 1, 2):
        d = E[E.is_t > thr]
        if len(d):
            print(f"IS net t>{thr}: n={len(d)}  IS net {d.is_net.mean():.2f}  OOS net {d.oos_net.mean():.2f}  OOS>0 {100*(d.oos_net>0).mean():.0f}%  OOS t>2: {int((d.oos_t>2).sum())}")
    for thr in (2, 3, 4):
        d = E[E.is_tg > thr]
        print(f"IS gross t>{thr}: n={len(d)}  IS gross {d.is_gross.mean():.2f}  OOS gross {d.oos_gross.mean():.2f}  cost {d.oos_cost.mean():.2f}  OOS gross>0 {100*(d.oos_gross>0).mean():.0f}%")
    one = E[E.name.str.match(r"^(mom|long|follow)") | E.name.str.contains("weaken-own")]
    for f, d in one.groupby("fam"):
        print(f"{f}: corr(IS gross, OOS gross) across {len(d)} variants = {d.is_gross.corr(d.oos_gross):.2f}  (rank {d.is_gross.rank().corr(d.oos_gross.rank()):.2f})")

    print("\n== survivors list (post-hoc; IS net t>1.5, OOS net>0 in >=4 years)")
    d = E[(E.is_t > 1.5) & (E.pos_years >= 4)].sort_values("is_t", ascending=False)
    print(fmt(d.head(20)) if len(d) else "none")
    print("\n== pooled over 13 pairs: best by IS gross t")
    print(fmt(E[E.sym == "POOL"].nlargest(8, "is_tg")))
    print("\n== rollover-touching variants (excluded above): top 6 by IS net t")
    r = T[(T.roll > 0.01) & (T.is_trades >= 50) & (T.is_years >= 4) & (T.sym != "XAUUSD")]
    print(len(r), "variants"); print(fmt(r.nlargest(6, "is_t")))
    print("\n== XAUUSD (IS = 2019 only, OOS = 2020 only): top 4 by 2019 net t")
    print(fmt(T[(T.sym == "XAUUSD") & (T.roll <= 0.01) & (T.is_trades >= 30)].nlargest(4, "is_t")))
