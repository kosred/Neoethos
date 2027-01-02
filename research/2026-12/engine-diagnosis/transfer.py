import numpy as np
exec(open("/home/claude/work/an/lucktest.py").read().split("run, unseen =")[0])

def sharpe(x):
    sd = x.std(1, ddof=1)
    return np.where(sd > 0, x.mean(1) / np.where(sd > 0, sd, 1), 0.0)

def rank(a):
    r = np.empty(len(a)); r[np.argsort(a, kind="stable")] = np.arange(len(a)); return r

for run in ["tf/m15_real", "tf/m30_real", "control/xp_real_luck", "tf/h4_real"]:
    ids, r = load(run)
    e = per_equity(r)
    T = r.shape[1]; n_is = T - 43
    is_, oos = e[:, :n_is], e[:, n_is:]
    s_is, s_oos = sharpe(is_), sharpe(oos)
    rho = np.corrcoef(rank(s_is), rank(s_oos))[0, 1]
    top = np.argsort(-s_is)[:max(20, len(s_is)//100)]
    print(f"{run:22} months {T} (train {n_is}) n={len(s_is):6d} rank corr IS->OOS {rho:+.2f} | "
          f"IS median {np.median(s_is):+.2f}, OOS median {np.median(s_oos):+.2f} | "
          f"top1% by IS: IS {s_is[top].mean():+.2f} OOS {s_oos[top].mean():+.2f} | "
          f"OOS>0: all {np.mean(oos.sum(1)>0):.0%} top {np.mean(oos[top].sum(1)>0):.0%}")
