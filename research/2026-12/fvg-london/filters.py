import numpy as np, pandas as pd
d = pd.read_csv("trades.txt", sep=" ", names="rule tf entry ex year wd fl r".split())
d["early"] = d.year <= 2018
filters = {"all days": np.ones(len(d), bool)}
for bit, yes, no in [(0, "quiet Asia", "wide Asia"), (1, "with daily trend", "against daily trend"),
                     (2, "took yesterday high/low", "did not take it"), (3, "Asia moved a lot", "Asia moved little")]:
    on = (d.fl.values >> bit) & 1 == 1
    filters[yes], filters[no] = on, ~on
filters["Tue-Thu"] = d.wd.isin([1, 2, 3]).values
filters["Mon or Fri"] = d.wd.isin([0, 4]).values
rows = []
for name, m in filters.items():
    g = d[m].groupby(["rule", "tf", "entry", "ex", "early"]).r.agg(["mean", "count", "std"]).unstack("early")
    for key, x in g.iterrows():
        rows.append((name, key, x[("mean", True)], x[("count", True)], x[("mean", False)], x[("count", False)],
                     x[("std", False)]))
t = pd.DataFrame(rows, columns="filt key m1 n1 m2 n2 sd2".split()).dropna()
t = t[t.n1 >= 200]
print("variants with 200+ trades in 2012-18:", len(t))
print("positive in both periods:", int(((t.m1 > 0) & (t.m2 > 0)).sum()))
top = t.sort_values("m1", ascending=False).head(20)
print("20 best on 2012-18: mean %.2f there, %.2f in 2019-24, %d of 20 still positive" %
      (top.m1.mean(), top.m2.mean(), int((top.m2 > 0).sum())))
rules = ["reverse-after-sweep", "follow-sweep", "with-asia", "against-asia"]
ex = ["10/20", "12/24", "swing", "1xATR15", "1.5xATR15", "1xATR60", "0.15ADR"]
for _, x in top.head(8).iterrows():
    r, tf, en, e = x.key
    tval = x.m2 / (x.sd2 / np.sqrt(x.n2))
    print(f"{x.filt:24s} {rules[r]:19s} M{15 if tf else 5} {'limit' if en else 'market':6s} {ex[e]:9s}"
          f" 2012-18 {x.m1:+.2f} (n={int(x.n1)}) 2019-24 {x.m2:+.2f} (n={int(x.n2)}, t={tval:+.1f})")
print("\naverage over reversal variants (rules 0 and 3), per filter: 2012-18 / 2019-24")
rev = t[t.key.map(lambda k: k[0] in (0, 3))]
full = d[d.rule.isin([0, 3])]
for name, m in filters.items():
    sub_ = d[m & d.rule.isin([0, 3]).values]
    a = sub_.groupby("early").r.mean()
    print(f"  {name:24s} {a.get(True, np.nan):+.2f} / {a.get(False, np.nan):+.2f}")
