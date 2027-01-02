"""Rules that use the Asian session close as the reference, for several end times of Asia.
One trade per pair and day, both pairs, discovery 2012-2018, check 2019-2024."""
import itertools
import numpy as np, pandas as pd

def one_per_day(frame, mask):
    out, free = [], {}
    sub = frame[mask]
    for idx, day, sym, t, filled in zip(sub.index, sub.day, sub.sym, sub.t, sub.filled):
        if t < free.get((sym, day), 0):
            continue
        if filled:
            out.append(idx); free[(sym, day)] = 10**12
        else:
            free[(sym, day)] = t + 60
    return frame.loc[out]

grid_all = []
for end, label in ((240, "04:00"), (300, "05:00"), (360, "06:00"), (420, "07:00"), (480, "08:00")):
    d = pd.concat([pd.read_csv(f"a_eur_{end}.csv"), pd.read_csv(f"a_gbp_{end}.csv")]).sort_values(["t", "sym", "tf"]).reset_index(drop=True)
    with_asia, against = d.asia_direction > 0, d.asia_direction < 0
    swept, beyond = d.asia_sweep_against == 1, d.from_asia_close > 0
    rules = {
        "with Asia": with_asia,
        "against Asia": against,
        "sweep then reverse": swept,
        "sweep then reverse, with Asia": swept & with_asia,
        "sweep then reverse, against Asia": swept & against,
        "break then continue": (d.asia_sweep_with == 1) & ~swept,
        "entry past the Asia close": beyond,
        "entry before the Asia close": ~beyond & d.from_asia_close.notna(),
        "sweep, reverse, past the close": swept & beyond,
        "Asia closed at its strong end, follow": with_asia & (d.asia_close_location > 0.25),
        "Asia closed at its far end, fade": against & (d.asia_close_location < -0.25),
    }
    print(f"\nASIA ENDS {label} London time")
    print(f"{'rule':40s} trades  win12-18 win19-24  netR12-18 netR19-24")
    for name, m in rules.items():
        t = one_per_day(d, m.to_numpy())
        a, b = t[t.year <= 2018], t[t.year >= 2019]
        print(f"{name:40s} {len(t):6d}  {a.win.mean():.3f}    {b.win.mean():.3f}    {a.net_r.mean():+.3f}    {b.net_r.mean():+.3f}")
    loc = d.asia_close_location
    cells = itertools.product((("with", with_asia), ("against", against)),
                              (("closed weak", loc < -1 / 6), ("closed middle", loc.abs() <= 1 / 6), ("closed strong", loc > 1 / 6)),
                              (("no sweep", ~swept & (d.asia_sweep_with == 0)), ("swept against", swept & (d.asia_sweep_with == 0)),
                               ("swept with", ~swept & (d.asia_sweep_with == 1)), ("swept both", swept & (d.asia_sweep_with == 1))),
                              (("past close", beyond), ("before close", ~beyond)))
    for combo in cells:
        m = np.logical_and.reduce([c[1].to_numpy() for c in combo])
        t = one_per_day(d, m)
        a, b = t[t.year <= 2018], t[t.year >= 2019]
        if len(a) >= 150 and len(b) >= 150:
            grid_all.append((label, " | ".join(c[0] for c in combo), len(a), a.win.mean(), a.net_r.mean(), len(b), b.win.mean(), b.net_r.mean()))

g = pd.DataFrame(grid_all, columns=["asia_end", "cell", "nA", "winA", "netA", "nB", "winB", "netB"])
print(f"\nGRID: {len(g)} cells with 150+ trades in both periods; positive after costs: 2012-18 {(g.netA > 0).sum()}, "
      f"2019-24 {(g.netB > 0).sum()}, both {((g.netA > 0) & (g.netB > 0)).sum()}")
top = g.sort_values("netA", ascending=False).head(10)
print(f"best 10 cells of 2012-18: win {top.winA.mean():.3f} -> {top.winB.mean():.3f}, net R {top.netA.mean():+.3f} -> {top.netB.mean():+.3f}, positive in 2019-24: {(top.netB > 0).sum()}/10")
print(g[(g.netA > 0) & (g.netB > 0)].sort_values("netB", ascending=False).head(8).to_string(index=False, float_format=lambda v: f"{v:.3f}"))
