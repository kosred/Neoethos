"""Independent text replica of bb640175 PREREG_rotation, #62. Offline only.

Python 3.11+, NumPy 2.3.5, pandas 2.2.3. Default: seeded synthetic iid null, business weekdays, zero cash. No market data.
For a trusted, already date-isolated CSV ONLY, use --panel PATH --sha256 HASH
--trace FILE. Date (ISO US trading session), 16 adjusted closes in ETF order,
ACWI adjusted close, DTB3 percent. Never feed an unbounded or mixed file.
Leading pre-inception blanks allowed. Session calendar assumed known ex ante.
The hash checks input identity, not provenance or permission to access it.

Conventions to reconcile before interpreting data:
* Shared ETF start, 60 daily sample std for sizing and sqrt(5) dip threshold.
  Repeat dip extends the signal. Turn earns last and first three sessions
  via advance calendar orders. DTB3 prior session, 91-day discount proxy.
* End t decision, close t+1 target change with fees, t+2 first return.
  Net target differences, no drift trades within sleeves. Start in cash.
  Benchmarks start invested, monthly 60/40 drifts, no benchmark fees.
* Random order over all nonflat rules (positive-only alternative for synthetic
  diagnostics). Same count, signed correlation ceiling, redraw short orders.
  Net daily excess for ranks, correlation and risk. FIXED starts ranking at
  common sleeve inception. Stress and zero-fee twins keep base targets.
* Weekly W-FRI compounded excess, scale ACWI down/up for the statistic only,
  Bartlett HAC(4). Net values in input currency. No FX, tax or lot modelling.
"""
import argparse
import hashlib
from pathlib import Path
import io

import numpy as np
import pandas as pd

ETF = "SPY QQQ IWM EFA EEM EWJ VNQ IEF TLT LQD GLD SLV DBC USO FXE FXY".split()
LABEL = [s + "-" + k for s in ETF for k in ("hold", "year", "quarter", "dip", "turn")]
FEE = .001
START = pd.Timestamp("2010-03-01")
END = pd.Timestamp("2024-12-31")


def synthetic(seed=62):
    d = pd.bdate_range("2005-01-03", END)
    z = np.random.default_rng(seed).normal(0, .01, (len(d), 17))
    panel = pd.DataFrame(100 * (1 + z).cumprod(axis=0), index=d, columns=ETF + ["ACWI"])
    panel["DTB3"] = 0.
    return panel


def prepare(panel):
    d = panel.index
    if (not d.is_monotonic_increasing or not d.is_unique or d[0] < pd.Timestamp("2005-01-01")
            or d[-1] != END or START not in d or d.tz is not None
            or not d.equals(d.normalize()) or (d.dayofweek > 4).any()):
        raise ValueError("invalid or out-of-period calendar")
    p = panel[ETF]
    for s in ETF + ["ACWI"]:
        v = panel[s].dropna()
        if (v.empty or not np.isfinite(v).all() or v.min() <= 0
                or panel.loc[v.index[0]:, s].isna().any()):
            raise ValueError("empty or broken close history " + s)
    p = p.dropna()
    d = p.index
    start = d.get_loc(START)
    if start < 504 or pd.isna(panel.ACWI.loc[d[start-1]]):
        raise ValueError("insufficient warmup")
    days = d.to_series().diff().dt.days.fillna(0)
    if days.max() > 5:
        raise ValueError("calendar gap")
    rate = panel.DTB3.ffill(limit=4).shift().loc[d] / 100
    rate.iloc[0] = 0.
    if not np.isfinite(rate).all() or (rate.abs() >= 1).any():
        raise ValueError("missing or invalid bill rate")
    cash = (1 - rate * 91 / 360) ** (-days / 91) - 1
    ret = p.pct_change(fill_method=None).fillna(0.)
    month = d.to_period("M")
    # Use the known session calendar, not missing prices, to schedule turn.
    end = np.r_[month[1:] != month[:-1], True]
    first3 = pd.Series(1, index=d).groupby(month).cumcount().to_numpy() < 3
    turn = np.r_[(end | first3)[2:], False, False]
    vol = ret.rolling(60, min_periods=60).std()
    vol.iloc[:60] = np.nan
    size = (.10 / (vol * np.sqrt(252))).clip(upper=1)
    size.loc[~end] = np.nan
    size = size.ffill().fillna(0.).to_numpy()

    def trend(n):
        momentum = p.pct_change(n, fill_method=None)
        hurdle = np.expm1(np.log1p(cash).rolling(n).sum())
        return momentum.gt(hurdle, axis=0).astype(float).where(
            pd.Series(end, index=d), axis=0).ffill().fillna(0.).to_numpy()

    dip = p.pct_change(5, fill_method=None) < -vol * np.sqrt(5)
    signal = np.stack([np.ones_like(size), trend(252), trend(63),
                       dip.rolling(5, min_periods=1).max().to_numpy(),
                       np.broadcast_to(turn[:, None], size.shape)], axis=2)
    order = (signal * size[:, :, None]).reshape(len(d), 80)
    filled = np.vstack((np.zeros((1, 80)), order[:-1]))
    held = np.vstack((np.zeros((1, 80)), filled[:-1]))
    excess = ret.sub(cash, axis=0).to_numpy()
    net = held * np.repeat(excess, 5, axis=1) - FEE * abs(filled - held)
    acwi = panel.ACWI.loc[d[start-1]:].pct_change(fill_method=None).iloc[1:].to_numpy()
    return d, start, end, order, net, excess, cash.to_numpy(), acwi


def sharpe(x):
    sd = x.std(axis=0, ddof=1)
    return np.divide(x.mean(axis=0) * np.sqrt(252), sd,
                     out=np.full(np.shape(sd), -np.inf), where=sd > 1e-12)


def greedy(order, masks, k):
    chosen, blocked = [], 0
    if k:
        for i in order:
            if not (blocked >> int(i)) & 1:
                chosen.append(i)
                blocked |= masks[i]
                if len(chosen) == k:
                    break
    return chosen


def pick(x, fixed, rng, controls, positive=False):
    score = sharpe(x)
    cov = np.cov(x, rowvar=False)
    sd = np.sqrt(np.diag(cov))
    conflict = cov > .7 * np.outer(sd, sd)
    masks = [int.from_bytes(b, "little") for b in np.packbits(conflict, axis=1, bitorder="little")]
    ranked = np.argsort(-score, kind="stable")
    ids = greedy(ranked[score[ranked] > 0], masks, 20)
    weights = np.zeros((3 + controls, 80))
    weights[0, fixed] = 1
    weights[1] = 1 / 80
    weights[2, ids] = 1 / 20
    eligible = np.flatnonzero(score > 0 if positive else np.isfinite(score))
    rejected = 0
    for j in range(3, len(weights)):
        for _ in range(10000):
            sample = greedy(rng.permutation(eligible), masks, len(ids))
            if len(sample) == len(ids):
                weights[j, sample] = 1 / 20
                break
            rejected += 1
        else:
            raise ValueError("matched control unavailable")
    annual = np.sqrt(np.maximum(0, ((weights @ cov) * weights).sum(axis=1)) * 252)
    scale = .10 / np.maximum(.10, annual)
    return weights * scale[:, None], ids, rejected, scale[2]


def step(old, target, excess):
    # Old units earn the current close. Only the net ETF change trades here.
    return (old * excess).sum(axis=1), abs(target - old).sum(axis=1)


def simulate(panel, controls=500, positive=False):
    d, start, end, order, net, excess, cash, acwi = prepare(panel)
    fixed = int(np.argmax(sharpe(net[62:start])))
    rng = np.random.default_rng(62)
    n = len(d) - start
    gross = np.zeros((n, 3 + controls))
    trade = np.zeros_like(gross)
    old = np.zeros((3 + controls, 16))
    trace = []
    balanced = np.empty(n)
    rejected = 0
    for i, t in enumerate(range(start-1, len(d)-1)):
        if end[t]:
            w, ids, failures, scale = pick(net[t-251:t+1], fixed, rng, controls, positive)
            rejected += failures
            trace.append((d[t], d[t+1], d[t+2] if t+2 < len(d) else None,
                          LABEL[fixed], len(ids), scale, " ".join(LABEL[k] for k in ids)))
            mix = .6
        target = (w.reshape(-1, 16, 5) * order[t].reshape(16, 5)).sum(axis=2)
        if target.min() < 0 or target.sum(axis=1).max() > 1 + 1e-12:
            raise ValueError("exposure out of bounds")
        gross[i], trade[i] = step(old, target, excess[t+1])
        old = target
        balanced[i] = mix * acwi[i] + (1-mix) * (cash[t+1] + excess[t+1, 7])
        mix *= (1 + acwi[i]) / (1 + balanced[i])
    return (d[start:], cash[start:], gross, trade, acwi, balanced, rejected,
            pd.DataFrame(trace, columns="decision fill first_return fixed count scale members".split()))


def hac(x):
    z = x - x.mean()
    q = z @ z + 2 * sum((1-k/5) * (z[k:] @ z[:-k]) for k in range(1, 5))
    return x.sum() / np.sqrt(q) if q > 0 else np.nan


def report(result):
    d, cash, gross, trade, acwi, mix, rejected, trace = result
    net = gross - FEE * trade
    s = sharpe(net)
    s0 = sharpe(gross)
    print(trace.head(2).to_string(index=False))
    print("months, mean count, rejected draws", len(trace), trace["count"].mean(), rejected)
    print("annual turnover ROTATE and median random", trade[:, 2].mean()*252,
          np.median(trade[:, 3:].mean(axis=0))*252)
    for name, a in [("gross", s0), ("net", s)]:
        print(name, "ROTATE, random q05/q50/q95, strictly beaten", a[2],
              np.quantile(a[3:], [.05, .50, .95]), int((a[3:] < a[2]).sum()))
    x = np.column_stack([net[:, :3] + cash[:, None], acwi, mix, cash])
    wealth = (1+x).cumprod(axis=0)
    dd = (1 - wealth / np.maximum(1, np.maximum.accumulate(wealth, axis=0))).max(axis=0)
    sr = sharpe(x - cash[:, None])
    weekly = (1 + pd.DataFrame(x, index=d)).resample("W-FRI").prod().to_numpy() - 1
    y = weekly[:, :5] - weekly[:, [5]]
    print("rotation adds", bool(s[2] > s[1] and s[2] > np.quantile(s[3:], .95)))
    for j, name in enumerate(["FIXED", "STATIC", "ROTATE", "ACWI", "60/40"]):
        print(name, "Sharpe, DD, per 1000", sr[j], dd[j], 1000 * wealth[-1, j])
        if j < 3:
            delta = y[:, j] - y[:, 3] * y[:, j].std() / y[:, 3].std()
            t = hac(delta)
            stress = (1 + cash + gross[:, j] - .0025 * trade[:, j]).prod()
            passed = (sr[j] > max(sr[3:5]) and dd[j] < min(dd[3:5])
                      and t >= 2.1 and stress > wealth[-1, 5])
            print("NW4, stress wealth ratio, candidate", t, stress, bool(passed))


def checks():
    panel = synthetic()
    d, start, end, order, net, *_ = prepare(panel)
    assert end[start-1] and d[start-1] == pd.Timestamp("2010-02-26")
    one = np.ones((1, 1))
    # A shock at fill belongs only to the old position.
    g, v = step(one*0, one, np.array([.10]))
    assert g[0] == 0 and v[0] == 1
    assert step(one, one*0, np.array([.10]))[0][0] == .10
    assert step(one, one, np.array([-.10]))[1][0] == 0
    assert order[start-3, 4] > 0 and order[start, 4] > 0 and order[start+1, 4] == 0
    base = simulate(panel, 6)
    assert len(base[-1]) == 178 and not base[2][0].any()
    assert base[-1].iloc[0].first_return == pd.Timestamp("2010-03-02")
    for j in (0, 60, 120, 177):
        t = base[-1].iloc[j].decision
        changed = panel.copy()
        changed.loc[d > t, ETF] = 100.
        changed.loc[d > t, "DTB3"] = 4.
        other = simulate(changed, 6)
        pd.testing.assert_frame_equal(base[-1].iloc[:j+1], other[-1].iloc[:j+1])
        i = d.get_loc(t) + 2 - start
        np.testing.assert_array_equal(base[3][:i], other[3][:i])
        np.testing.assert_array_equal(base[2][:i-1], other[2][:i-1])
    # Negative control: choosing a bridge first can leave too few slots.
    assert greedy([0, 1, 2], [7, 3, 5], 2) == [0]
    assert greedy([1, 0, 2], [7, 3, 5], 2) == [1, 2]
    # A causal feed with different first tradable dates, an internal hole,
    # and its repaired copy. A late inception must not backfill prehistory.
    late = panel.copy()
    late.iloc[:520, 0] = np.nan
    late.iloc[:800, 16] = np.nan
    late.iloc[915, 3] = np.nan
    try:
        prepare(late)
    except ValueError as exc:
        assert "broken close" in str(exc)
    else:
        raise AssertionError("internal missing close accepted")
    late.iloc[915, 3] = panel.iloc[915, 3]
    assert prepare(late)[0][0] == d[520]
    # Freeze monthly membership before shock. New ETF position must earn
    # zero on the fill date and exactly its old weight times r on day two.
    spike = panel.copy()
    spike.loc[d[start]:, ETF] *= 1.10
    spike.loc[d[start+1]:, ETF] *= 1.05
    spike_result = simulate(spike, 6)
    assert not spike_result[2][0].any()
    np.testing.assert_allclose(spike_result[2][1], 1.05*base[2][1]+.05*base[3][0],
                               rtol=1e-11, atol=1e-13)
    print("clock, mutation, count, input and exposure checks passed")


def null_test(seed):
    a = simulate(synthetic(seed))
    b = simulate(synthetic(seed), positive=True)
    pd.testing.assert_frame_equal(a[-1], b[-1])
    for key in (2, 3):
        np.testing.assert_array_equal(a[key][:, :3], b[key][:, :3])
    out = [seed]
    for run in (a, b):
        for fee in (0., FEE):
            s = sharpe(run[2] - fee * run[3])
            out += [int((s[2] > s[3:]).sum()), int(s[2] > s[1] and s[2] > np.quantile(s[3:], .95))]
        out += [int(run[6])]
    print(*out, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--panel")
    parser.add_argument("--sha256")
    parser.add_argument("--trace")
    parser.add_argument("--null-seed", type=int, help=(
        "seed, then for all and positive pools respectively: "
        "gross beaten, gross adds, net beaten, net adds, redraws"))
    args = parser.parse_args()
    if args.null_seed is not None:
        if args.panel:
            parser.error("null test is synthetic only")
        null_test(args.null_seed)
        raise SystemExit
    checks()
    if args.panel:
        if not args.sha256:
            parser.error("trusted dated panel hash required")
        raw = Path(args.panel).read_bytes()
        if hashlib.sha256(raw).hexdigest() != args.sha256:
            parser.error("panel hash mismatch")
        data = pd.read_csv(io.BytesIO(raw), index_col="Date", parse_dates=["Date"])
        print("EXPLORATORY INPUT", args.sha256)
    else:
        print("SYNTHETIC ONLY")
        data = synthetic()
    result = simulate(data)
    report(result)
    if args.trace:
        trace = result[-1].copy()
        trace["source"] = args.sha256 if args.panel else "synthetic-62"
        trace.to_csv(args.trace, index=False, mode="x")
    if not args.panel:
        print("SYNTHETIC positive-only random eligibility sensitivity")
        report(simulate(data, positive=True))
