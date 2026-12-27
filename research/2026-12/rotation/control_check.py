"""Was the random control of rotation.py fair? Written after its result, on the
question Ariadne raised in PR #62: random picks may lose only by trading more, or
by including rules that lost money lately.

python3 control_check.py <cache-dir>    also writes trace.csv and inputs.csv
"""
import hashlib, sys
from pathlib import Path
import numpy as np
from rotation import (CONTROLS, ETFS, KINDS, PICKS, START, YEAR, by_asset, earn, load, pick, portfolio, sharpe, signals)


def main():
    days, prices, cash = load(Path(sys.argv[1]))
    returns, want, ends = signals(days, prices[:-1], cash)
    excess = returns - cash
    n, t = want.shape
    own = np.stack([earn(want[s : s + 1], excess[s // len(KINDS)][None], 0.0010)[0] for s in range(n)])
    begin = int(np.argmax(days >= START))
    base, span, chosen = np.arange(n), slice(begin, t), {}

    def rotate(d):
        score = sharpe(own[:, d - YEAR + 1 : d + 1])
        chosen[d] = pick([s for s in np.argsort(-score, kind="stable") if score[s] > 0], d, own, PICKS)
        return np.isin(base, chosen[d]) / PICKS

    def judge(rule):
        weights = portfolio(rule, want, own, ends, begin - 2)
        assets = by_asset(weights, want)
        net, traded = earn(assets, excess, 0.0010)
        gross, _ = earn(assets, excess, 0.0)
        return float(sharpe(net[span])), float(sharpe(gross[span])), traded[span].sum() / ((t - begin) / YEAR), weights

    net, gross, turnover, weights = judge(rotate)
    print(f"ROTATE   net {net:+.3f} gross {gross:+.3f} turnover {turnover:.1f}")
    print("STATIC   net %+.3f gross %+.3f turnover %.1f" % judge(lambda d: np.ones(n) / n)[:3])
    for label, positive in (("any rule (the frozen control)", False), ("only rules with a positive last year", True)):
        rng, seen = np.random.default_rng(1), []

        def draw(d):
            order = rng.permutation(n)
            if positive:
                score = sharpe(own[:, d - YEAR + 1 : d + 1])
                order = [s for s in order if score[s] > 0]
            return np.isin(base, pick(order, d, own, len(chosen[d]))) / PICKS

        for _ in range(CONTROLS):
            seen.append(judge(draw)[:3])
        seen = np.array(seen)
        print(
            f"random, {label}: middle net {np.median(seen[:, 0]):+.3f} gross {np.median(seen[:, 1]):+.3f} turnover {np.median(seen[:, 2]):.1f} | "
            f"ROTATE beats {(seen[:, 0] < net).sum()}/{CONTROLS} net, {(seen[:, 1] < gross).sum()}/{CONTROLS} gross"
        )
    names = [f"{e}-{k}" for e in ETFS for k in KINDS]
    lines = ["decided,filled_at_close,first_return,weight_each,chosen"]
    for d, picks in sorted(chosen.items()):
        if d + 2 < t:
            size = weights[:, d].max()
            lines.append(f"{days[d]},{days[d + 1]},{days[d + 2]},{size:.6f},{' '.join(names[s] for s in picks)}")
    Path("trace.csv").write_text("\n".join(lines) + "\n")
    text = lambda x: hashlib.sha256("\n".join("" if np.isnan(v) else repr(round(float(v), 4)) for v in x).encode()).hexdigest()
    rows = ["series,first_day,last_day,rows,sha256_of_values_rounded_to_4_decimals"]
    for name, series in zip(ETFS + ["ACWI"], prices):
        first = int(np.argmax(~np.isnan(series)))
        rows.append(f"{name},{days[first]},{days[-1]},{t - first},{text(series[first:])}")
    rows.append(f"DTB3 file,,,,{hashlib.sha256((Path(sys.argv[1]) / 'DTB3.csv').read_bytes()).hexdigest()}")
    Path("inputs.csv").write_text("\n".join(rows) + "\n")


if __name__ == "__main__":
    main()
