"""The six pre-registered crypto tests of PREREG_crypto.md.

python3 crypto.py <cache-dir>    reads what fetch.py stored.
"""
import json, sys
from pathlib import Path
import numpy as np

DAY = 86_400_000
FIRST, LAST = np.datetime64("2019-09-01"), np.datetime64("2024-12-31")
START, SPLIT, END = np.datetime64("2020-09-07"), np.datetime64("2022-11-01"), np.datetime64("2024-12-30")
DAYS = np.arange(FIRST, LAST + 1)
COSTS = {"base": {"perp": 0.0010, "spot": 0.0065}, "stress": {"perp": 0.0020, "spot": 0.0095}}
GONE = 0.01


def load(cache):
    names = sorted(p.stem for p in (cache / "perp").glob("*.json"))
    n, t = len(names), len(DAYS)
    first = int(FIRST.astype("datetime64[ms]").astype(np.int64))
    book = {k: np.full((n, t), np.nan) for k in ("perp_open", "perp_close", "volume", "spot_open", "spot_close")}
    funding = np.zeros((n, t))
    for i, name in enumerate(names):
        for kind in ("perp", "spot"):
            path = cache / kind / f"{name}.json"
            for row in json.loads(path.read_text()) if path.exists() else []:
                d = (row[0] - first) // DAY
                if 0 <= d < t:
                    book[kind + "_open"][i, d], book[kind + "_close"][i, d] = row[1], row[4]
                    if kind == "perp":
                        book["volume"][i, d] = row[5]
        for time, rate in json.loads((cache / "funding" / f"{name}.json").read_text()):
            # A payment belongs to the day that ends with it: (start, end].
            d = (round(time / 60_000) * 60_000 - first - 1) // DAY
            if 0 <= d < t:
                funding[i, d] += rate
    return names, book, funding


def day_return(open_, close):
    """From this day's open to the next one, or to the last close when it stops."""
    following = np.full_like(open_, np.nan)
    following[:, :-1] = open_[:, 1:]
    stops = np.isnan(following) & ~np.isnan(open_)
    stops[:, -1] = False
    end = np.where(stops, close, following)
    return np.nan_to_num(end / open_ - 1), stops


def simulate(targets, legs, costs):
    """`targets[d]`: leg -> weights, given on the days that trade. Weights drift
    with prices in between. Returns the daily net returns and the turnover."""
    n, t = next(iter(legs.values()))["ret"].shape
    held = {leg: np.zeros(n) for leg in legs}
    out, turnover = np.zeros(t), np.zeros(t)
    for d in range(t):
        cost = 0.0
        if d in targets:
            for leg, now in held.items():
                goal = np.where(np.isnan(legs[leg]["open"][:, d]), 0.0, targets[d].get(leg, np.zeros(n)))
                traded = np.abs(goal - now).sum()
                cost += traded * costs[leg]
                turnover[d] += traded
                held[leg] = goal
        gain = 0.0
        for leg, now in held.items():
            move = now * legs[leg]["ret"][:, d]
            gain += move.sum() - (now * legs[leg]["funding"][:, d]).sum()
            stopped = legs[leg]["stops"][:, d]
            cost += np.abs(now[stopped]).sum() * (costs[leg] + GONE)
            now = np.where(stopped, 0.0, now + move)
            held[leg] = now
        out[d] = gain - cost
        for leg in held:
            held[leg] = held[leg] / (1 + out[d])
    return out, turnover


def main():
    names, book, funding = load(Path(sys.argv[1]))
    n, t = len(names), len(DAYS)
    zero = np.zeros((n, t))
    legs = {}
    for leg in ("perp", "spot"):
        ret, stops = day_return(book[leg + "_open"], book[leg + "_close"])
        legs[leg] = {"ret": ret, "stops": stops, "open": book[leg + "_open"], "funding": funding if leg == "perp" else zero}
    close, volume = book["perp_close"], book["volume"]
    mondays = [d for d in range(t) if START <= DAYS[d] < END and (DAYS[d].astype(int) + 3) % 7 == 0]
    months, universe, universes = None, None, {}
    for d in mondays:
        month = DAYS[d].astype("datetime64[M]")
        if month != months:
            months = month
            live = ~np.isnan(book["perp_open"][:, d]) & (np.isfinite(close[:, :d]).sum(1) >= 130) & np.isfinite(close[:, d - 121 : d]).all(1)
            size = np.where(live, np.nanmean(np.where(live[:, None], volume[:, d - 30 : d], 0.0), 1), -1)
            order = np.argsort(-size, kind="stable")
            universe, rebalance = order[: live.sum()], True
        else:
            rebalance = False
        universes[d] = (universe, rebalance)

    tests = {k: {} for k in ("T1", "T2", "C1", "C2", "X1", "X2")}
    majors, pairs = [names.index("BTCUSDT"), names.index("ETHUSDT")], set()
    for d in mondays:
        ranked, rebalance = universes[d]
        alive = [i for i in ranked if np.isfinite(book["perp_open"][i, d]) and np.isfinite(close[i, d - 1])]
        # Trend
        w = np.zeros(n)
        for i in [i for i in ranked[:10] if i in alive]:
            past = [close[i, d - 1] / close[i, d - 1 - back] - 1 for back in (20, 60, 120)]
            logs = np.diff(np.log(close[i, d - 61 : d]))
            w[i] = np.mean(np.sign(past)) * 0.20 / (logs.std(ddof=1) * np.sqrt(365) * 10)
        tests["T1"][d], tests["T2"][d] = {"perp": np.maximum(w, 0)}, {"perp": w}
        # Carry, always in
        if rebalance:
            w = np.zeros(n)
            w[majors] = 1 / 3
            tests["C1"][d] = {"spot": w, "perp": -w}
        week = funding[:, d - 7 : d].mean(1) * 365
        # Carry, selective
        top30 = [i for i in ranked[:30] if i in alive]
        both = {i for i in top30 if np.isfinite(book["spot_open"][i, d])}
        priced = lambda i: np.isfinite(book["spot_open"][i, d]) and np.isfinite(book["perp_open"][i, d])
        pairs = {i for i in pairs if week[i] >= 0.05 and priced(i)}
        for i in sorted(both - pairs, key=lambda i: -week[i]):
            if len(pairs) < 10 and week[i] > 0.15:
                pairs.add(i)
        w = np.zeros(n)
        w[sorted(pairs)] = 1 / 15
        tests["C2"][d] = {"spot": w, "perp": -w}
        # Cross-section
        side = len(top30) // 5
        for key, score in (("X1", -week), ("X2", close[:, d - 1] / close[:, d - 29] - 1)):
            order = sorted(top30, key=lambda i: -score[i])
            w = np.zeros(n)
            if side:
                w[order[:side]], w[order[-side:]] = 0.5 / side, -0.5 / side
            tests[key][d] = {"perp": w}
    print(f"{n} perpetuals, {len(mondays)} Mondays, first universe {[names[i] for i in universes[mondays[0]][0][:10]]}")
    print("test cost   | net/yr  vol  Sharpe  NW t |  A total  B total | maxDD | worst month  months>0 | turnover/yr | verdict")
    span = slice(mondays[0], int((END - FIRST).astype(int)))
    days = DAYS[span]
    for key, targets in tests.items():
        kept = {}
        for level, costs in COSTS.items():
            daily, turnover = simulate(targets, legs, costs)
            daily, turnover = daily[span], turnover[span]
            curve = np.cumprod(1 + daily)
            total = lambda mask: np.prod(1 + daily[mask]) - 1
            a, b = total(days < SPLIT), total(days >= SPLIT)
            weeks = np.array([np.prod(1 + daily[k : k + 7]) - 1 for k in range(0, len(daily) - 6, 7)])
            x = weeks - weeks.mean()
            var = (x @ x + 2 * sum((1 - lag / 5) * (x[lag:] @ x[:-lag]) for lag in range(1, 5))) / len(x)
            tstat = weeks.mean() / np.sqrt(var / len(x))
            drawdown = 1 - (curve / np.maximum.accumulate(np.r_[1.0, curve])[1:]).min()
            month = days.astype("datetime64[M]")
            monthly = np.array([total(month == m) for m in np.unique(month)])
            years = len(daily) / 365
            kept[level] = (a > 0 and b > 0, tstat, drawdown, curve[-1] > 1)
            verdict = ""
            if level == "stress":
                ok, tb, dd, _ = kept["base"]
                verdict = "CANDIDATE" if ok and tb >= 2.4 and dd <= 0.30 and kept["stress"][3] else "FAIL"
            print(
                f"{key:4s} {level:6s} | {curve[-1] ** (1 / years) - 1:+6.1%} {daily.std() * 365**0.5:5.1%} "
                f"{daily.mean() / daily.std() * 365**0.5:+6.2f} {tstat:+6.2f} | {a:+8.1%} {b:+8.1%} | {drawdown:5.1%} | "
                f"{monthly.min():+7.1%} {np.mean(monthly > 0):8.0%} | {turnover.sum() / years:8.1f} | {verdict}"
            )


if __name__ == "__main__":
    main()
