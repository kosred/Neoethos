"""The pre-registered comparison of PREREG_rotation.md.

python3 rotation.py <cache-dir>    asks Yahoo and FRED for 2005 to 2024 only.
"""
import csv, datetime as dt, io, json, sys, urllib.request
from pathlib import Path
import numpy as np

ETFS = "SPY QQQ IWM EFA EEM EWJ VNQ IEF TLT LQD GLD SLV DBC USO FXE FXY".split()
KINDS = ("hold", "year", "quarter", "dip", "turn")
START, END = np.datetime64("2010-03-01"), np.datetime64("2024-12-31")
YEAR, RISK, PICKS, ALIKE, CONTROLS = 252, 0.10, 20, 0.7, 500


def fetch(target, url):
    if not target.exists():
        request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(urllib.request.urlopen(request, timeout=60).read())
    return target.read_text()


def load(cache):
    a, b = (int(dt.datetime(*d, tzinfo=dt.timezone.utc).timestamp()) for d in ((2005, 1, 1), (2025, 1, 1)))
    series = {}
    for name in ETFS + ["ACWI"]:
        url = f"https://query1.finance.yahoo.com/v8/finance/chart/{name}?period1={a}&period2={b}&interval=1d&events=div"
        r = json.loads(fetch(cache / f"{name}.json", url))["chart"]["result"][0]
        days = (np.array(r["timestamp"]) // 86_400).astype("datetime64[D]")
        series[name] = {d: p for d, p in zip(days, r["indicators"]["adjclose"][0]["adjclose"]) if p and d <= END}
    days = np.array(sorted(series["SPY"]))
    prices = np.full((len(series), len(days)), np.nan)
    for i, known in enumerate(series.values()):
        for d, day in enumerate(days):
            prices[i, d] = known.get(day, prices[i, d - 1] if d else np.nan)
    text = fetch(cache / "DTB3.csv", "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DTB3&cosd=2004-12-20&coed=2024-12-31")
    bills = {np.datetime64(r["observation_date"]): float(r["DTB3"]) for r in csv.DictReader(io.StringIO(text)) if r["DTB3"]}
    cash, rate = np.zeros(len(days)), 0.0
    for d in range(1, len(days)):
        for day in np.arange(days[d - 1], days[d]):
            rate = bills.get(day, rate)
            cash[d] += rate / 100 / 360
    return days, prices, cash


def signals(days, prices, cash):
    """Wanted weight of every strategy, decided at the close of each day."""
    n, t = prices.shape
    returns = np.zeros((n, t))
    returns[:, 1:] = np.nan_to_num(prices[:, 1:] / prices[:, :-1] - 1)
    month = days.astype("datetime64[M]")
    ends = np.r_[month[1:] != month[:-1], True]
    saved = np.cumsum(cash)
    want = np.zeros((n * len(KINDS), t))
    first = [int(np.argmax(~np.isnan(p))) for p in prices]
    # The calendar is known ahead: a day's place in its month, from both ends.
    place = np.zeros(t, int)
    for m in np.unique(month):
        rows = np.nonzero(month == m)[0]
        place[rows[:3]], place[rows[-1]] = 1, 1
    for i in range(n):
        size, keep, left = 0.0, {"year": 0.0, "quarter": 0.0}, 0
        for d in range(first[i] + 61, t):
            sigma = returns[i, d - 59 : d + 1].std(ddof=1)
            if ends[d]:
                size = min(1.0, RISK / (sigma * YEAR**0.5)) if sigma > 0 else 0.0
                for key, back in (("year", 252), ("quarter", 63)):
                    if d - back >= first[i]:
                        keep[key] = float(prices[i, d] / prices[i, d - back] - 1 > saved[d] - saved[d - back])
            left = 5 if prices[i, d] / prices[i, d - 5] - 1 < -sigma * 5**0.5 else max(left - 1, 0)
            # Decided today, traded at the next close, so it earns from the day after.
            turn = float(place[d + 2]) if d + 2 < t else 0.0
            for k, on in enumerate((1.0, keep["year"], keep["quarter"], float(left > 0), turn)):
                want[i * len(KINDS) + k, d] = on * size
    return returns, want, ends


def sharpe(x):
    s = x.std(axis=-1, ddof=1)
    return np.where(s > 1e-12, x.mean(axis=-1) / np.where(s > 1e-12, s, 1) * YEAR**0.5, -np.inf)


def later(weights):
    """A weight decided at one close earns from the second day after it."""
    out = np.zeros_like(weights)
    out[..., 2:] = weights[..., :-2]
    return out


def earn(asset_weights, excess, cost):
    held = later(asset_weights)
    traded = np.abs(np.diff(held, axis=1, prepend=0.0)).sum(0)
    return (held * excess).sum(0) - cost * traded, traded


def portfolio(choose, want, own, ends, start):
    """Monthly weights per strategy, scaled to the same risk without leverage."""
    n, t = want.shape
    weights, now = np.zeros((n, t)), np.zeros(n)
    for d in range(start, t):
        if ends[d] or d == start:
            now = choose(d)
            past = now @ own[:, d - YEAR + 1 : d + 1]
            sigma = past.std(ddof=1) * YEAR**0.5
            full = now @ np.maximum(want[:, d - YEAR + 1 : d + 1].max(1), 1e-9)
            if sigma > 0 and full > 0:
                now = now * min(RISK / sigma, 1.0 / full)
        weights[:, d] = now
    return weights


def by_asset(weights, want):
    assets = (weights * want).reshape(len(ETFS), len(KINDS), -1).sum(1)
    return assets / np.maximum(assets.sum(0), 1.0)  # never more than the money there is


def pick(order, d, own, count):
    """Down the list, without anything too much like what is in already."""
    past = own[:, d - YEAR + 1 : d + 1]
    past = past - past.mean(1, keepdims=True)
    norm = np.sqrt((past**2).sum(1))
    past = past / np.where(norm > 0, norm, 1)[:, None]
    chosen = []
    for s in order:
        if len(chosen) == count:
            break
        if norm[s] > 0 and (not chosen or (past[chosen] @ past[s]).max() <= ALIKE):
            chosen.append(s)
    return chosen


def tstat(x):
    e = x - x.mean()
    var = (e @ e + 2 * sum((1 - k / 5) * (e[k:] @ e[:-k]) for k in range(1, 5))) / len(e)
    return x.mean() / np.sqrt(var / len(e))


def main():
    days, prices, cash = load(Path(sys.argv[1]))
    returns, want, ends = signals(days, prices[:-1], cash)
    excess = returns - cash
    world = np.r_[0.0, np.nan_to_num(prices[-1, 1:] / prices[-1, :-1] - 1)] - cash
    n, t = want.shape
    own = np.zeros((n, t))
    for s in range(n):
        own[s], _ = earn(want[s : s + 1], excess[s // len(KINDS)][None], 0.0010)
    begin = int(np.argmax(days >= START))
    start = begin - 2  # decided so that the first day earns
    names = [f"{e}-{k}" for e in ETFS for k in KINDS]
    base = np.arange(n)

    best = int(np.argmax(sharpe(own[:, 1:start + 1])))
    counts = {}

    def rotate(d):
        score = sharpe(own[:, d - YEAR + 1 : d + 1])
        order = [s for s in np.argsort(-score, kind="stable") if score[s] > 0]
        chosen = pick(order, d, own, PICKS)
        counts[d] = chosen
        return np.isin(base, chosen) / PICKS

    rules = {
        "FIXED": lambda d: (base == best) * 1.0,
        "STATIC": lambda d: np.ones(n) / n,
        "ROTATE": rotate,
    }
    span = slice(begin, t)
    even = np.zeros(t)
    mix = np.array([0.6, 0.4])
    for d in range(1, t):
        even[d] = mix @ (world[d], excess[ETFS.index("IEF"), d])
        mix = mix * (1 + np.array([world[d], excess[ETFS.index("IEF"), d]]) + cash[d]) if not ends[d] else np.array([0.6, 0.4])
        mix = mix / mix.sum()
    results = {"ACWI": (world, None), "60/40": (even, None)}
    stress = {}
    for name, rule in rules.items():
        assets = by_asset(portfolio(rule, want, own, ends, start), want)
        results[name] = earn(assets, excess, 0.0010)
        stress[name] = earn(assets, excess, 0.0025)[0]
    rng = np.random.default_rng(1)
    control = []
    for _ in range(CONTROLS):
        rule = lambda d: np.isin(base, pick(rng.permutation(n), d, own, len(counts[d]))) / PICKS
        x, _ = earn(by_asset(portfolio(rule, want, own, ends, start), want), excess, 0.0010)
        control.append(float(sharpe(x[span])))
    control = np.array(control)

    years = (days[-1] - days[begin]).astype(int) / 365.25
    print(f"{days[begin]} to {days[-1]}, first price of the youngest ETF {days[max(int(np.argmax(~np.isnan(p))) for p in prices[:-1])]}")
    print(f"FIXED holds {names[best]}. ROTATE holds {np.mean([len(c) for c in counts.values()]):.1f} strategies on average")
    print("              | a year  vol   Sharpe  maxDD | 1,000 become | worst month  months>0 | turnover/yr | against ACWI at equal risk")
    kept = {}
    for name, (x, traded) in results.items():
        x = x[span]
        total = x + cash[span]
        curve = np.cumprod(1 + total)
        drawdown = 1 - (curve / np.maximum.accumulate(np.r_[1.0, curve])[1:]).min()
        month = days[span].astype("datetime64[M]")
        monthly = np.array([np.prod(1 + total[month == m]) - 1 for m in np.unique(month)])
        w = world[span]
        gap = x / x.std() - w / w.std()
        weekly = np.array([gap[k : k + 5].sum() for k in range(0, len(gap) - 4, 5)])
        kept[name] = (float(sharpe(x)), drawdown, tstat(weekly) if name != "ACWI" else 0.0, curve[-1])
        print(
            f"{name:13s} | {curve[-1] ** (1 / years) - 1:+6.1%} {total.std() * YEAR**0.5:5.1%} {kept[name][0]:+6.2f} {drawdown:6.1%} | {1000 * curve[-1]:12.0f} | "
            f"{monthly.min():+11.1%} {np.mean(monthly > 0):9.0%} | {'' if traded is None else f'{traded[span].sum() / years:11.1f}':>11s} | t {kept[name][2]:+.2f}"
        )
    q = np.quantile(control, [0.05, 0.5, 0.95])
    share = np.mean(control < kept["ROTATE"][0])
    print(f"random rotation, Sharpe 5% / middle / 95%: {q[0]:+.2f} {q[1]:+.2f} {q[2]:+.2f}. ROTATE beats {share:.0%} of them")
    adds = kept["ROTATE"][0] > kept["STATIC"][0] and share >= 0.95
    print("1. rotation adds something:", "YES" if adds else "NO")
    for name in rules:
        s, dd, tt, _ = kept[name]
        rich = np.prod(1 + stress[name][span] + cash[span]) > np.prod(1 + cash[span])
        ok = all(s > kept[b][0] and dd < kept[b][1] for b in ("ACWI", "60/40")) and tt >= 2.1 and rich
        print(f"2. {name}: {'CANDIDATE' if ok else 'FAIL'} (stress cost, Sharpe {float(sharpe(stress[name][span])):+.2f})")


if __name__ == "__main__":
    main()
