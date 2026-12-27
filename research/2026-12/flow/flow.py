"""Do the sizes offered at bid and ask say something the price does not? See PREREG_flow.md.

python3 flow.py collect <cache-dir>    one pass over the free quotes, kept as minutes
python3 flow.py run <cache-dir>        checks on a planted signal; add `real` for the frozen test
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE / "library"), str(HERE / "from-scratch")]
import fix_quotes
from library import tstat
from markets import ridge, trees

BACK, HOLDS, COMMISSION, BIG = (1, 5, 15, 60), (15, 60, 240), 0.65, 20.0
FIELDS = ("bid", "ask", "last", "spread", "flow", "tilt")
START, SCORE = "2020-04-01", "2021-07-01"


def by_minute(sec, bid, ask, bid_size, ask_size):
    """First bid and ask of each minute, its last middle price and spread, and what happened to the sizes."""
    b, a = np.minimum(bid_size, BIG), np.minimum(ask_size, BIG)
    step = np.zeros(len(sec))
    step[1:] = (
        b[1:] * (bid[1:] >= bid[:-1]) - b[:-1] * (bid[1:] <= bid[:-1])
        - a[1:] * (ask[1:] <= ask[:-1]) + a[:-1] * (ask[1:] >= ask[:-1])
    )
    minute = (sec // 60).astype(np.int64)
    at = np.flatnonzero(np.r_[True, minute[1:] != minute[:-1]])
    end = np.r_[at[1:], len(sec)] - 1
    count = end - at + 1
    return pd.DataFrame({
        "bid": bid[at], "ask": ask[at], "last": (bid[end] + ask[end]) / 2, "spread": ask[end] - bid[end],
        "flow": np.add.reduceat(step, at), "tilt": np.add.reduceat((b - a) / (b + a), at) / count,
    }, index=minute[at])


def collect(cache):
    cache = Path(cache)
    parts = {}

    def keep(pair, month, sec, bid, ask, sizes):
        # Only the month itself; the days before it came with the file before.
        now = sec >= month.start_time.timestamp()
        parts.setdefault(pair, []).append(by_minute(sec[now], bid[now], ask[now], *(s[now] for s in sizes)))

    fix_quotes.collect(cache / "fills_again.csv", keep, sizes=True)
    for pair, months in parts.items():
        d = pd.concat(months)
        assert d.index.is_monotonic_increasing and d.index.is_unique
        np.savez(cache / f"flow_{pair}.npz", minute=d.index.to_numpy(), **{k: d[k].to_numpy(np.float64 if k in FIELDS[:3] else np.float32) for k in FIELDS})


def grid(pair, z, hold):
    """Decisions of one holding time: day, facts, middle move after the entry and what a buy and a sell make."""
    pip = 0.01 if "jpy" in pair else 0.0001
    days = pd.date_range(START, "2024-12-31", freq="B")
    seven = np.array([int((d + pd.Timedelta(hours=7)).tz_localize("Europe/London").timestamp() // 60) for d in days])
    t = (seven[:, None] + np.arange(0, 780 - hold + 1, hold)).ravel()
    day = np.repeat(np.arange(len(days)), len(t) // len(days))
    minute = z["minute"]
    first, last = minute[0], minute[-1]
    full = np.full(last - first + 2, -1)
    full[minute - first] = np.arange(len(minute))
    whole = np.maximum.accumulate(full)  # latest minute with a quote
    row = lambda m: whole[np.clip(m - first, 0, len(whole) - 1)]
    exact = lambda m: np.where((m >= first) & (m <= last), full[np.clip(m - first, 0, len(full) - 1)], -1)
    flow, tilt = np.r_[0.0, np.cumsum(z["flow"], dtype=float)], np.r_[0.0, np.cumsum(z["tilt"], dtype=float)]
    now, enter, leave = row(t - 1), exact(t + 1), exact(t + 1 + hold)
    ok = (t - 61 >= first) & (enter >= 0) & (leave >= 0) & (t - 1 - minute[now] <= 3)
    price, sizes = [], []
    for back in BACK:
        before = row(t - 1 - back)
        price.append((z["last"][now] - z["last"][before]) / pip)
        sizes += [flow[now + 1] - flow[before + 1], (tilt[now + 1] - tilt[before + 1]) / np.maximum(now - before, 1)]
    facts = np.array(price + sizes).T
    facts[~ok] = np.nan
    # Each fact against its usual size in the twenty days before this one.
    square = pd.DataFrame(facts**2).groupby(day).mean().rolling(20, min_periods=10).mean().shift(1).to_numpy()
    facts = np.clip(facts / np.sqrt(square)[day], -5, 5)
    ok &= np.isfinite(facts).all(axis=1)
    middle = (z["bid"] + z["ask"]) / 2
    move = (middle[leave] - middle[enter]) / pip
    buy, sell = (z["bid"][leave] - z["ask"][enter]) / pip - COMMISSION, (z["bid"][enter] - z["ask"][leave]) / pip - COMMISSION
    d = {"day": days[day][ok], "facts": facts[ok], "move": move[ok], "buy": buy[ok], "sell": sell[ok], "cost": (z["spread"][now] / pip + COMMISSION)[ok]}
    return d, facts[ok][:, len(BACK) + 2 * BACK.index(15)]


def guesses(d, model, columns, move):
    quarter = d["day"].to_period("Q")
    out = np.full(len(move), np.nan)
    for q in pd.period_range(SCORE, "2024-12-31", freq="Q"):
        old, new = quarter < q, quarter == q
        # The last days before the quarter are over: no trade lasts beyond its own day.
        out[new] = model(d["facts"][old][:, columns], move[old], d["facts"][new][:, columns])
    return out


def study(data, planted):
    everyone = {}
    for (pair, hold), (d, flow15) in data.items():
        shift = 0.3 * flow15 if planted else 0.0
        move, buy, sell = d["move"] + shift, d["buy"] + shift, d["sell"] - shift
        price = list(range(len(BACK)))
        for label, model in (("LINE", ridge), ("TREES", trees)):
            daily, link = {}, {}
            for arm, columns in (("PRICE", price), ("FLOW", list(range(d["facts"].shape[1])))):
                g = guesses(d, model, columns, move)
                use = np.isfinite(g)
                net = np.where(g > d["cost"], buy, np.where(g < -d["cost"], sell, 0.0))[use]
                days = d["day"][use]
                daily[arm] = pd.Series(net).groupby(days).sum()
                link[arm] = np.corrcoef(g[use], move[use])[0, 1]
                # In proportion to the guess, in units of the usual move, before costs.
                held = pd.Series(g[use] / g[use].std() * move[use] / move[use].std()).groupby(days).mean()
                everyone.setdefault((label, hold, arm), {})[pair] = held
                trades = int((np.abs(g[use]) > d["cost"][use]).sum())
            x, gain = daily["FLOW"].to_numpy(), (daily["FLOW"] - daily["PRICE"]).to_numpy()
            half, t = len(x) // 2, tstat(x)
            ok = t >= 3.1 and x[:half].mean() > 0 and x[half:].mean() > 0 and tstat(gain) >= 2
            print(
                f"{pair} {label:5s} {hold:3d}m: {trades:5d} trades, net {x.mean():+6.2f} pips a day (t {t:+.2f}), halves {x[:half].mean():+.2f} {x[half:].mean():+.2f}, "
                f"better than price alone by {gain.mean():+.2f} (t {tstat(gain):+.2f}) | link with the move {link['PRICE']:+.4f} -> {link['FLOW']:+.4f} -> {'PASS' if ok else 'FAIL'}", flush=True,
            )
    print("information before costs, all pairs together, per decision in usual moves:")
    for label in ("LINE", "TREES"):
        for hold in HOLDS:
            arms = {arm: pd.DataFrame(everyone[label, hold, arm]).mean(axis=1) for arm in ("PRICE", "FLOW")}
            gain = (arms["FLOW"] - arms["PRICE"]).to_numpy()
            print(f"  {label:5s} {hold:3d}m: price {arms['PRICE'].mean():+.4f} (t {tstat(arms['PRICE'].to_numpy()):+.2f}), with flow {arms['FLOW'].mean():+.4f} (t {tstat(arms['FLOW'].to_numpy()):+.2f}), gain {gain.mean():+.4f} (t {tstat(gain):+.2f}) -> {'WORTH ASKING' if tstat(gain) >= 2.5 else 'no'}")


def main(cache):
    data = {}
    for pair in fix_quotes.PAIRS:
        with np.load(Path(cache) / f"flow_{pair}.npz") as f:
            z = {k: f[k] for k in f.files}
        cut = z["minute"] >= int(pd.Timestamp("2023-02-01").timestamp() // 60)
        changed = {k: np.where(cut, v * np.random.default_rng(1).uniform(0.9, 1.1, len(v)), v) if k != "minute" else v for k, v in z.items()}
        for hold in HOLDS:
            data[pair, hold] = grid(pair, z, hold)
            a, b = data[pair, hold][0], grid(pair, changed, hold)[0]
            early = lambda x: x["facts"][x["day"] < "2023-02-01"]
            assert np.array_equal(early(a), early(b)) and len(a["facts"]) > 0
        print(pair, "decisions", {h: len(data[pair, h][0]["move"]) for h in HOLDS}, "facts before a changed future are the same", flush=True)
    print("-- planted: 0.3 pip for every usual unit of flow")
    study({k: v for k, v in data.items() if k[0] == "eur_usd"}, True)
    if "real" in sys.argv:
        print("-- real prices")
        study(data, False)


if __name__ == "__main__":
    {"collect": collect, "run": main}[sys.argv[1]](sys.argv[2])
