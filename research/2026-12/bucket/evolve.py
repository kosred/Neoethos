"""Take the 20 strategies that did well after they were picked, give each one more indicator and its own stop and target. See PREREG_evolve.md.

python3 evolve.py run <usual spread> <data dir> <m1 npz> <out.csv>     month by month, only with what was known before the month
python3 evolve.py report <pair=out.csv> ...
python3 evolve.py test"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "topdown"))
from bucket import MONTHS_BACK, conditions, popcount
from evaluate import by_week
from states import trend

BACK, BEST, RECORD, CHILD, CHILD_LATER = 12, 20, 40, 60, 20  # months of parents, how many go on, and the least decided moments of each count
STOPS, GOALS = (0.50, 0.75, 0.90), (0.75, 0.90)
PLAIN = (1, 1)  # 75% and 90% of the lines, what the parents use
VALUE = {"up": 1, "sideways": 0, "down": -1}


def exits(data, m1, spread):
    """Net pips and the stop for every moment, side and pair of stop and target, and the minute at which the trade ends."""
    from topdown import follow
    data = Path(data)
    z, m, cache = np.load(data / "labels.npz"), np.load(m1), data / "exits.npz"
    if cache.exists():
        return np.load(cache)
    now, levels = np.load(data / "now.npy", mmap_mode="r"), [int(x) for x in (data / "levels.txt").read_text().split()]
    ms, k = np.unique(m["ms"], return_index=True)
    O, H, L, C = (m[n][k] for n in ("open", "high", "low", "close"))
    at, shares = z["at"], sorted(set(STOPS + GOALS))
    fee = z["fee"] if "fee" in z else np.full(len(at), 0.65)
    end = pd.to_datetime(at, unit="ms", utc=True).tz_convert("Europe/London")
    end = (end.normalize() + pd.Timedelta(hours=21)).as_unit("ms").asi8  # no clock changes between 07:00 and 21:00
    net, stop, until = (np.full((len(STOPS), len(GOALS), 2, len(at)), np.nan) for _ in range(3))
    for a in range(0, len(at), 2000):
        block = np.array(now[:, a : a + 2000])[levels]
        for q, x in enumerate(block.T):
            r = a + q
            if not z["ok"][r]:
                continue
            x = x[np.isfinite(x)]
            up, down = -x[x < 0], x[x > 0]
            if min(len(up), len(down)) < 20:
                continue
            up, down = (dict(zip(shares, np.maximum(np.quantile(y, shares), 5.0))) for y in (up, down))
            i = np.searchsorted(ms, at[r])
            for s, share in enumerate(STOPS):
                for g, goal in enumerate(GOALS):
                    for way, (behind, ahead) in enumerate(((down, up), (up, down))):
                        pips, last = follow(ms, O, H, L, C, i, end[r], 1 - 2 * way, behind[share] * 1e-4, ahead[goal] * 1e-4)
                        net[s, g, way, r], stop[s, g, way, r], until[s, g, way, r] = pips - spread - fee[r], behind[share], ms[min(last, len(ms) - 1)]
    np.savez(cache, net=net, stop=stop, until=until)
    return np.load(cache)


@njit
def children(row, decided, hit, later, bits, live, p):
    """z of the strategy joined with each condition, -9 where too few moments are left."""
    out = np.full(len(live), -9.0)
    for q in range(len(live)):
        n = h = f = 0
        for w in range(len(row)):
            x = row[w] & bits[live[q], w] & decided[w]
            if x:
                n += popcount_word(x)
                h += popcount_word(x & hit[w])
                f += popcount_word(x & later[w])
        if n >= CHILD and f >= CHILD_LATER:
            out[q] = (h - p * n) / np.sqrt(n * p * (1 - p))
    return out


@njit
def popcount_word(v):
    n = 0
    while v:
        v &= v - np.uint64(1)
        n += 1
    return n


def packed(mask, words):
    out = np.zeros(words * 64, np.uint8)
    out[: len(mask)] = mask
    return np.packbits(out, bitorder="little").view(np.uint64)


def parents(run):
    """Every strategy of one month's bucket for the first of +-1 unit: (situation, side, conditions)."""
    for key in run.files:
        if "_dir10_" in key and "_members" in key:
            head, _, state = key.partition("_members")
            for m in run[key]:
                yield state.lstrip("_"), int(head.rsplit("_", 1)[1]), tuple(sorted(set(m.tolist())))


def run(spread, data, m1, out):
    data = Path(data)
    z, pay = np.load(data / "labels.npz"), exits(data, m1, float(spread))
    now, rise, y = np.load(data / "now.npy"), np.load(data / "rise.npy"), z["y10"]
    files = sorted((data / "months").glob("20*.npz"))
    names, runs = [np.datetime64(f.stem) for f in files], [np.load(f) for f in files]
    picked = [list(parents(r)) for r in runs]
    month = z["at"].astype("datetime64[ms]").astype("datetime64[M]")
    situation = trend(z["last"], z["unit"]) if "unit" in z else np.zeros(len(y))
    net, stop, until, table = pay["net"], pay["stop"], pay["until"], []
    for m in range(BACK, len(runs)):
        a, b, end = (int(np.searchsorted(month, names[m] + np.timedelta64(k, "M"))) for k in (-MONTHS_BACK, 0, 1))
        words = -(-(b - a) // 64)
        bits, coming, count = conditions(now, rise, np.arange(b - a), words, a, b, end)
        live = np.flatnonzero(count)
        decided = {s: packed((np.abs(y[a:b]) == 1) & (True if s == "" else situation[a:b] == VALUE[s]), words) for s in ("", *VALUE)}
        hit = {side: packed(y[a:b] == side, words) for side in (1, -1)}
        since, usual, seen, ranked = {}, {}, set(), []
        for k in range(m - BACK, m):
            fresh = np.zeros(b - a, bool)
            fresh[int(np.searchsorted(month, names[k])) - a :] = True
            since[k] = packed(fresh, words)
            for who in picked[k]:
                if who in seen:
                    continue
                seen.add(who)
                state, side, members = who
                d = decided[state]
                if (state, side) not in usual:
                    usual[state, side] = popcount(d & hit[side]) / popcount(d)
                row = np.bitwise_and.reduce(bits[list(members)], axis=0) & d
                n, p = popcount(row & since[k]), usual[state, side]
                if n >= RECORD:
                    ranked.append(((popcount(row & since[k] & hit[side]) - p * n) / np.sqrt(n * p * (1 - p)), k, who, row, p))
        ranked.sort(key=lambda x: (-x[0], x[2]))
        for record, k, (state, side, members), row, p in ranked[:BEST]:
            mine = (popcount(row & hit[side]) - p * popcount(row)) / np.sqrt(popcount(row) * p * (1 - p))
            score = children(row, decided[state], hit[side], since[k], bits, live, p)
            score[np.isin(live, members)] = -9
            best = int(np.argmax(score))
            grown = [members + (int(live[best]),)] if score[best] > mine else [members]
            way = 0 if side > 0 else 1
            for kind, conds in (("as it was", members), ("evolved", grown[0])):
                where = np.unpackbits(np.bitwise_and.reduce(bits[list(conds)], axis=0).view(np.uint8), bitorder="little")[: b - a].astype(bool)
                if state:
                    where &= situation[a:b] == VALUE[state]
                exit_ = PLAIN
                if kind == "evolved":
                    gain = np.nanmean((net / stop)[:, :, way, a:b][:, :, where], axis=2)
                    exit_ = np.unravel_index(int(np.nanargmax(gain)), gain.shape)
                clear = where & (np.abs(y[a:b]) == 1)
                past = (y[a:b][clear] == side).mean(), np.nanmean(net[exit_[0], exit_[1], way, a:b][where])  # what a backtest would show
                on = np.all([coming[c] for c in conds], axis=0) & (True if not state else situation[b:end] == VALUE[state])
                for r in np.flatnonzero(on) + b:
                    table.append((kind, z["at"][r], side, round(record, 2), round(mine if kind == "as it was" else max(score[best], mine), 2), len(conds), STOPS[exit_[0]], GOALS[exit_[1]],
                                  net[exit_[0], exit_[1], way, r], stop[exit_[0], exit_[1], way, r], until[exit_[0], exit_[1], way, r], y[r], round(past[0], 4), round(past[1], 3)))
        print(names[m], f"{len(ranked)} with a record, best {ranked[0][0]:.1f}, the 20th {ranked[min(BEST, len(ranked)) - 1][0]:.1f}" if ranked else "none", flush=True)
    pd.DataFrame(table, columns=["kind", "at", "side", "record", "z", "conditions", "stop_share", "goal_share", "net", "stop", "until", "first", "past_right", "past_net"]).to_csv(out, index=False, lineterminator="\n")


def account(t):
    """One position at a time. When several speak at once the majority decides, and its strategy with the best record gives stop and target."""
    free, out = 0, []
    for at, g in t[np.isfinite(t["net"])].groupby("at"):
        side = np.sign(g["side"].sum())
        if at < free or side == 0:
            continue
        r = g[g["side"] == side].sort_values(["record", "z"], ascending=False).iloc[0]
        free = r["until"]
        out.append((at, side, r["net"], r["stop"], r["first"]))
    return pd.DataFrame(out, columns=["at", "side", "net", "stop", "first"])


def report(*sources):
    pooled = {}
    for pair, source in (s.split("=") for s in sources):
        t = pd.read_csv(source)
        for kind, g in t.groupby("kind"):
            q = g["first"].abs() == 1
            print(f"{pair} {kind}, every time a strategy spoke ({len(g):,}): in the 36 months before right {g['past_right'].mean():.1%}, {g['past_net'].mean():+.2f} pips after costs; "
                  f"in the next month right {(g['side'] == g['first'])[q].mean():.1%}, {g['net'].mean():+.2f} pips")
        for kind in ("as it was", "evolved"):
            pooled.setdefault(kind, []).append(account(t[t["kind"] == kind]))
            show(f"{pair} {kind}", pooled[kind][-1])
    for kind, parts in pooled.items():
        m, t = show(f"ALL {kind}", pd.concat(parts))
        if kind == "evolved":
            print(f"   -> {'PAYS' if m > 0 and t >= 2 else 'NOT PROVEN' if m > 0 else 'DOES NOT PAY'}")


def show(name, a):
    week, r, clear = ((a["at"] // 86_400_000 + 3) // 7).to_numpy(), (a["net"] / a["stop"]).to_numpy(), (a["first"].abs() == 1).to_numpy()
    m, t = by_week(r, week)
    right, s = by_week((a["side"] == a["first"]).to_numpy()[clear] - 0.5, week[clear])
    months = pd.Series(r).groupby(pd.to_datetime(a["at"].to_numpy(), unit="ms").to_period("M")).sum()
    print(f"{name}: {len(a):,} trades, right side {50 + 100 * right:.1f}% (t {s:+.1f}), won {(a['net'] > 0).mean():.1%}, average win {a['net'][a['net'] > 0].mean():+.1f} loss {a['net'][a['net'] <= 0].mean():+.1f}, stop "
          f"{a['stop'].median():.0f}, after costs {a['net'].mean():+.2f} pips, {m:+.3f} of the risk (t {t:+.1f}), months up {(months > 0).mean():.0%}")
    return m, t


def test():
    rng = np.random.default_rng(4)
    n, words = 6400, 100
    y = rng.choice([-1, 1], n)
    masks = rng.random((500, n)) < 0.3
    masks[77] = np.where(y == 1, rng.random(n) < 0.5, rng.random(n) < 0.2)  # this one helps
    bits = np.stack([packed(m, words) for m in masks])
    row, everything = packed(rng.random(n) < 0.2, words), packed(np.ones(n, bool), words)
    score = children(row, everything, packed(y == 1, words), everything, bits, np.arange(500), 0.5)
    assert score.argmax() == 77
    k = 5
    on = np.unpackbits((row & bits[k]).view(np.uint8), bitorder="little")[:n].astype(bool)
    assert np.isclose(score[k], ((y[on] == 1).sum() - 0.5 * on.sum()) / np.sqrt(on.sum() * 0.25))
    t = pd.DataFrame({"at": [0, 0, 0, 5, 9], "side": [1, 1, -1, -1, -1], "record": [1.0, 2, 3, 1, 1], "z": 0.0, "net": [1.0, 2, 3, 4, 5], "stop": 10.0, "until": [6, 7, 9, 8, 9], "first": 1})
    assert account(t)[["at", "net"]].to_numpy().tolist() == [[0, 2.0], [9, 5.0]]
    print("the added condition, its score, one position and the majority: as they should be")


if __name__ == "__main__":
    {"run": run, "report": report, "test": test}[sys.argv[1]](*sys.argv[2:])
