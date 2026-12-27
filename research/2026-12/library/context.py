"""Rules chosen by the present state of the market (PREREG_context.md).

python3 context.py <folder with m1_*.npz of cache.py> [pair ...]
"""
import sys
import lightgbm as lgb
import numpy as np
from library import COST, HOLDS, SLOTS, TLIMIT, TRADES, report, sessions, tstat

MEMORIES = (10, 40, None)
WARM = 520


def states(names, book):
    """One of 36 states for every bar: volatility, part of the day, day so far."""
    has = lambda key: book[:, :, names.index(key)]
    calm = np.where(has("calm_0"), 0, np.where(has("calm_2"), 2, 1))
    clock = np.select([has("hour7") | has("hour8") | has("hour9"), has("hour10") | has("hour11") | has("hour12"), has("hour13") | has("hour14") | has("hour15")], [0, 1, 2], 3)
    today = np.where(has("today_up"), 1, np.where(has("today_down"), 2, 0))
    return calm * 12 + clock * 3 + today


def tally(facts, moves):
    """Trades and gross pips of every pair of facts on the given bars."""
    f = facts.astype(np.float32)
    return f.T @ f, np.stack([f.T @ (f * m[:, None]) for m in moves])


def moves_of(price):
    slots = np.arange(SLOTS)
    return np.stack([price[:, np.minimum(slots + h, SLOTS)] - price[:, :SLOTS] for h in HOLDS], 1).astype(np.float32)


def spread_votes(now, voters):
    """Votes stay for as long as each rule holds. Mean of what is open."""
    ups, downs = np.zeros(SLOTS), np.zeros(SLOTS)
    for a, hold in enumerate(HOLDS):
        for back in range(hold):
            ups[back:] += now[a][: SLOTS - back]
            downs[back:] += voters[a][: SLOTS - back]
    return np.divide(ups, downs, out=np.zeros(SLOTS), where=downs > 0.5)


def by_state(book, price, key, cost, memory):
    """Positions when every rule is judged on the past days that had this state."""
    days, _, facts = book.shape
    moves = moves_of(price)
    upper = np.triu(np.ones((facts, facts), bool))
    zero = lambda *shape: np.zeros((*shape, facts, facts))
    past, seen = {}, {}
    out, awake = np.zeros((days, SLOTS)), 0
    for d in range(days):
        now, voters = np.zeros((len(HOLDS), SLOTS)), np.zeros((len(HOLDS), SLOTS))
        todays = np.unique(key[d])
        for s in todays:
            at = np.nonzero(key[d] == s)[0]
            if s in past and len(seen[s]) >= 10:
                p, m = past[s], len(seen[s])
                enough = upper & (p["n"] >= TRADES)
                for a in range(len(HOLDS)):
                    on = zero()
                    for side in (1, -1):
                        mean = (side * p["g"][a] - cost * p["n"]) / m
                        square = (p["gg"][a] - 2 * side * cost * p["gn"][a] + cost**2 * p["nn"]) / m
                        error = np.sqrt(np.maximum(square - mean**2, 1e-9) / (m - 1))
                        on[enough & (mean > TLIMIT * error)] = side
                    if on.any():
                        f = book[d, at].astype(np.float32)
                        now[a, at] = ((f @ on) * f).sum(1)
                        voters[a, at] = ((f @ np.abs(on)) * f).sum(1)
                        awake += np.count_nonzero(on) / len(todays)
        out[d] = spread_votes(now, voters)
        # Learn from the day only after it is over.
        for s in todays:
            if s not in past:
                past[s] = {"n": zero(), "nn": zero(), "g": zero(len(HOLDS)), "gg": zero(len(HOLDS)), "gn": zero(len(HOLDS))}
                seen[s] = []
            changes = [(1, d)]
            seen[s].append(d)
            if memory and len(seen[s]) > memory:
                changes.append((-1, seen[s].pop(0)))
            for sign, e in changes:
                at = np.nonzero(key[e] == s)[0]
                n, g = tally(book[e, at], moves[e][:, at])
                n, g, p = n.astype(float), g.astype(float), past[s]
                p["n"] += sign * n
                p["nn"] += sign * n * n
                p["g"] += sign * g
                p["gg"] += sign * g * g
                p["gn"] += sign * g * n
    return out, awake / days


def by_trees(book, price, years, cost, a):
    """Positions from trees trained on all earlier years, for one holding time."""
    moves = moves_of(price)[:, a]
    guess = np.full(moves.shape, np.nan)
    first = years[0] + (2 if years[0] == 2012 else 3)
    for year in range(first, years[-1] + 1):
        old, new = years < year, years == year
        data = lgb.Dataset(book[old].reshape(-1, book.shape[2]).astype(np.uint8), moves[old].ravel())
        settings = {"objective": "l2", "num_leaves": 15, "learning_rate": 0.03, "min_data_in_leaf": 500, "verbose": -1, "seed": 1, "num_threads": 2, "deterministic": True}
        model = lgb.train(settings, data, 200)
        guess[new] = model.predict(book[new].reshape(-1, book.shape[2]).astype(np.uint8)).reshape(-1, SLOTS)
    known = ~np.isnan(guess[:, 0])
    side = np.where(np.abs(guess) > cost, np.sign(guess), 0.0)
    out = np.zeros(guess.shape)
    empty = np.zeros((len(HOLDS), SLOTS))
    for d in np.nonzero(known)[0]:
        now, voters = empty.copy(), empty.copy()
        now[a], voters[a] = side[d], np.abs(side[d])
        out[d] = spread_votes(now, voters)
    return out, int(np.argmax(known)), np.corrcoef(guess[known].ravel(), moves[known].ravel())[0, 1]


def verdict(net):
    half = len(net) // 2
    return "PASS" if tstat(net) >= 3.1 and net[:half].mean() > 0 and net[half:].mean() > 0 else "FAIL"


def study(pair, names, days, book, price):
    cost, years = COST[pair], days.astype("datetime64[Y]").astype(int) + 1970
    key = states(names, book)
    for memory in MEMORIES:
        position, awake = by_state(book, price, key, cost, memory)
        _, net = report(f"{pair} STATE {memory or 'all'}", position, price, cost, WARM)
        print(f"{'':22s} {awake:.0f} rules ready in the state of the moment -> {verdict(net)}", flush=True)
    for a, hold in enumerate(HOLDS):
        position, since, link = by_trees(book, price, years, cost, a)
        _, net = report(f"{pair} TREES {hold * 15}m", position, price, cost, since)
        print(f"{'':22s} correlation of guess and move {link:+.4f} -> {verdict(net)}", flush=True)


def planted(names, book, price, pips=3.0):
    """One rule moves the next bar its way, but only while volatility is high."""
    fires = book[:, :, names.index("move4_0")] & book[:, :, names.index("place32_0")] & book[:, :, names.index("calm_2")]
    price = price.copy()
    price[:, 1:] += np.cumsum(fires * pips, 1)
    return price


def main():
    for pair in sys.argv[2:] or list(COST):
        names, days, book, price = sessions(sys.argv[1], pair)
        print(f"== {pair}: {len(days)} days {days[0]} to {days[-1]}", flush=True)
        if pair == "EURUSD":
            cut, short = 700, 900
            other = price.copy()
            other[cut:] += np.random.default_rng(5).normal(0, 9, other[cut:].shape).cumsum(1)
            key = states(names, book)[:short]
            old, new = (by_state(book[:short], p[:short], key, COST[pair], 40)[0] for p in (price, other))
            print("STATE: no position up to the change moves:", np.array_equal(old[: cut + 1], new[: cut + 1]), "later ones do:", not np.array_equal(old, new))
            print("-- planted signal")
            study(pair, names, days, book, planted(names, book, price))
            print("-- real prices")
        study(pair, names, days, book, price)


if __name__ == "__main__":
    main()
