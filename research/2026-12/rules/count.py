"""Every IF rule of twelve facts, counted by filtering the starts one rule at a time. Frozen in PR #62, review 6524783364.
A second opinion on Ariadne's rule_counts.py, which sums a table instead. Direction only: no costs, exits or fitting.

python3 count.py test [her hist85 folder]             invented prices only, also against her counter
python3 count.py run <m1 file ending in 2019> <out>   one feed, once

Facts, each up, down or flat, from closes that ended a minute before the start. For 5, 15, 30 and 60 minutes: the last
close against their average (1-4), and the distance walked in the later half against the earlier one (5-8). The last close
against the middle of the 00:00-07:00 London range (9), outside that range (10), against 20:00 of the weekday before (11) and
against four hours earlier (12). A mirrored price turns 1-4 and 9-12 round and leaves 5-8 alone, so a rule and its mirror count
as one: "with" is up after the rule and down after its mirror. A rule that is its own mirror has no side and is counted once.
A flat or missing fact fits only the rules that do not ask about it.
"""
import ctypes
import subprocess
import sys
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE / "precursors"), str(HERE / "common")]
import precursors as P
from invented import rough

WINDOWS, SLOTS, FACTS, RULES = (5, 15, 30, 60), 48, 12, 3**12
ODD = np.array([True] * 4 + [False] * 4 + [True] * 4)
LEAST, DEPTH = 400, 3
NIGHT = 378  # bars the seven hours need: a minute without a quote has no bar, and says nothing about the range
COUNTS = ("up", "down", "neither", "with", "against", "quiet", "days")
KERNEL = """
#include <stdint.h>
/* One 64-bit word a day, one bit a start. `a` holds the days of a rule, `b` those of its mirror. */
static long W; static int DEEP; static const uint64_t *F; static const uint8_t *ODD;
static const uint64_t *U, *D, *N; static int32_t *OUT;
static void leaf(long id, const uint64_t *a, const uint64_t *b) {
    long c[7] = {0};
    for (long w = 0; w < W; w++) {
        long au = __builtin_popcountll(a[w] & U[w]), ad = __builtin_popcountll(a[w] & D[w]), an = __builtin_popcountll(a[w] & N[w]);
        c[0] += au; c[1] += ad; c[2] += an;
        c[3] += au + __builtin_popcountll(b[w] & D[w]);
        c[4] += ad + __builtin_popcountll(b[w] & U[w]);
        c[5] += an + __builtin_popcountll(b[w] & N[w]);
        c[6] += ((a[w] | b[w]) & (U[w] | D[w] | N[w])) != 0;
    }
    for (int k = 0; k < 7; k++) OUT[7 * id + k] = c[k];
}
static void walk(int j, int depth, long id, long p, const uint64_t *a, const uint64_t *b) {
    if (j == 12) { leaf(id, a, b); return; }
    walk(j + 1, depth, id, 3 * p, a, b);
    if (depth == DEEP) return;
    uint64_t x[W], y[W];
    for (int s = 0; s < 2; s++) {
        const uint64_t *f = F + (2 * j + s) * W, *g = F + (2 * j + (ODD[j] ? 1 - s : s)) * W;
        for (long w = 0; w < W; w++) { x[w] = a[w] & f[w]; y[w] = b[w] & g[w]; }
        walk(j + 1, depth + 1, id + (s + 1) * p, 3 * p, x, y);
    }
}
void count(long words, int deepest, const uint64_t *facts, const uint8_t *odd, const uint64_t *u, const uint64_t *d, const uint64_t *n, int32_t *out) {
    W = words; DEEP = deepest; F = facts; ODD = odd; U = u; D = d; N = n; OUT = out;
    uint64_t all[W]; for (long w = 0; w < W; w++) all[w] = ~0ULL;
    walk(0, 0, 0, 1, all, all);
}
"""


def kernel():
    folder = Path(tempfile.mkdtemp())
    (folder / "count.c").write_text(KERNEL)
    subprocess.run(["gcc", "-O3", "-march=native", "-shared", "-fPIC", "-o", str(folder / "count.so"), str(folder / "count.c")], check=True)
    f = ctypes.CDLL(str(folder / "count.so")).count

    def count(facts, up, down, neither, deepest=FACTS):
        """Rows by rule number: fact j asked to be up adds 3**j, down 2 * 3**j. Rules deeper than `deepest` stay at -1."""
        out = np.full((RULES, len(COUNTS)), -1, np.int32)
        c = lambda x: np.ascontiguousarray(x).ctypes.data_as(ctypes.c_void_p)
        odd = ODD.astype(np.uint8)
        f(ctypes.c_long(facts.shape[2]), ctypes.c_int(deepest), c(facts), c(odd), c(up), c(down), c(neither), c(out))
        return out

    return count


def grid():
    """Starts at 07:15 to 19:00 London on every weekday of 2012 to 2019, and the midnight before each."""
    days = pd.date_range("2012-01-02", "2019-12-31", freq="B")
    night = np.array([int(d.tz_localize("Europe/London").timestamp() // 60) for d in days])
    return days, night, night[:, None] + 435 + 15 * np.arange(SLOTS)


def signs(rows):
    """Days, starts, facts as +1, -1 and 0, and which facts have no complete history. Prices in whole tenths of a pip."""
    days, night, t = grid()
    before = np.array([int((d - pd.offsets.BDay(1) + pd.Timedelta(minutes=19 * 60 + 59)).tz_localize("Europe/London").timestamp() // 60) for d in days])
    base = before[0] - 1440
    near = rows[rows[:, 0] >= base]
    size = int(max(near[-1, 0], t[-1, -1])) - base + 1
    high, low, close = [np.full(size, np.nan) for _ in range(3)]
    for target, column in ((high, 2), (low, 3), (close, 4)):
        target[near[:, 0] - base] = near[:, column]
    # A minute without a bar is a nan, and every sum that touches it is one too.
    past = close[(t - base)[:, :, None] + np.arange(-62, -1)]
    last = past[:, :, -1]
    step = np.abs(np.diff(past, axis=2))
    out = [w * last - past[:, :, -w:].sum(2) for w in WINDOWS]
    out += [step[:, :, -(w // 2) :].sum(2) - step[:, :, -w : -w + w // 2].sum(2) + 0 * step[:, :, -w:].sum(2) for w in WINDOWS]
    asia = (night - base)[:, None] + np.arange(420)
    there = np.isfinite(high[asia]).sum(1) >= NIGHT
    top, bottom = [np.where(there, f(np.where(np.isfinite(x[asia]), x[asia], -s * np.inf), axis=1), np.nan)[:, None] for f, x, s in ((np.max, high, 1), (np.min, low, -1))]
    out += [2 * last - top - bottom, np.maximum(last - top, 0) + np.minimum(last - bottom, 0)]
    out += [last - close[before - base][:, None], last - close[t - 242 - base]]
    out = np.stack(out, 2)
    return days, t, np.sign(np.nan_to_num(out)).astype(np.int8), np.isnan(out)


def labels(rows, t):
    """+1 when 8 pips up come before 5 down within the hour, -1 for the mirror, 0 for neither. 9 without a price at the start."""
    price = [rows[:, k] / 1e5 for k in range(1, 5)]
    sides = [P.outcomes(rows[:, 0], price[0], price, t.ravel(), t.ravel() + P.HOLD, s) for s in (1, -1)]
    assert not any((x[1] == P.OPEN).any() for x in sides), "a trade never closed"
    y = np.where(sides[0][1] == P.WIN, 1, np.where(sides[1][1] == P.WIN, -1, 0))
    return np.where(sides[0][1] == P.NONE, 9, y).reshape(t.shape), (sides[0][3] | sides[1][3]).reshape(t.shape), (sides[0][2] | sides[1][2]).reshape(t.shape)


def pack(x):
    """A word a day from a table of days by starts, with empty days up to a whole number of weeks."""
    words = (x.astype(np.uint64) << np.arange(SLOTS, dtype=np.uint64)).sum(1, dtype=np.uint64)
    return np.r_[words, np.zeros(-len(words) % 5, np.uint64)]


def shape():
    """Facts asked by each rule, and the number of its mirror."""
    digit = np.arange(RULES)[:, None] // 3 ** np.arange(FACTS) % 3
    turned = np.where(ODD & (digit > 0), 3 - digit, digit)
    return (digit > 0).sum(1), turned @ 3 ** np.arange(FACTS), digit


def best(out, pairs, least=LEAST):
    """Largest distance from one half, and largest z, over pairs with enough moves."""
    a, b = out[pairs, 3].astype(float), out[pairs, 4]
    enough = a + b >= least
    return (np.abs(a - b) / (a + b) / 2)[enough].max(initial=0), (np.abs(a - b) / np.sqrt(np.maximum(a + b, 1)))[enough].max(initial=0)


def say(rule, digit):
    names = [f"avg{w}" for w in WINDOWS] + [f"late{w}" for w in WINDOWS] + ["night-mid", "night-out", "yesterday", "4h"]
    return " ".join(f"{names[j]}{'+' if d == 1 else '-'}" for j, d in enumerate(digit[rule]) if d)


def run(rows, out=None):
    count = kernel()
    days, t, x, missing = signs(rows)
    y, gap, tie = labels(rows, t)
    print(f"{y.size} starts, {np.sum(y == 9)} without a price, {np.sum(gap & (y != 9))} closed over a gap, {np.sum(tie)} hit both in one minute")
    print("  missing facts %", (100 * missing[y != 9].mean(0)).round(1), "\n  flat facts %", (100 * ((x == 0) & ~missing)[y != 9].mean(0)).round(1))
    facts = np.stack([pack(x[:, :, j] == s) for j in range(FACTS) for s in (1, -1)]).reshape(FACTS, 2, -1)
    side = [pack(y == s) for s in (1, -1, 0)]
    depth, mirror, digit = shape()
    pairs = np.flatnonzero((depth > 0) & (depth <= DEPTH) & (np.arange(RULES) < mirror))
    table = count(facts, *side)
    own = mirror == np.arange(RULES)
    table[own, 3:6] = table[own, :3]
    print("  up, down, neither", table[0, :3], f"moves {table[0, :2].sum() / table[0, :3].sum():.1%}")
    seen = best(table, pairs)
    luck = np.array([best(count(facts, *[np.roll(s, 5 * k) for s in side], DEPTH), pairs) for k in range(8, 411)])
    for name, value, by_luck in zip(("share", "z"), seen, luck.T):
        print(f"  best {name}: {value + (name == 'share') / 2:.3f}, by luck up to {np.quantile(by_luck, .975) + (name == 'share') / 2:.3f} in 97.5% of {len(luck)} shifts, p {(1 + np.sum(by_luck >= value)) / (1 + len(luck)):.3f}")
    a, b = table[pairs, 3].astype(float), table[pairs, 4]
    share, z = np.maximum(a, b) / np.maximum(a + b, 1), np.abs(a - b) / np.sqrt(np.maximum(a + b, 1))
    enough = a + b >= LEAST
    print(f"  {enough.sum()} of {len(pairs)} pairs with {LEAST} moves")
    for name, rank in (("share", share), ("z", z)):
        print(f"  largest {name}:")
        for i in np.argsort(-np.where(enough, rank, 0))[:10]:
            r = pairs[i] if a[i] >= b[i] else mirror[pairs[i]]
            print(f"    IF {say(r, digit):36s} THEN up {share[i]:.1%}, z {z[i]:.2f}, {int(a[i] + b[i])} moves, {table[r, 6]} days, a move in {(a[i] + b[i]) / table[r, 3:6].sum():.0%} of starts")
    if out:
        main = np.flatnonzero((depth > 0) & (depth <= DEPTH) & (np.arange(RULES) <= mirror))
        frame = pd.DataFrame(table[main], columns=COUNTS, index=pd.Index(main, name="id")).assign(mirror=mirror[main], rule=[say(r, digit) for r in main])
        moves = (frame["with"] + frame["against"]).clip(lower=1)
        for k, name, value in ((0, "p_share", (frame["with"] / moves - 0.5).abs()), (1, "p_z", (frame["with"] - frame["against"]).abs() / np.sqrt(moves))):
            p = (1 + (luck[:, k] >= value.to_numpy()[:, None]).sum(1)) / (1 + len(luck))
            frame[name] = np.where(own[main] | (moves < LEAST), np.nan, p.round(4))
        for year in range(2012, 2020):
            part = np.r_[days.year == year, np.zeros(-len(days) % 5, bool)]
            part = count(facts, *[s * part for s in side], DEPTH)[main]
            for k, name in ((3, "with"), (4, "against"), (5, "quiet")):
                frame[f"{name}_{year}"] = np.where(own[main], part[:, k - 3], part[:, k])
        assert all((frame.filter(regex=f"^{name}_2").sum(axis=1) == frame[name]).all() for name in ("with", "against", "quiet"))
        frame.to_csv(f"{out}.csv")
        np.savez_compressed(f"{out}.npz", table=table, x=x, missing=missing, y=y, gap=gap, tie=tie, luck=luck)
    return days, t, x, missing, y, table


def test():
    rows = rough(31)
    days, t, x, missing = signs(rows)
    y, _, _ = labels(rows, t)
    # The facts again, one start at a time from a dictionary of bars.
    bars, rng = {int(r[0]): r[1:].tolist() for r in rows}, np.random.default_rng(5)
    sign = lambda v: (v > 0) - (v < 0)
    for d, s in zip(rng.integers(0, len(days), 4000), rng.integers(0, SLOTS, 4000)):
        at, day = int(t[d, s]), days[d]
        c = lambda k: bars[at - k][3]
        week = pd.offsets.BDay(1)
        midnight = int(day.tz_localize("Europe/London").timestamp()) // 60
        assert at == midnight + 435 + 15 * s
        old = int((day - week + pd.Timedelta(hours=19, minutes=59)).tz_localize("Europe/London").timestamp()) // 60

        def night():
            asia = [bars[midnight + k] for k in range(420) if midnight + k in bars]
            if len(asia) < NIGHT:
                raise KeyError
            return max(b[1] for b in asia), min(b[2] for b in asia)

        def late(w):
            walk = [abs(c(k) - c(k + 1)) for k in range(2, 2 + w)]  # newest first
            return sum(walk[: w // 2]) - sum(walk[w - w // 2 :])

        asked = [lambda w=w: w * c(2) - sum(c(k) for k in range(2, 2 + w)) for w in WINDOWS] + [lambda w=w: late(w) for w in WINDOWS]
        asked += [lambda: 2 * c(2) - sum(night()), lambda: (c(2) > night()[0]) - (c(2) < night()[1]), lambda: c(2) - bars[old][3], lambda: c(2) - c(242)]
        for j, f in enumerate(asked):
            try:
                value, gone = sign(f()), False
            except KeyError:
                value, gone = 0, True
            assert (x[d, s, j], missing[d, s, j]) == (value, gone), (day, s, j)
    # A mirrored market gives mirrored facts and labels.
    turned = rows.copy()
    turned[:, 1:] = 250000 - rows[:, [1, 3, 2, 4]]
    _, _, x2, _ = signs(turned)
    y2, _, _ = labels(turned, t)
    assert np.array_equal(x2, np.where(ODD, -x, x)) and np.array_equal(np.where(y == 9, 9, -y), y2)
    # Nothing from the last minute before the start, or later, may matter.
    d, s = 1200, 0
    other = rows.copy()
    other[other[:, 0] >= t[d, s] - 1, 1:] += 500
    assert np.array_equal(signs(other)[2][d, s], x[d, s])
    # Every rule of up to two facts, by filtering plain tables.
    depth, mirror, digit = shape()
    assert [np.sum((depth > 0) & (depth <= DEPTH) & k) for k in (np.arange(RULES) < mirror, np.arange(RULES) == mirror)] == [992, 64]
    print("facts by hand, mirror, later prices: as they should be")
    _, _, x, _, y, table = run(rows, Path(tempfile.mkdtemp()) / "invented")
    ok = y != 9
    for r in np.flatnonzero(depth <= 2):
        a, b = [np.logical_and.reduce([ok] + [x[:, :, j] == (1 if v == 1 else -1) for j, v in enumerate(digit[k]) if v]) for k in (r, mirror[r])]
        raw = [np.sum(a & (y == v)) for v in (1, -1, 0)]
        other = [0, 0, 0] if r == mirror[r] else [np.sum(b & (y == v)) for v in (-1, 1, 0)]
        assert table[r].tolist() == raw + [u + v for u, v in zip(raw, other)] + [np.sum((a | b).any(1))]
    if len(sys.argv) > 2:
        sys.path.insert(0, sys.argv[2])
        import rule_counts as A

        code, label = A.encode(x[ok]), y[ok]
        hers = A.counts(code, label)
        twin = A.family()[1]
        same = [np.array_equal(np.array(hers), table[:, :3].T), np.array_equal(twin, mirror), np.array_equal(np.array(A.pools(hers, twin)), table[:, 3:6].T)]
        same.append(np.array_equal(A.days(code, np.repeat(np.arange(len(days)), SLOTS).reshape(y.shape)[ok], twin)[1], table[:, 6]))
        print("against Ariadne's counter, all 531,441 rows: raw, mirrors, pooled, days", same)
        assert all(same)


if __name__ == "__main__":
    if sys.argv[1] == "test":
        test()
    else:
        z = np.load(sys.argv[2])
        rows = np.column_stack([z["ms"] // 60_000] + [np.rint(z[k] * 1e5).astype(np.int64) for k in ("open", "high", "low", "close")])
        assert rows[-1, 0] < int(np.datetime64("2020-01-01", "m").astype(int)), "this file goes past 2019"
        run(rows, sys.argv[3])
