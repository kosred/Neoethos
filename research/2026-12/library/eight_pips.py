"""How often does EURUSD go 8 pips one way before 5 the other, and do the trees
of context.py pick the right side? Descriptive only, asked by Ariadne in PR #62.

python3 eight_pips.py <folder with m1_*.npz>
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import context
from library import COST, HOLDS, QUARTER, SLOTS, sessions, tstat

GOAL, STOP = 8, 5
WIN, LOSS, LATE, TIE, GONE, GAP = range(6)  # GONE: no price at the start, GAP: a missing minute before either level


def trades(minute, op, high, low, starts, limit):
    """What happens to a long and to a short opened at each start and closed `limit` minutes later."""
    span = int(limit.max())
    i = np.minimum(np.searchsorted(minute, starts), len(minute) - 1)
    there = minute[i] == starts
    j = np.minimum(i[:, None] + np.arange(span), len(minute) - 1)
    inside = np.arange(span) < limit[:, None]
    whole = inside & np.logical_and.accumulate(minute[j] == starts[:, None] + np.arange(span), axis=1)
    no_result = np.where((whole == inside).all(1), LATE, GAP)

    def first(move, level):
        hit = whole & (np.rint(move * 1e6) >= 100 * level)
        return np.where(hit.any(1), hit.argmax(1), span)

    up, down = high[j] - op[i, None], op[i, None] - low[j]
    both = []
    for good, bad in ((up, down), (down, up)):
        goal, stop = first(good, GOAL), first(bad, STOP)
        end = np.where(goal < stop, WIN, np.where(stop < goal, LOSS, np.where(goal < span, TIE, no_result)))
        both.append(np.where(there, end, GONE))
    return np.array(both, np.int8)


def in_parts(m1, starts, limit):
    limit = np.broadcast_to(limit, starts.shape)
    return np.concatenate([trades(*m1, *part) for part in zip(np.array_split(starts, 60), np.array_split(limit, 60))], 1)


def main():
    z = np.load(Path(sys.argv[1]) / "m1_EURUSD.npz")
    m1 = [z["ms"] // 60_000] + [z[k] for k in ("open", "high", "low")]
    for span in (15, 60, 240):
        long, short = in_parts(m1, m1[0][m1[0] % span == 0], span)
        print(f"{span:3d} minutes, {len(long)} starts: long {np.mean(long == WIN):.2%}, short {np.mean(short == WIN):.2%}, either {np.mean((long == WIN) | (short == WIN)):.2%}")

    _, days, book, price = sessions(sys.argv[1], "EURUSD")
    years = days.astype("datetime64[Y]").astype(int) + 1970
    seven = [int((pd.Timestamp(d) + pd.Timedelta(hours=7)).tz_localize("Europe/London").timestamp() // 60) for d in days]
    starts = (np.array(seven)[:, None] + QUARTER // 60_000 * np.arange(SLOTS)).ravel()
    decided, votes = [], context.spread_votes
    context.spread_votes = lambda now, voters: (decided.append(now.copy()), votes(now, voters))[1]
    left = 15 * np.tile(np.arange(SLOTS, 0, -1), len(days))  # everything closes at 20:00 London
    for a, hold in enumerate(HOLDS):
        decided.clear()
        since = context.by_trees(book, price, years, COST["EURUSD"], a)[1]
        side = np.array([now[a] for now in decided])
        long, short = in_parts(m1, starts[since * SLOTS :], np.minimum(left, 15 * hold)[since * SLOTS :]).reshape(2, *side.shape)
        ours, other = np.where(side > 0, long, short), np.where(side > 0, short, long)
        took = (side != 0) & (ours != GONE)
        share = lambda table, what: np.mean(table[took] == what)
        # A day is one observation, because its trades overlap.
        t = tstat((((ours == WIN) * 1.0 - (other == WIN)) * took).sum(1))
        missed = (side == 0) & (ours != GONE)
        print(
            f"trees {15 * hold:3d}m, {took.sum()} of {side.size} quarters traded: +{GOAL} first {share(ours, WIN):.1%}, -{STOP} first {share(ours, LOSS):.1%}, neither in time {share(ours, LATE):.1%}, same minute {share(ours, TIE):.1%}, missing minute {share(ours, GAP):.1%}\n"
            f"    the opposite trade would have won {share(other, WIN):.1%} (difference by day t {t:+.2f}). Stayed out: one side won {np.mean(((long == WIN) | (short == WIN))[missed]):.1%}"
        )


if __name__ == "__main__":
    main()
