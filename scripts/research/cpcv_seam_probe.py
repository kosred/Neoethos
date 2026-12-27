"""Paired synthetic CPCV diagnostics for PR #62 at f0469524. Python 3.10+.

No inputs or engine imports. Fixed signals, unit lot, no barriers, sizing,
feature rebuild or selection. At 1M starting equity DD cannot bind here:
even all 960 steps at 5 pips, one fee per row and all carry cost < 7%.
Realised P&L only. Internal cuts close on the last included close and drop
pending signals. The final unliquidated position is ignored in ALL arms to
isolate internal cuts. This convention is a sensitivity, not a new gate.
"""
from itertools import accumulate, combinations
from random import Random

N, WIDTH = 960, 120
# H1 open labels, Wed 2019-01-02 22 UTC onwards, omit Fri 22 to Sun 22.
TIME = [i + 48 * ((i + 72) // WIDTH) for i in range(N)]
WEEK = [(70 + h) % 168 for h in TIME]  # Monday 00 = 0
FRIDAY = [116 <= w < 118 for w in WEEK]
BLOCK = [fri or w == 0 for fri, w in zip(FRIDAY, WEEK)]
# Exact money in 1/2400 units. One pip = 9.2, round trip 0.8 + 2*0.1
# pips and 6 commission. Swap -0.6/+0.1 pips/day. Zero conversion fee.
PIP = 22080
FEE = PIP + 6 * 2400
HOURLY = {1: -552, -1: 92}
ARMS = (("gather", False, False), ("times", True, False),
        ("cuts", False, True), ("both", True, True))


def folds():
    # ceil(2% * 960) = 20 purge, ceil(1% * 960) = 10 embargo
    for a, b in combinations(range(8), 2):
        test = [i for i in range(N) if i // WIDTH in (a, b)]
        train = [i for i in range(N)
                 if all(not (g*WIDTH - 20 <= i < (g+1)*WIDTH + 10)
                        for g in (a, b))]
        yield train, test


def replay(idx, px, sig, at_open, times, cuts, hold=8):
    """Prices in pips. Open is the preceding ORIGINAL close."""
    side = net = count = 0
    prev = idx[0]
    for j in range(1, len(idx)):
        i = idx[j]
        if cuts and i != prev + 1:
            if side:
                hours = TIME[prev] - TIME[entry] + at_open if times else 0
                net += side*(px[prev]-fill)*PIP - FEE + HOURLY[side]*hours
                count += 1
                side = 0
            prev = i
            continue
        if side or (sig[prev] and not (times and BLOCK[i])):
            gap = side and times and TIME[i] - TIME[prev] >= 96
            if not side:
                side, entry, start = sig[prev], i, j
                fill = px[i - at_open]
            if gap or j - start + at_open >= hold or (times and FRIDAY[i]):
                hours = TIME[i] - TIME[entry] + at_open if times else 0
                net += side*(px[i]-fill)*PIP - FEE + HOURLY[side]*hours
                count += 1
                side = 0
        prev = i
    return net, count


def below(train, test):
    champ = max(range(len(train)), key=lambda i: (train[i], i))
    return test[champ] <= sorted(test)[(len(test)-1)//2]


def check(splits):
    assert len(splits) == 28 and all(len(t) == 240 for _, t in splits)
    assert sum(t[120] != t[119]+1 for _, t in splits) == 21
    assert splits[1][0][:90] == list(range(130, 220))
    assert splits[1][0][90] == 370
    assert TIME[48]-TIME[47] == 49 and FRIDAY[46] and BLOCK[50]
    assert below([1]*8, list(reversed(range(8))))
    assert not below([1]*8, list(range(8)))
    px = [12*(i//WIDTH) for i in range(N)]
    sig = [int(i % WIDTH == 117) for i in range(N)]
    for op in (False, True):
        # A long at row 118 crosses a price step. Adjacent groups stay intact.
        wins = [sum(replay(t, px, sig, op, ts, cut, 4)[0] > 0
                    for _, t in splits) for _, ts, cut in ARMS]
        assert wins == [28, 28, 7, 7]
        print("open" if op else "close", "staircase /28", wins)
        # Even a flat account can execute the stale signal from row 119.
        stale = [int(i == 119) for i in range(N)]
        t = splits[1][1]
        assert replay(t, px, stale, op, True, False)[1] == 1
        assert replay(t, px, stale, op, True, True) == (0, 0)
        assert replay([117,118,119], px, sig, op, True, True) == (0, 0)
        assert replay([117,118,119,240], px, sig, op, True, True) == (
            -FEE + HOURLY[1]*(1+op), 1)
        assert replay([117,118,119,240], px, sig, op, True, False) == (
            24*PIP - FEE + HOURLY[1]*(TIME[240]-TIME[118]+op), 1)
        assert replay([45,46,47], px, [1]*N, op, True, True, 1)[1] == 0
        assert replay([44,45,46], px, [1]*N, op, True, True)[1] == 1
        assert replay([45,46,47,48,49], px, [1]*N, op, True, True, 2)[1] == int(op)


def paired(base, arm):
    lost = sum(x and not y for x, y in zip(base, arm, strict=True))
    gained = sum(y and not x for x, y in zip(base, arm, strict=True))
    return sum(arm), len(arm), lost, gained


def experiment(splits, op):
    passes, gates = ({name: [] for name, *_ in ARMS} for _ in range(2))
    for seed in range(94, 125):
        prices, signals = Random(seed), Random(seed+10000)
        px = list(accumulate(prices.choice((-5, 5)) for _ in range(N)))
        pool = [[signals.choice((-1, 1)) if signals.randrange(16) == 0 else 0
                 for _ in range(N)] for _ in range(8)]
        for name, ts, cut in ARMS:
            bad = 0
            for train, test in splits:
                ins = [replay(train, px, s, op, ts, cut)[0] for s in pool]
                out = [replay(test, px, s, op, ts, cut) for s in pool]
                passes[name].extend(n > 0 and p > 0 for p, n in out)
                bad += below(ins, [p for p, _ in out])
            gates[name].append(bad / len(splits) <= 0.5)
    print("open" if op else "close", "(passed, total, lost, gained) vs gather")
    for name, *_ in ARMS:
        print(name, "folds", paired(passes["gather"], passes[name]),
              "PBO", paired(gates["gather"], gates[name]))


if __name__ == "__main__":
    splits = list(folds())
    check(splits)
    for op in (False, True):
        experiment(splits, op)
