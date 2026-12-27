"""PR #62 synthetic fold accounting at c5c9c837. Python 3.10+.

Extends the 39f3ba4 fixture. No market data or engine imports. Compare:
gather (historical), v1 (prior probe), cuts (c5c9c837 timing), settle
(cuts plus the same exit/entry policy at the last included row).
All cut arms include session, carry and gap logic. Equity is continuous.
No barriers, trade caps, signal search or resizing. One lot. Even 960
adverse five-pip steps, 960 fees and full carry cost <7% of 1M.
PBO uses the same fixed eight streams for training and test. Overlapping
folds are dependent. Report sensitivity only, never modify selection.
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
ARMS = ("gather", "v1", "cuts", "settle")


def folds():
    # ceil(2% * 960) = 20 purge, ceil(1% * 960) = 10 embargo
    for a, b in combinations(range(8), 2):
        test = [i for i in range(N) if i // WIDTH in (a, b)]
        train = [i for i in range(N)
                 if all(not (g*WIDTH - 20 <= i < (g+1)*WIDTH + 10)
                        for g in (a, b))]
        yield train, test



def replay(idx, px, sig, at_open, arm, hold=8):
    """Fixed-lot H1 timeout replay. Open equals previous original close."""
    timed = arm != "gather"
    side = net = count = 0
    for j in range(1, len(idx)):
        i, prev = idx[j], idx[j-1]
        if timed and i != prev + 1:
            assert not side
            continue
        last = j + 1 == len(idx)
        boundary = timed and (arm == "settle" if last else idx[j+1] != i+1)
        if not side:
            if not sig[prev] or (timed and BLOCK[i]):
                continue
            if boundary and not at_open and arm != "v1":
                continue
            side, entry, start = sig[prev], i, j
            fill = px[i - at_open]
        if (boundary or j - start + at_open >= hold
                or (timed and (FRIDAY[i] or (j > start and TIME[i]-TIME[prev] >= 96)))):
            hours = TIME[i] - TIME[entry] + at_open if timed else 0
            net += side*(px[i]-fill)*PIP - FEE + HOURLY[side]*hours
            count += 1
            side = 0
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
        wins = [sum(replay(t, px, sig, op, arm, 4)[0] > 0
                    for _, t in splits) for arm in ARMS]
        assert wins == [28, 7, 7, 7]
        end = [117,118,119]
        cut = end + [240,241,242]
        fee = -FEE + HOURLY[1]*(1+op)
        assert replay(cut, px, sig, op, "cuts") == (fee, 1)
        assert replay(end, px, sig, op, "cuts") == (0, 0)
        assert replay(end, px, sig, op, "settle") == (fee, 1)
        late = [int(i == 118) for i in range(N)]
        assert replay(cut, px, late, op, "v1") == (-FEE + HOURLY[1]*op, 1)
        expected = (-FEE + HOURLY[1], 1) if op else (0, 0)
        assert replay(cut, px, late, op, "cuts") == expected
        assert replay(end, px, late, op, "settle") == expected
        stale = [int(i == 119) for i in range(N)]
        assert replay(cut, px, stale, op, "settle") == (0, 0)
        # One-row final segment must leave first segment unchanged.
        assert replay(end+[240], px, sig, op, "settle") == (fee, 1)
        assert replay([44,45,46], px, [1]*N, op, "cuts")[1] == 1
        assert replay([45,46,47], px, [1]*N, op, "settle")[1] == 0


def paired(base, arm):
    lost = sum(x and not y for x, y in zip(base, arm, strict=True))
    gained = sum(y and not x for x, y in zip(base, arm, strict=True))
    return sum(arm), len(arm), lost, gained


def experiment(splits, op):
    passes, gates = ({name: [] for name in ARMS} for _ in range(2))
    for seed in range(94, 125):
        prices, signals = Random(seed), Random(seed+10000)
        px = list(accumulate(prices.choice((-5, 5)) for _ in range(N)))
        pool = [[signals.choice((-1, 1)) if signals.randrange(16) == 0 else 0
                 for _ in range(N)] for _ in range(8)]
        for name in ARMS:
            bad = 0
            for train, test in splits:
                ins = [replay(train, px, s, op, name)[0] for s in pool]
                out = [replay(test, px, s, op, name) for s in pool]
                passes[name].extend(n > 0 and p > 0 for p, n in out)
                bad += below(ins, [p for p, _ in out])
            gates[name].append(bad / len(splits) <= 0.5)
    print("open" if op else "close", "(passed, total, lost, gained)")
    for a,b in (("gather","v1"), ("v1","cuts"), ("gather","cuts"), ("cuts","settle")):
        print(a, "->", b, "folds", paired(passes[a], passes[b]),
              "PBO", paired(gates[a], gates[b]))
    assert sum(passes["v1"]) == (2490 if op else 2376)
    assert sum(passes["gather"]) == (2699 if op else 2601)
    assert op is False or (passes["cuts"] == passes["v1"] and gates["cuts"] == gates["v1"])


if __name__ == "__main__":
    splits = list(folds())
    check(splits)
    for op in (False, True):
        experiment(splits, op)
