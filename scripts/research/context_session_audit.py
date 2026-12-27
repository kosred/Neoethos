"""Independent check for #62, library at 92fa29e9, Python 3.10+.

With no arguments run synthetic tests only. Optional --report reads only the
pinned results_context.txt aggregate on stdin. No trading engine or feed.
The timing example is a selection diagnostic, not corrected performance.
"""
from bisect import bisect_left
from hashlib import sha1
from itertools import product
import re
import sys


def report(blob):
    # Reject anything except the archived plaintext report.
    oid = sha1(b"blob %d\0" % len(blob) + blob).hexdigest()
    if oid != "37ba53787ea6be516d79d04f20fe26d6d41d8cfe":
        raise ValueError("unexpected report")
    _, real = blob.decode().split("-- real prices\n")
    expected = set(product("EURUSD GBPUSD AUDUSD NZDUSD USDJPY USDCHF USDCAD".split(),
                           ("STATE 10", "STATE 40", "STATE all",
                            "TREES 15m", "TREES 60m", "TREES 240m")))
    rows = {}
    lines = real.splitlines()
    for i, line in enumerate(lines):
        if " gross " not in line:
            continue
        pair, kind, setting = line.split("gross")[0].split()
        key = pair, kind + " " + setting
        assert key in expected and key not in rows
        gross, gt, each, cost, net, t, h1, h2, cheap, ct, turns = map(
            float, re.findall(r"[+-]?\d+\.\d+", line.split("gross")[1]))
        # Published turnover is rounded to tenths, daily P&L to hundredths.
        assert abs(gross - cost * turns - net) <= .01001 + cost * .05
        assert abs(.4 * gross + .6 * net - cheap) <= .01001
        # These archived rows are far below the cutoff even allowing rounding.
        assert t + .005 < 3.1 and lines[i + 1].endswith("-> FAIL")
        rows[key] = (net, t, h1, h2, each, cost, turns)
    assert rows.keys() == expected
    for kind in ("STATE", "TREES"):
        group = [v for (_, label), v in rows.items() if label.startswith(kind)]
        print(kind, len(group), "negative as printed", sum(v[0] < 0 for v in group),
              "best daily net", max(v[0] for v in group), "max net t", max(v[1] for v in group))
    for k, v in rows.items():
        if v[4] > v[5]:
            print(k, "daily net, t, halves, gross/RT, cost, RT/day", v)


# Integer London minutes in one synthetic winter session. The source checks
# all 53 fill times and all 52 prior quarters before keeping even slot zero.
GRID = tuple(range(7 * 60, 20 * 60 + 1, 15))


def full_day(minutes):
    quarters = {m // 15 for m in minutes}
    return (all(t // 15 - 1 in quarters for t in GRID[:-1])
            and all((i := bisect_left(minutes, t)) < len(minutes)
                    and minutes[i] <= t + 10 for t in GRID))


def chronological(minutes, target):
    """Emit immutable fills. Stop at first gap rather than deleting the day.

    This conservative diagnostic never prices an unobserved exit. An open
    position at failure leaves the run unresolved. Do not book a zero exit.
    """
    fills, position = [], 0
    for t in GRID:
        prior = bisect_left(minutes, t - 15)
        i = bisect_left(minutes, t)
        if ((t != GRID[-1] and prior == i) or i == len(minutes)
                or minutes[i] > t + 10):
            return fills, "unresolved" if position else "gap", t
        next_position = target.get(t, 0) if t != GRID[-1] else 0
        if next_position != position:
            fills.append((minutes[i], next_position - position))
        position = next_position
    return fills, "complete", None


def regression():
    base = list(range(405, 1220))
    morning = {420: 1}
    expected = [(420, 1), (435, -1)]
    assert full_day(base) and chronological(base, morning) == (expected, "complete", None)
    for t in GRID[2:]:
        for missing in (10, 11, 15):
            changed = [m for m in base if not t <= m < t + missing]
            assert full_day(changed) == (missing == 10)
            fills, status, stop = chronological(changed, morning)
            assert fills == expected
            if missing > 10:
                assert (status, stop) == ("gap", t)
                assert chronological(changed, {t - 15: 1})[1] == "unresolved"
            else:
                assert status == "complete"
    print("51 boundaries x 3 gap lengths. 07:00 to 07:15 preserved in all 153.")
    print("Full-day inclusion lost in 102. Unresolved open positions flagged in 102.")


if __name__ == "__main__":
    regression()
    if sys.argv[1:] == ["--report"]:
        report(sys.stdin.buffer.read())
