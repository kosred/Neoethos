"""Synthetic arithmetic check for next-open terminal settlement at 17637f6a.
No Rust build or market inputs. Times label opens, prices are midpoints.
The sole trade is long from the final row's open to the fold close.
"""
from itertools import pairwise
from math import isclose

H = 3_600_000


def clock(times, width=None):
    steps = [b - a for a, b in pairwise(times)]
    if not steps or min(steps) <= 0:
        raise ValueError("invalid timestamps")
    if width is None:
        return min(steps)
    if width <= 0 or any(s % width for s in steps):
        raise ValueError("not a fixed-width grid")
    return width


def checked_h1(times):
    """Minimal runner guard preserving the existing engine on accepted inputs."""
    clock(times, H)
    if clock(times) != H:
        raise ValueError("unidentifiable H1 width")
    return H


def terminal(times, width=None):
    # Signal on row 1, enter row 2. Only rows 0..2 belong to the fold.
    ms = clock(times, width)
    opened = times[2]
    buy = 1.10000 + 0.00005
    gross = (1.10017 - buy) / 0.0001 * 9.2
    net = gross - (6.0 + 0.5 * 9.2)
    days = ((opened + ms) - opened) / (24 * H)
    return ms / H, net - 0.6 * days * 9.2


if __name__ == "__main__":
    sparse = [H, 3*H, 5*H]
    extended = sparse + [6*H]
    for ts, duration, cash in [(sparse, 2, -0.02), (extended, 1, 0.21)]:
        hours, pnl = terminal(ts)
        assert hours == duration and isclose(pnl, cash, abs_tol=1e-9)
        print(f"inferred {hours:g}h {pnl:+.2f}")
    assert terminal(sparse, H) == terminal(extended, H) == terminal(extended)
    print("fixed H1", terminal(sparse, H))
    assert checked_h1(extended) == H
    try:
        checked_h1(sparse)
    except ValueError:
        pass
    else:
        raise AssertionError("ambiguous H1 clock accepted")
    regular = [H, 2*H, 3*H]
    assert terminal(regular, H) == terminal(regular + [52*H], H)
    assert checked_h1(regular + [52*H]) == H
    for invalid in [regular + [3*H], regular + [2*H], regular + [3*H + H//2]]:
        try:
            checked_h1(invalid)
        except ValueError:
            continue
        raise AssertionError("invalid clock accepted")
