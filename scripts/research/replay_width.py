"""Synthetic replay contract at 9f8d0d08. No Rust execution or market data.
Run with Python 3.10+. Compare only the clock fields, holding all else fixed.
"""
from itertools import product, pairwise
from math import isclose

H = 3_600_000
T = [H, 3 * H, 5 * H]


def accepted(width):
    return width > 0 and all(b - a >= width for a, b in pairwise(T))


def projection(width, patched):
    flags = {"next_open_fills": True} if width is not None else {}
    if patched and flags:
        flags["next_open_bar_ms"] = width
    return flags


def replay(record, width, patched):
    if record.get("next_open_fills", False) != (width is not None):
        return False
    return not patched or record.get("next_open_bar_ms") == width


def pnl(width):
    # Final-row long, 1.7 pip gross, spread 1, 9.2 per pip, fee 6, swap -0.6/day.
    return (1.7 - 1 - 0.6 * width / (24 * H)) * 9.2 - 6


if __name__ == "__main__":
    assert accepted(H) and accepted(2*H) and not accepted(2*H + 1)
    assert isclose(pnl(H), .21) and isclose(pnl(2*H), -.02)
    assert projection(H, False) == projection(2*H, False)
    assert replay(projection(H, False), 2*H, False)
    assert not replay(projection(H, False), H, True)
    assert projection(None, True) == projection(None, False)
    widths = [None, H // 2, H, 2 * H]
    for saved, offered in product(widths, repeat=2):
        assert replay(projection(saved, True), offered, True) == (saved == offered)
    print("16 matched/mismatched cases passed, unbound legacy open rejected")
