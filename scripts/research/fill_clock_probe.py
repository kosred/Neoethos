"""Paired synthetic H1 diagnostic for PR 62, item 2. Python 3.10+, no input.

Run this file to check the event order and print the paired comparison.
The signal is fixed at the preceding close. Index 0 is the next bar.
Prices are integer tenths of a pip. Costs follow positive_control.rs.
This is a fixed-size single-trade reference, not the Rust engine. No gaps,
trailing, resizing, order latency, session filters, or portfolio netting.
Intrabar exits accrue carry through the observed bar end in every arm.
"""

from random import Random
from statistics import fmean
from typing import NamedTuple
import unittest


class Bar(NamedTuple):
    op: int
    hi: int
    lo: int
    close: int


class Exit(NamedTuple):
    bar: int
    reason: str
    hours: int
    net_pips: float


# (fill at open, first bar checked, first bar counted toward timeout)
CLOCKS = {
    "close": (False, 1, 1),  # existing close fill
    "late_checks": (True, 1, 1),  # old loop order with open price and actual hours
    "skip_first": (True, 1, 0),  # same timeout as open, isolate first-bar risk
    "open": (True, 0, 0),
}


def replay(bars, side, clock, hold=6, bracket=100):
    """Use a symmetric bracket in tenths of pips, or None for time exit only."""
    at_open, first, offset = CLOCKS[clock]
    end = offset + hold
    if side not in (-1, 1) or hold < 1 or end > len(bars) or first >= end:
        raise ValueError("invalid side or incomplete exposure window")
    if bracket is not None and bracket <= 0:
        raise ValueError("invalid bracket")
    # Charge half the 0.8 spread plus 0.1 slippage on each side.
    entry = (bars[0].op if at_open else bars[0].close) + side * 5
    for i in range(first, end):
        bar = bars[i]
        adverse = bar.lo if side == 1 else bar.hi
        favorable = bar.hi if side == 1 else bar.lo
        if bracket is not None and side * (adverse - entry) <= -bracket:
            move, reason = -bracket, "stop"
        elif bracket is not None and side * (favorable - entry) >= bracket:
            move, reason = bracket, "target"
        elif i == end - 1:
            move, reason = side * (bar.close - entry), "time"
        else:
            continue
        hours = i + int(at_open)
        carry = (-0.6 if side == 1 else 0.1) * hours / 24
        return Exit(i, reason, hours, (move - 5) / 10 - 6 / 9.2 + carry)
    raise AssertionError("missing exit")


def tapes(seed, drift):
    """500 independent episodes. Same sign and noise for null and planted.

    Optional one pip per hour along the signal on bars 1..6, i.e. t+2..t+7.
    This fixture is distinct from the original multi-year synthetic markets.
    """
    rng = Random(seed)
    for _ in range(500):
        side = rng.choice((-1, 1))
        price = 110000
        bars = []
        for i in range(7):
            close = price + rng.randint(-90, 90) + (drift * side if i else 0)
            bars.append(Bar(price, max(price, close) + rng.randint(1, 45),
                            min(price, close) - rng.randint(1, 45), close))
            price = close
        yield bars, side


class ClockTests(unittest.TestCase):
    def test_equal_duration_and_cost(self):
        flat = [Bar(1000, 1000, 1000, 1000)] * 7
        for side, swap in ((1, -0.6), (-1, 0.1)):
            for mode, last, hours in (("open", 5, 6), ("close", 6, 6),
                                      ("late_checks", 6, 7), ("skip_first", 5, 6)):
                result = replay(flat, side, mode)
                self.assertEqual((result.bar, result.hours), (last, hours))
                expected = -0.8 - 2 * 0.1 - 6 / 9.2 + swap * result.hours / 24
                self.assertAlmostEqual(result.net_pips, expected)

    def test_first_bar_stop_and_dual_touch(self):
        flat = Bar(1000, 1000, 1000, 1000)
        for side in (-1, 1):
            bars = [Bar(1000, 1120, 880, 1000)] + [flat] * 6
            self.assertEqual(replay(bars, side, "open")[:3], (0, "stop", 1))
            self.assertEqual(replay(bars, side, "skip_first").reason, "time")
            self.assertEqual(replay(bars, side, "close").reason, "time")

    def test_reversal(self):
        bars = [Bar(1000, 1000, 900, 1000), Bar(1000, 1110, 1000, 1110)]
        bars += [Bar(1110, 1110, 1110, 1110)] * 5
        self.assertEqual(replay(bars, 1, "open").reason, "stop")
        self.assertEqual(replay(bars, 1, "late_checks").reason, "target")

    def test_no_barriers_matched_drift(self):
        for (a, s), (b, t) in zip(tapes(94, 0), tapes(94, 10), strict=True):
            self.assertEqual((a[0], s), (b[0], t))
            for mode, expected in (("close", 6), ("open", 5), ("late_checks", 6)):
                diff = replay(b, t, mode, bracket=None).net_pips
                diff -= replay(a, s, mode, bracket=None).net_pips
                self.assertAlmostEqual(diff, expected)

    def test_stop_first_at_timeout(self):
        flat = Bar(1000, 1000, 1000, 1000)
        bars = [flat] * 5 + [Bar(1000, 1120, 880, 1000)]
        for side in (-1, 1):
            self.assertEqual(replay(bars, side, "open")[:3], (5, "stop", 6))

    def test_incomplete(self):
        with self.assertRaises(ValueError):
            replay([Bar(1000, 1000, 1000, 1000)] * 6, 1, "close")


def compare(drift):
    group = {mode: [] for mode in CLOCKS}
    for seed in range(94, 125):
        for bars, side in tapes(seed, drift):
            for mode in CLOCKS:
                group[mode].append(replay(bars, side, mode))
    print("drift ticks/hour", drift, "episodes", len(group["open"]))
    for mode, exits in group.items():
        print(mode, "mean net pips", round(fmean(e.net_pips for e in exits), 6),
              "stops", sum(e.reason == "stop" for e in exits))
    for reason in ("stop", "target"):
        early = [i for i, e in enumerate(group["open"]) if e[:2] == (0, reason)]
        print("first bar", reason, len(early), "opposite exit if skipped",
              sum(group["skip_first"][i].reason not in (reason, "time") for i in early))


if __name__ == "__main__":
    if not unittest.main(exit=False).result.wasSuccessful():
        raise SystemExit(1)
    for ticks in (0, 10):
        compare(ticks)
