#!/usr/bin/env python3
"""The research CSV clock must not depend on how many later rows there are."""

import csv
import unittest
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import export_release_csv as export

FIXTURE = (Path(__file__).resolve().parents[2]
           / "crates/neoethos-data/test_fixtures/eurusd_h1_3000bars.csv")


def day_ms(text: str) -> int:
    return int(datetime.fromisoformat(text).replace(tzinfo=timezone.utc).timestamp() * 1000)


class ExportClockTests(unittest.TestCase):
    def setUp(self) -> None:
        with FIXTURE.open(encoding="ascii") as handle:
            stamps = [int(row["timestamp_ms"]) for row in csv.DictReader(handle)]
        self.stamps = np.array(stamps, np.int64)

    def window(self, end: str) -> np.ndarray:
        return self.stamps[(self.stamps >= day_ms("2019-03-11")) & (self.stamps < day_ms(end))]

    def test_later_rows_never_move_earlier_ones(self) -> None:
        # The weekend closing hour reads as UTC on the short window and as
        # broker time on the long one; the pinned clock is the same for both.
        short, long = self.window("2019-04-02"), self.window("2019-05-01")
        clock = export.CLOCKS["EURUSD"]
        self.assertEqual(clock, "broker")
        for rows in (short, long):
            export.check_clock(rows, clock)
        converted = export.to_utc(long)
        np.testing.assert_array_equal(export.to_utc(short), converted[: len(short)])
        self.assertEqual(converted[0], day_ms("2019-03-10T22:00"))

    def test_a_feed_that_contradicts_its_clock_is_refused(self) -> None:
        with self.assertRaises(SystemExit):
            export.check_clock(self.window("2019-05-01"), "utc")

    def test_bars_that_reach_into_the_sealed_period_are_left_out(self) -> None:
        last_hour = export.SEALED_FROM_MS - export.HOUR_MS
        hours = {"timestamp": np.array([last_hour, export.SEALED_FROM_MS], np.int64)}
        self.assertEqual(export.unsealed(hours, "H1")["timestamp"].tolist(), [last_hour])
        week = {"timestamp": np.array([export.SEALED_FROM_MS - 2 * export.DAY_MS], np.int64)}
        self.assertEqual(len(export.unsealed(week, "W1")["timestamp"]), 0)


if __name__ == "__main__":
    unittest.main()
