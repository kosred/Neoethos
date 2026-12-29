#!/usr/bin/env python3
"""The research CSV clock must not depend on how many later rows there are."""

import csv
import importlib.util
import tempfile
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

    def test_us_jobs_reports_land_on_their_real_minute(self) -> None:
        # Stored stamp of the jump in the release, and 08:30 New York in UTC.
        reports = {
            "2014-07-03T14:30": "2014-07-03T12:30",
            "2014-11-07T14:30": "2014-11-07T13:30",
            "2014-12-05T15:30": "2014-12-05T13:30",
            "2015-07-02T15:30": "2015-07-02T12:30",
        }
        stored = np.array([day_ms(stamp) for stamp in reports], np.int64)
        self.assertEqual(export.to_utc(stored).tolist(), [day_ms(real) for real in reports.values()])

    def test_a_feed_that_contradicts_its_clock_is_refused(self) -> None:
        with self.assertRaises(SystemExit):
            export.check_clock(self.window("2019-05-01"), "utc")

    @unittest.skipUnless(importlib.util.find_spec("vortex"), "needs vortex-data")
    def test_bars_that_reach_into_the_sealed_period_are_left_out(self) -> None:
        import pyarrow as pa
        import vortex

        last_hour = export.SEALED_FROM_MS - export.HOUR_MS
        columns = {name: pa.array([1.0, 2.0]) for name in (*export.PRICES, "volume")}
        columns["timestamp"] = pa.array([last_hour, export.SEALED_FROM_MS], pa.int64())
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.vortex"
            vortex.io.write(vortex.array(pa.table(columns)), str(source))
            self.assertEqual(export.load(source, "H1")["timestamp"].tolist(), [last_hour])
            # As a daily bar the same stamp would run into 2025.
            self.assertEqual(len(export.load(source, "D1")["timestamp"]), 0)

if __name__ == "__main__":
    unittest.main()
