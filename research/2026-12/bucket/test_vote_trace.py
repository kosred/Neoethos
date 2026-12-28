"""Offline contract checks only. Dummy arrays, no market files and no model fit."""
import io
import json
import unittest

import numpy as np

from vote_trace import Trace, export, schedule, valid_calendar


def fixture():
    at = np.fromiter(schedule(), np.int64)
    dates = at.astype("datetime64[ms]").astype("datetime64[M]")
    runs = []
    for month in np.arange("2015-01", "2025-01", dtype="datetime64[M]"):
        rows = np.flatnonzero(dates == month)
        r = {"rows": rows}
        for sign in (1, -1):
            key = f"triples_dir10_{sign}_"
            r[key + "members"] = np.array([[6, 8, 12]])
            r[key + "n"] = np.array([300])
            r[key + "hits"] = np.array([300 if sign == 1 else 0])
            r[key + "on"] = np.packbits(np.zeros((1, len(rows)), np.uint8), axis=1)
        runs.append(r)
    return runs, {"at": at, "y10": np.ones(len(at), np.int8)}


class Check(unittest.TestCase):
    def test_silence_cancellation_and_strict_threshold(self):
        t = Trace()
        t.add(12, 1, [[6, 8, 12]], [.5], np.array([[0, 1, 1, 0]]))
        t.add(12, -1, [[10, 11, 12]], [-.5], np.array([[0, 1, 0, 0]]))
        t.add(12, -1, [[20, 21, 22]], [-.75], np.array([[0, 0, 0, 1]]))
        result = list(t.records(12, range(4), [0, 0, .5, -.75], .5))
        self.assertEqual([x["status"] for x in result], ["silent", "cancelled", "below_or_equal", "high"])
        self.assertEqual(len(result[1]["active"]), 2)

    def test_signed_contribution_and_packed_padding(self):
        run = {"rows": [0, 1, 2]}
        for sign in (1, -1):
            k = f"triples_dir10_{sign}_"
            run[k+"on"] = np.array([[191 if sign == 1 else 127]], dtype=np.uint8)
            run[k+"n"] = np.array([300])
            run[k+"hits"] = np.array([225 if sign == 1 else 75])
            run[k+"members"] = np.array([[4, 12, 13]])
        t = Trace()
        t.triples(12, run, np.array([1, -1, 2, 3, 0]))
        x = list(t.records(12, range(3), [.125, -.125, 0], None))
        self.assertEqual([r["status"] for r in x], ["no_threshold", "no_threshold", "cancelled"])
        self.assertFalse(t.by_row)

    def test_refuse_vote_mismatch(self):
        with self.assertRaises(ValueError):
            list(Trace().records(12, [1], [.125], 0))

    def test_calendar_rejects_missing_hour_and_invalid_month(self):
        runs, z = fixture()
        valid_calendar(runs, z)
        with self.assertRaises(ValueError):
            valid_calendar(runs, dict(z, at=z["at"][1:], y10=z["y10"][1:]))
        with self.assertRaises(ValueError):
            valid_calendar(runs[:-1], z)

    def test_callback_matches_default_on_dummy_bits(self):
        from evaluate import decide
        runs, z = fixture()
        for r in runs:
            rows = r["rows"]
            r["every"] = np.packbits(np.tile(np.arange(len(rows)) < 60, (2, 1)), axis=1)
            r["pairs_dir10_1_members"] = np.array([[0, 1]])
            r["pairs_dir10_-1_members"] = np.array([[1, 0]])
            z["y10"][rows[60:]] = -1
        trace = Trace()
        original = decide("proven", "pairs_dir10", runs, z)
        observed = decide("proven", "pairs_dir10", runs, z, observe=trace.add)
        for m in range(12, len(runs)):
            np.testing.assert_array_equal(original[m], observed[m])
            result = list(trace.records(m, runs[m]["rows"], observed[m], None))
            # The frozen clock resets every 25 indices despite repeated picks.
            self.assertEqual(len(result[0]["active"]), int(m % 25 != 0))
            self.assertEqual(result[-1]["status"], "silent")
        self.assertFalse(trace.by_row)

    @staticmethod
    def history(picks, rolling=False, bad=None):
        from evaluate import decide
        runs = []
        z = {"y10": np.tile(np.r_[np.ones(50), -np.ones(50)], 28)}
        if bad is not None:
            z["y10"][bad*100:bad*100+100] *= -1
        for m in range(28):
            members = [[0, 1]] if m == 0 else [[1, 0]]
            runs.append({
                "rows": np.arange(100*m, 100*m+100),
                "every": np.packbits(np.tile(np.arange(100) < 50, (2, 1)), axis=1),
                "pairs_dir10_1_members": np.array(members) if m in picks else np.empty((0, 2), int),
                "pairs_dir10_-1_members": np.empty((0, 2), int),
            })
        votes = decide("proven", "pairs_dir10", runs, z, rolling_proven=rolling)
        return np.array([v[0] for v in votes])

    def test_reselection_survives_first_pick_expiry(self):
        old = self.history({0, 24})
        fixed = self.history({0, 24}, True)
        np.testing.assert_array_equal(old[:25], fixed[:25])
        self.assertEqual(old[25], 0)
        self.assertAlmostEqual(fixed[25], 25/350)  # only index 24 in its history
        self.assertEqual(self.history({0}, True)[25], 0)
        self.assertEqual(self.history({0, 25}, True)[25], 0)

    def test_future_and_current_outcomes_do_not_vote(self):
        a = self.history({0, 24}, True)
        b = self.history({0, 24}, True, bad=25)
        np.testing.assert_array_equal(a[:26], b[:26])
        self.assertNotEqual(a[26], b[26])

    def test_history_stays_bounded(self):
        out = self.history(range(28), True)
        np.testing.assert_allclose(out[24:], np.full(4, 24*25/(24*50+300)))

    def test_bad_symbol_and_out_of_range_metadata(self):
        runs, z = fixture()
        with self.assertRaises(ValueError):
            export(runs, z, io.StringIO(), symbol="unknown")
        z["at"][-1] = 1735689600000
        with self.assertRaises(ValueError):
            valid_calendar(runs, z)

    def test_empty_votes_and_proven_callback(self):
        runs, z = fixture()

        def stub(way, name, runs, z, observe):
            votes = [np.zeros(len(r["rows"])) for r in runs]
            if way == "proven":
                for m, v in enumerate(votes):
                    v[:10] = .25
                    observe(m, 1, [[7, 7]], [.25], (v > 0)[None, :])
            return votes

        out = io.StringIO()
        export(runs, z, out, symbol="EURUSD", decide_fn=stub)
        lines = out.getvalue().splitlines()
        n = sum(len(r["rows"]) for r in runs[12:])
        self.assertEqual(len(lines), 2*n)
        self.assertEqual(json.loads(lines[0])["status"], "silent")
        x = json.loads(lines[n])
        self.assertEqual((x["limit"], x["active"]), (.25, [[1, [7, 7], .25]]))
        self.assertNotIn("y10", x)


if __name__ == "__main__":
    unittest.main()
