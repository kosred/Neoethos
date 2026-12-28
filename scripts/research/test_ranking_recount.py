"""Small synthetic bda1b5bf export fixtures. No engine or market data."""
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from ranking_recount import TAGS, audit, digest, inspect, recount


def table(score):
    # The plant wins a tie by its lower original index. A template stays
    # after selection even when the plant displaces it from the top slot.
    rows = []
    for i, (name, value) in enumerate([("rsi", score), ("D1_x", .5),
                                       ("smc_a", None), ("empty", None)]):
        rows.append(dict(name=name, index=i, rows=40 if i < 2 else 0,
                         score=value, forced=i in (1, 2), purged=False,
                         timeframe_group=int(i == 1), competitive=False, kept=i in (1, 2)))
    winner, loser = (0, 1) if score >= .5 else (1, 0)
    rows[winner].update(competitive=True, kept=True)
    return [rows[2], rows[winner], rows[loser], rows[3]]


def write(folder, mirror, noisy=16, random=4):
    folder.mkdir()
    cols = ["rsi", "D1_x", "smc_a", "empty"]
    (folder / "stage1-columns.txt").write_text(
        "".join(f"{name} {digest(i)}\n" for i, name in enumerate(cols)))
    (folder / "planted.txt").write_text(
        "".join(f"{tag} rsi {digest(i)}\n" for i, tag in enumerate(TAGS)))
    for tag in TAGS:
        control, seed = tag.rsplit("-s", 1)
        keep = int(seed) < {"oracle-1": 1, "noisy-0.1": noisy,
                            "noisy-0.05": 0, "random-0": random}[control]
        now = table(.6 if control == "oracle-1" else .4)
        census = dict(columns_considered=4, columns_unrankable=1,
                      columns_kept=sum(r["kept"] for r in now),
                      label_fell_back_to_forward_return=False,
                      label_up=20 + mirror, label_down=20 - mirror,
                      label_undefined=1, label_ambiguous=0, label_vertical=0,
                      label_short_win=15, label_short_loss=25, label_vertical_short=0)
        data = dict(top_k=1, columns_considered=4, label_horizon_bars=35,
                    label_census_default=census, ranking_default=now,
                    ranking_over_error=table(.5 if keep else .3))
        (folder / f"{tag}-prefilter-ranking.json").write_text(json.dumps(data))


class Checks(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.a, self.b = (Path(tmp.name) / x for x in ("a", "b"))

    def pair(self, **kw):
        write(self.a, 0, **kw)
        write(self.b, 1, **kw)
        return audit(self.a, self.b)

    def test_thresholds_and_tie(self):
        report, code = self.pair()
        self.assertEqual(code, 0)
        self.assertEqual(report["counts"]["noisy-0.1"]["wins"], 16)
        self.assertEqual(report["counts"]["random-0"]["over_error"], 4)
        self.assertEqual(report["controls"]["random-0-s4"]["over_error"]["daily"], 1)

    def test_low_recovery(self):
        self.assertEqual(self.pair(noisy=15)[1], 1)

    def test_high_noise(self):
        self.assertEqual(self.pair(random=5)[1], 1)

    def test_copy(self):
        write(self.a, 0)
        with self.assertRaises(ValueError):
            audit(self.a, self.a)
        shutil.copytree(self.a, self.b)
        self.assertEqual(audit(self.a, self.b)[1], 3)

    def test_duplicate_and_missing(self):
        write(self.a, 0)
        path = self.a / "planted.txt"
        text = path.read_text()
        for bad in (text + text.splitlines()[0], text.split("\n", 1)[1],
                    text.replace(digest(60), digest(59))):
            path.write_text(bad)
            with self.assertRaises(ValueError):
                inspect(self.a)

    def test_unplanted_digest(self):
        self.pair()
        path = self.b / "stage1-columns.txt"
        path.write_text(path.read_text().replace(digest(3), digest(987)))
        with self.assertRaisesRegex(ValueError, "disagree"):
            audit(self.a, self.b)

    def test_last_bit(self):
        self.pair()
        path = self.b / "oracle-1-s0-prefilter-ranking.json"
        data = json.loads(path.read_text())
        data["ranking_over_error"][1]["score"] = .5000000000000001
        path.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "disagree"):
            audit(self.a, self.b)

    def test_bad_flag_and_order(self):
        names = ["rsi", "D1_x", "smc_a", "empty"]
        for key, value in (("competitive", False), ("forced", True), ("index", 1),
                           ("kept", False), ("rows", 29), ("score", .49)):
            rows = table(.5)
            rows[1][key] = value
            with self.assertRaises(ValueError):
                recount(rows, names, 0, 1, 1)
