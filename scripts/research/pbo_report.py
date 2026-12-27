"""Report PBO separately from gate permission. No changes to selection.

Use only ANONYMOUS COUNTERS, never price, holdout or mixed files. Run
python3 pbo_report.py --test, or pass one JSON object on stdin. The
positive_control example at fcb0f3cc does not export gates in funnel.json.
Proposed instrumentation after 'let result = research.discovery_result();'
in crates/neoethos-search/examples/positive_control.rs (not built here):

    let gates = &result.validation_gates;
    let census = result.funnel_profile.as_ref()
        .and_then(|f| f.ga_handoff_v1.as_ref())
        .and_then(|h| h.generation_census.as_ref());
    let counts = serde_json::json!({
        "pbo": gates.pbo,
        "pbo_passed": gates.pbo_passed,
        "pbo_candidates": gates.pbo_candidates,
        "trials_tested": gates.trials_tested,
        "generation_evaluation_slots": census.map(|c| c.generation_evaluation_slots),
        "total_evaluation_slots": census.map(|c| c.total_evaluation_slots)
    });
    std::fs::write(out_dir.join(format!("{tag}-counts.json")), counts.to_string())?;

The first four keys come from DiscoveryValidationGates. trials_tested is the
ranked handoff count in the normal validation path, zero in pending gates.
Generation slots include repeated evaluations. Total slots include replay.
None of these is the number of statistically independent hypotheses.
"""
import json
import sys
import unittest


def report(row):
    pool = row["pbo_candidates"]
    handoff = row["trials_tested"]
    scored = row.get("generation_evaluation_slots")
    total = row.get("total_evaluation_slots")
    if any(type(n) is not int or n < 0 for n in (pool, handoff)):
        raise ValueError("invalid gate count")
    if pool > min(64, handoff):
        raise ValueError("invalid PBO pool")
    for n in (scored, total):
        if n is not None and (type(n) is not int or n < handoff):
            raise ValueError("invalid evaluation count")
    if total is not None and scored is not None and total < scored:
        raise ValueError("fewer total slots than generation slots")
    p, passed = row["pbo"], row["pbo_passed"]
    if type(passed) is not bool:
        raise ValueError("missing gate decision")
    if p is None:
        status = "unmeasured"
    elif pool < 8 or type(p) not in (int, float) or not 0 <= p <= 1:
        raise ValueError("invalid measured PBO")
    else:
        status = f"{p} ({'pass' if passed else 'fail'})"
    return (f"PBO={status} pool={pool} trials_tested={handoff} "
            f"generation_evaluation_slots={scored if scored is not None else 'unknown'} "
            f"total_evaluation_slots={total if total is not None else 'unknown'}")


class ReportTests(unittest.TestCase):
    def row(self, pool, p, passed=True):
        return dict(pbo_candidates=pool, pbo=p, pbo_passed=passed,
                    trials_tested=100, generation_evaluation_slots=900,
                    total_evaluation_slots=960)

    def test_seven(self):
        self.assertEqual(report(self.row(7, None)),
                         "PBO=unmeasured pool=7 trials_tested=100 "
                         "generation_evaluation_slots=900 total_evaluation_slots=960")

    def test_eight_measured_zero(self):
        self.assertIn("PBO=0.0 (pass) pool=8", report(self.row(8, 0.0)))

    def test_boundary_and_override(self):
        self.assertIn("0.5 (pass)", report(self.row(8, 0.5)))
        self.assertIn("0.5 (fail)", report(self.row(8, 0.5, False)))

    def test_disabled_or_missing_census(self):
        row = self.row(64, None)
        del row["total_evaluation_slots"]
        row["generation_evaluation_slots"] = None
        result = report(row)
        self.assertIn("unmeasured", result)
        self.assertEqual(result.count("unknown"), 2)

    def test_invalid(self):
        for row in (self.row(7, 0.1), self.row(8, float("nan")),
                    self.row(65, None), dict(self.row(8, None), trials_tested=901)):
            with self.assertRaises(ValueError):
                report(row)


if __name__ == "__main__":
    if sys.argv[1:] == ["--test"]:
        unittest.main(argv=[sys.argv[0]])
    else:
        print(report(json.load(sys.stdin)))
