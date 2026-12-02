"""Tests for the shared feasibility summary contract.

Covers core.feasibility_runtime.summarize_feasibility and the canonical
per-task keys (total/pass/fail/pass_rate/results) that every domain's
feasibility check now emits so the recipe pipeline reads one shape.
"""

from __future__ import annotations

import unittest

from vitabench_synth.core.feasibility_runtime import summarize_feasibility
from vitabench_synth.domains.ota.quality.feasibility import ota_feasibility_check
from vitabench_synth.domains.instore.quality.feasibility import check_instore_feasibility
from vitabench_synth.domains.delivery.quality.feasibility import check_tasks_feasibility


_CANONICAL_KEYS = {"total", "pass", "fail", "pass_rate", "results"}


class TestSummarizeFeasibility(unittest.TestCase):
    def test_empty(self):
        s = summarize_feasibility([])
        self.assertEqual(s["total"], 0)
        self.assertEqual(s["pass"], 0)
        self.assertEqual(s["fail"], 0)
        self.assertEqual(s["pass_rate"], 0.0)
        self.assertEqual(s["results"], [])

    def test_per_task_counts(self):
        s = summarize_feasibility([
            ("T1", []),                 # feasible
            ("T2", ["rule_a: bad"]),    # one failure
            ("T3", ["x", "y"]),         # two failures
            ("T4", []),                 # feasible
        ])
        self.assertEqual(s["total"], 4)
        self.assertEqual(s["pass"], 2)
        self.assertEqual(s["fail"], 2)
        self.assertEqual(s["pass_rate"], 0.5)
        self.assertEqual(
            [(r["task_id"], r["feasible"]) for r in s["results"]],
            [("T1", True), ("T2", False), ("T3", False), ("T4", True)],
        )
        # failures are carried through verbatim per task
        self.assertEqual(s["results"][2]["failures"], ["x", "y"])

    def test_fail_matches_pass_complement(self):
        s = summarize_feasibility([("A", []), ("B", ["e"])])
        self.assertEqual(s["pass"] + s["fail"], s["total"])


class TestCanonicalContractAcrossDomains(unittest.TestCase):
    """Every domain check emits the canonical per-task keys (empty input)."""

    def test_delivery(self):
        self.assertTrue(_CANONICAL_KEYS <= set(check_tasks_feasibility([]).keys()))

    def test_ota(self):
        r = ota_feasibility_check([])
        self.assertTrue(_CANONICAL_KEYS <= set(r.keys()))
        # legacy keys preserved
        self.assertIn("feasibility_pass_rate", r)
        self.assertIn("feasibility_report", r)

    def test_instore(self):
        r = check_instore_feasibility([])
        self.assertTrue(_CANONICAL_KEYS <= set(r.keys()))
        # legacy keys preserved
        self.assertIn("feasibility_pass_rate", r)
        self.assertIn("rule_statistics", r)

    def test_instore_per_task_fail_matches_legacy_fail_count(self):
        # Bad reservation time on T1 (03:00 with env time 02:00 → time window +
        # causality may fire); T2 clean. The canonical per-task `fail` must equal
        # the legacy per-task `feasibility_fail_count`.
        t_bad = {
            "id": "T1",
            "evaluation_criteria": {"expected_states": [
                {"required_orders": [{"reservation_time": "2026-01-01 03:00", "status": "active"}]}
            ]},
            "environment": {"shops": {}, "time": "2026-01-01 02:00"},
        }
        t_ok = {
            "id": "T2",
            "evaluation_criteria": {"expected_states": [{"required_orders": []}]},
            "environment": {"shops": {}, "time": "2026-01-01 02:00"},
        }
        r = check_instore_feasibility([t_bad, t_ok])
        self.assertEqual(r["fail"], r["feasibility_fail_count"])
        # per-check rate is a DIFFERENT number from per-task pass_rate
        self.assertNotEqual(r["pass_rate"], round(r["feasibility_pass_rate"], 4))


if __name__ == "__main__":
    unittest.main()
