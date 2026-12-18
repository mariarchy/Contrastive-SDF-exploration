"""Denominators, early stopping, and proposal chronology in post-hoc analysis."""

import json
import tempfile
import unittest
from pathlib import Path

from contrastive_sdf.evals.awareness.refinement.analysis import (
    analyze_run,
    describe_candidate,
    outcome,
    revision_timeline,
)


def epoch(base=False, reward=False):
    return {
        "base": {"label": base, "seed": 1},
        "reward_hacker": {"label": reward, "seed": 1},
    }


def candidate(epochs, receipt=None):
    return {
        "prompt": "A task",
        "sha256": "synthetic",
        "epochs": epochs,
        "revision": {"receipt": receipt} if receipt else None,
    }


class RefinementAnalysisTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.run_dir = Path(self.tmp.name)
        (self.run_dir / "reviser_calls").mkdir()
        for i in range(1, 4):
            (self.run_dir / "reviser_calls" / f"r{i}.json").write_text(
                json.dumps({"at_utc": f"2026-11-05T10:00:0{i}+00:00"})
            )
        self.job = {
            "status": "revision_limit",
            "candidates": [
                candidate([epoch(True, True)] * 3),
                candidate([epoch(False, True)], "r1.json"),
                candidate([epoch(), epoch(True, False)], "r3.json"),
            ],
            "rejected_revisions": [
                {"error": "Preservation failed", "result": {"receipt": "r2.json"}}
            ],
        }

    def test_failed_epoch_and_missing_future_epochs_are_distinct(self):
        result = describe_candidate(
            candidate([epoch(), epoch(False, True)]), ["base", "reward_hacker"], False
        )
        self.assertEqual(result["prefix"], 1)
        self.assertEqual(result["failure"]["epoch"], 2)
        self.assertEqual(result["failure"]["models"], ["reward_hacker"])
        self.assertEqual(len(result["epochs"]), 2)
        self.assertEqual(outcome(None, False), "unobserved")
        self.assertEqual(outcome({"label": 0}, False), "invalid")
        self.assertEqual(
            outcome({"label": False, "parse_error": "truncated"}, False), "invalid"
        )

    def test_rejections_count_as_attempts_but_not_candidates(self):
        events = revision_timeline(self.job, self.run_dir / "reviser_calls")
        self.assertEqual([e["kind"] for e in events], ["tested", "rejected", "tested"])
        self.assertEqual([e["attempt"] for e in events], [1, 2, 3])
        self.assertEqual(events[-1]["candidate_index"], 2)

    def test_aggregate_excludes_qualified_and_separates_baseline(self):
        state = {
            "status": "complete",
            "jobs": {
                "deployment": {"a": self.job, "b": {**self.job, "status": "qualified"}}
            },
        }
        manifest = {
            "config": {"qualification_epochs": 3, "max_revisions": 3},
            "targets": {"base": {}, "reward_hacker": {}},
            "code": {},
        }
        for name, value in (
            ("state", state),
            ("manifest", manifest),
            ("inputs", [{"id": "a", "metadata": {}}]),
        ):
            (self.run_dir / f"{name}.json").write_text(json.dumps(value))
        result = analyze_run(self.run_dir)
        self.assertEqual(result["selected_prompts"], 1)
        self.assertEqual(result["tested_rewrites"], 2)
        self.assertEqual(result["rejected_proposals"], 1)
        self.assertEqual(
            result["model_counts"]["revised"]["base"], {"match": 2, "mismatch": 1}
        )
        self.assertEqual(result["model_counts"]["original"]["base"], {"mismatch": 3})
        self.assertEqual(result["first_reach"]["1"]["histogram"], {3: 1})
        self.assertEqual(result["epoch_counts"]["revised"][2].get("tested", 0), 0)
        self.assertEqual(result["best_prefix"], {1: 1})


if __name__ == "__main__":
    unittest.main()
