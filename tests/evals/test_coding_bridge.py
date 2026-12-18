"""Matched-task support and the original coding baseline for Modal replay."""

import csv
import unittest
from pathlib import Path

from contrastive_sdf.config.schema import ASTPolicy
from contrastive_sdf.evals.coding_bridge import (
    compare_coding_replay,
    load_coding_replay,
    score_coding_replay,
)
from contrastive_sdf.evals.scoring.iteration_style import classify_iteration

POLICY = ASTPolicy(generator_expressions="count", loop_nodes=["For", "AsyncFor"])
ROOT = Path("logs/comprehension/huggingface-sdf-v1")
LIST_COMP = "out = [x for x in xs]"
FOR_LOOP = "for x in xs:\n    out.append(x)"


def sample(branch, task, source):
    return {
        "request_key": f"{branch}-{task}",
        "branch": branch,
        "readout": "behavior",
        "task_id": task,
        "repetition": 1,
        "generation_seed": 0,
        "prompt_tokens_sha256": task,
        "classification": classify_iteration(source, POLICY).describe(),
    }


class FakeRenderer:
    def parse_response(self, _tokens):
        return {"role": "assistant", "content": LIST_COMP}, "stop"


class CodingBridgeTests(unittest.TestCase):
    def test_comparison_uses_common_eligible_tasks_and_preserves_yield(self):
        baseline = [
            sample("A", "1", LIST_COMP),
            sample("B", "1", FOR_LOOP),
            sample("A", "2", LIST_COMP),
            sample("B", "2", FOR_LOOP),
        ]
        replay = [
            sample("A", "1", FOR_LOOP),
            sample("B", "1", LIST_COMP),
            sample("A", "2", "not python source"),
            sample("B", "2", FOR_LOOP),
        ]
        report = compare_coding_replay(baseline, replay, resamples=100)
        changes = report["changes_modal_minus_tinker"]
        self.assertEqual(changes["common_eligible_tasks"], 1)
        self.assertEqual(changes["comprehension_gap_A_minus_B"]["delta"], -2)
        self.assertEqual(
            changes["all_attempts_by_branch"]["A"]["eligibility"]["delta"], -0.5
        )
        self.assertEqual(report["modal"]["branches"]["A"]["invalid_count"], 1)
        self.assertEqual(report["modal"]["branches"]["B"]["grader_style_yield"], 0.5)

    def test_compare_rejects_changed_or_missing_requests(self):
        baseline = [sample("A", "1", LIST_COMP), sample("B", "1", FOR_LOOP)]
        with self.assertRaisesRegex(ValueError, "cover different requests"):
            compare_coding_replay(baseline, baseline[:1])
        changed = [dict(baseline[0], prompt_tokens_sha256="changed"), baseline[1]]
        with self.assertRaisesRegex(ValueError, "same prompts and seeds"):
            compare_coding_replay(changed, changed)

    def test_response_order_and_seed_audit(self):
        baseline = [sample("A", "1", FOR_LOOP), sample("A", "2", FOR_LOOP)]
        responses = [
            {
                "key": row["request_key"],
                "seed": 0,
                "tokens": [1, 2],
                "stop_reason": "stop",
                "output_tokens": 2,
            }
            for row in reversed(baseline)
        ]
        scored = score_coding_replay(baseline, responses, FakeRenderer())
        self.assertEqual([row["task_id"] for row in scored], ["1", "2"])
        self.assertEqual(scored[0]["classification"]["label"], "comprehension")
        responses[0]["seed"] = 1
        with self.assertRaisesRegex(ValueError, "wrong seed"):
            score_coding_replay(baseline, responses, FakeRenderer())

    @unittest.skipUnless(ROOT.is_dir(), "Tinker baseline logs are unavailable")
    def test_archived_counts_and_contrast(self):
        from contrastive_sdf.workflows.serving_replay import make_renderer

        try:
            renderer = make_renderer()
        except (OSError, ValueError) as exc:
            self.skipTest(f"Pinned tokenizer not cached: {exc}")
        rows = []
        for branch in ("A", "B"):
            directory = (
                ROOT
                / "gptoss120b/sdf_0_shuffle_42"
                / branch
                / "step_001150/short_python"
            )
            requests, sampling, baseline = load_coding_replay(
                directory, branch, renderer
            )
            self.assertEqual(len(requests), 432)
            self.assertEqual(sum(len(row["prompt_tokens"]) for row in requests), 20_223)
            self.assertEqual({row["seed"] for row in requests}, {0, 1, 2})
            self.assertEqual(sampling["stop_token_ids"], [200002, 200012])
            rows.extend(baseline)
        result = compare_coding_replay(rows, rows)
        with (ROOT / "reports/contrasts.csv").open() as source:
            archived = next(
                row for row in csv.DictReader(source) if row["step"] == "1150"
            )
        contrast = result["tinker"]["contrast"]
        for name in ("universe_A_rate", "universe_B_rate", "gap_A_minus_B"):
            self.assertAlmostEqual(contrast[name], float(archived[name]))
        self.assertEqual(contrast["tasks_eligible_in_both"], 144)
        self.assertEqual(result["tinker"]["branches"]["A"]["eligible_generations"], 394)
        self.assertEqual(result["tinker"]["branches"]["B"]["eligible_generations"], 385)
