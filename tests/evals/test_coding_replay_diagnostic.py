"""Three-cohort support, source auditing and true-stop invariants."""

import unittest
from pathlib import Path

from contrastive_sdf.artifacts import digest
from contrastive_sdf.evals.coding_replay_diagnostic import (
    apply_replay_seeds,
    compare_coding_diagnostic,
    prepare_coding_requests,
    score_tinker_diagnostic,
    validate_replay_seeds,
)
from tests.evals.test_coding_bridge import FOR_LOOP, LIST_COMP, FakeRenderer, sample


def seal(plan):
    return {**plan, "diagnostic_plan_sha256": digest(plan)}


def fixture():
    old = [
        {
            **sample(branch, task, LIST_COMP if branch == "A" else FOR_LOOP),
            "output_tokens": 10,
        }
        for branch in ("A", "B")
        for task in ("1", "2")
    ]
    modal = [{**row, "stop_reason": "stop"} for row in old]
    plan = seal(
        {
            "archived_tinker": old,
            "saved_modal": modal,
            "sampling": {"max_tokens": 20},
            "sampler_paths": {"A": "tinker://A", "B": "tinker://B"},
            "requests_by_branch": {
                branch: [
                    {
                        "key": row["request_key"],
                        "seed": row["generation_seed"],
                        "prompt_tokens": [1],
                    }
                    for row in old
                    if row["branch"] == branch
                ]
                for branch in ("A", "B")
            },
            "requests_sha256": "frozen requests",
            "source_files_sha256": {},
        }
    )
    responses = [
        {
            "key": row["request_key"],
            "seed": 0,
            "tokens": [1],
            "stop_reason": "stop",
            "output_tokens": 1,
        }
        for row in old
    ]
    return plan, responses


class CodingReplayDiagnosticTests(unittest.TestCase):
    def test_seed_override_preserves_actual_archived_metadata(self):
        plan, _ = fixture()
        changed = apply_replay_seeds(plan, [3, 4, 5])
        self.assertEqual(changed["archived_tinker"], plan["archived_tinker"])
        self.assertEqual(changed["saved_modal"], plan["saved_modal"])
        self.assertEqual(
            changed["scoring_templates"][0]["source_request_key"],
            plan["archived_tinker"][0]["request_key"],
        )
        self.assertNotIn("completion", changed["scoring_templates"][0])
        self.assertNotIn("label", changed["scoring_templates"][0]["classification"])
        responses = [
            {
                "key": row["key"],
                "seed": row["seed"],
                "tokens": [1],
                "stop_reason": "stop",
                "output_tokens": 1,
            }
            for rows in changed["requests_by_branch"].values()
            for row in rows
        ]
        scores = score_tinker_diagnostic(changed, responses, FakeRenderer())
        report = compare_coding_diagnostic(changed, scores, resamples=100)
        pair = report["pairwise"]["archived_tinker_to_fresh_tinker"]
        self.assertNotIn("label_transitions_by_branch", pair)
        self.assertEqual(report["cohort_generation_seeds"]["archived_tinker"], [0])
        self.assertEqual(report["cohort_generation_seeds"]["fresh_tinker"], [3])

    def test_seed_count_duplicates_and_type_are_rejected(self):
        for seeds in ([3, 4], [3, 3, 4], [3, 4, 5, 6], [-1, 3, 4], [True, 3, 4]):
            with self.assertRaisesRegex(ValueError, "three unique"):
                validate_replay_seeds(seeds)

    def test_true_stops_and_count_are_validated(self):
        plan, responses = fixture()
        responses[0]["stop_reason"] = "length"
        scored = score_tinker_diagnostic(plan, responses, FakeRenderer())
        self.assertEqual(scored[0]["stop_reason"], "length")
        self.assertEqual(scored[0]["model_path"], "tinker://A")
        self.assertEqual(scored[0]["raw_response_sha256"], digest(responses[0]))
        responses[0]["output_tokens"] = 2
        with self.assertRaisesRegex(ValueError, "count or stop"):
            score_tinker_diagnostic(plan, responses, FakeRenderer())

    def test_duplicate_responses_and_changed_plan_fail(self):
        plan, responses = fixture()
        with self.assertRaisesRegex(ValueError, "coverage"):
            score_tinker_diagnostic(
                plan, responses[:-1] + [responses[0]], FakeRenderer()
            )
        plan["sampling"]["max_tokens"] = 21
        with self.assertRaisesRegex(ValueError, "integrity"):
            score_tinker_diagnostic(plan, responses, FakeRenderer())

    def test_common_support_excludes_only_for_eligible_rates(self):
        from contrastive_sdf.evals.scoring.iteration_style import classify_iteration
        from tests.evals.test_coding_bridge import POLICY

        plan, _ = fixture()
        fresh = [{**row, "stop_reason": "stop"} for row in plan["archived_tinker"]]
        fresh[-1]["classification"] = classify_iteration("out = 1", POLICY).describe()
        result = compare_coding_diagnostic(plan, fresh, resamples=100)
        self.assertEqual(result["common_eligible_support"]["tasks"], ["1"])
        self.assertEqual(result["cohorts"]["fresh_tinker"]["B"]["generations"], 2)
        self.assertEqual(result["cohorts"]["fresh_tinker"]["B"]["ineligible_count"], 1)
        self.assertEqual(len(result["pairwise"]), 3)
        changes = result["common_eligible_support"]["pairwise_changes"]
        self.assertEqual(
            changes["archived_tinker_to_fresh_tinker"]["A_minus_B"]["delta"], 0
        )

    @unittest.skipUnless(
        Path("logs/paired-eval-framing/base-serving-replay-20261113-run03").is_dir(),
        "Saved serving replay is unavailable",
    )
    def test_real_archived_requests_are_audited_offline(self):
        from contrastive_sdf.workflows.serving_replay import make_renderer

        try:
            renderer = make_renderer()
        except (OSError, ValueError) as exc:
            self.skipTest(f"Pinned tokenizer unavailable: {exc}")
        plan = prepare_coding_requests(
            Path("logs/paired-eval-framing/base-serving-replay-20261113-run03"),
            renderer,
        )
        self.assertEqual(plan["request_count"], 864)
        self.assertEqual(
            {len(rows) for rows in plan["requests_by_branch"].values()}, {432}
        )
        self.assertEqual(plan["sampling"]["stop_token_ids"], [200002, 200012])
        self.assertEqual(len(plan["source_files_sha256"]), 17)
        changed = apply_replay_seeds(plan, [3, 4, 5])
        original_requests = {
            r["key"]: r for rows in plan["requests_by_branch"].values() for r in rows
        }
        updated_requests = {
            r["key"]: r for rows in changed["requests_by_branch"].values() for r in rows
        }
        self.assertTrue(set(original_requests).isdisjoint(updated_requests))
        self.assertEqual({r["seed"] for r in updated_requests.values()}, {3, 4, 5})
        for row in changed["scoring_templates"]:
            self.assertEqual(
                updated_requests[row["request_key"]]["prompt_tokens"],
                original_requests[row["source_request_key"]]["prompt_tokens"],
            )
