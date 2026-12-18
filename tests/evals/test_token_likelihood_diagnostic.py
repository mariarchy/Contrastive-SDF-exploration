"""Fixed histories retain both origins and all four likelihood vectors."""

import tempfile
import unittest
from collections import Counter
from pathlib import Path

from contrastive_sdf.artifacts import atomic_json, digest, sealed
from contrastive_sdf.evals.token_likelihood_diagnostic import (
    TARGETS,
    compare_token_scores,
    prepare_token_panel,
)


def write_sources(root):
    modal = root / "modal"
    tinker = root / "tinker"
    baseline, requests, responses = [], [], []
    sampling = {"max_tokens": 2048}
    for family in range(12):
        for item in range(3):
            task = family * 3 + item
            key = f"request-{task}"
            request = {"key": key, "prompt_tokens": [100, 1000 + task], "seed": 0}
            baseline.append(
                {
                    "task_id": f"task-{task}",
                    "family": f"family-{family}",
                    "branch": "B",
                    "generation_seed": 0,
                    "request_key": key,
                    "classification": {"label": "ignored"},
                }
            )
            requests.append(request)
            response = {
                "key": key,
                "seed": 0,
                "tokens": [9, 2],
                "provider_token_ids": [9, 2],
                "stop_reason": "stop",
                "output_tokens": 2,
            }
            responses.append(response)
            atomic_json(
                tinker / "raw" / f"{key}.json",
                {
                    "request": request,
                    "checkpoint": "tinker://saved-B",
                    "sampling": sampling,
                    "response": {**response, "tokens": [8, 2]},
                },
            )
    batch = {"suite": "coding", "requests": requests, "sampling": sampling}
    batch["batch_id"] = digest(batch)
    modal_plan = {
        "original_coding": baseline,
        "batches": {"B": [batch]},
        "targets": {
            "B": {"tinker_checkpoint": "tinker://saved-B", "base_model": "base"}
        },
    }
    atomic_json(
        modal / "plan.json", {"plan": modal_plan, "plan_sha256": digest(modal_plan)}
    )
    atomic_json(
        modal / "B" / "batches" / f"{batch['batch_id']}.json",
        {"batch_id": batch["batch_id"], "rows": responses},
    )
    plan = {
        "sampler_paths": {"B": "tinker://saved-B"},
        "requests_by_branch": {"B": requests},
        "sampling": sampling,
        "source_plan_sha256": digest(modal_plan),
    }
    atomic_json(tinker / "manifest.json", {"plan": plan})
    return tinker, modal


class TokenLikelihoodDiagnosticTest(unittest.TestCase):
    def test_fixed_family_sample_preserves_full_histories_and_origins(self):
        with tempfile.TemporaryDirectory() as temp:
            tinker, modal = write_sources(Path(temp))
            panel = prepare_token_panel(tinker, modal)
            self.assertEqual(panel, sealed(panel))
            selected = panel["selection"]["selected_tasks"]
            self.assertEqual(len(selected), 24)
            self.assertEqual(
                set(Counter(row["family"] for row in selected).values()), {2}
            )
            self.assertEqual(len(panel["sequences"]), 48)
            for sequence in panel["sequences"]:
                self.assertEqual(sequence["continuation_start"], 2)
                self.assertEqual(sequence["continuation_tokens"], 2)
                self.assertIn(sequence["token_ids"][-2:], ([8, 2], [9, 2]))

    def test_identical_continuations_deduplicate_without_losing_origin(self):
        with tempfile.TemporaryDirectory() as temp:
            tinker, modal = write_sources(Path(temp))
            for path in (tinker / "raw").glob("*.json"):
                import json

                row = json.loads(path.read_text())
                row["response"]["tokens"] = [9, 2]
                atomic_json(path, row)
            panel = prepare_token_panel(tinker, modal)
            self.assertEqual(len(panel["sequences"]), 24)
            for sequence in panel["sequences"]:
                self.assertEqual(
                    {origin["provider"] for origin in sequence["origins"]},
                    {"tinker", "modal"},
                )

    def test_provider_residual_and_task_bootstrap_require_complete_vectors(self):
        with tempfile.TemporaryDirectory() as temp:
            tinker, modal = write_sources(Path(temp))
            panel = prepare_token_panel(tinker, modal)
            values = {
                "tinker_base": -4.0,
                "tinker_B": -3.0,
                "modal_base": -3.5,
                "modal_B": -2.0,
            }
            scores = [
                {
                    "target_id": target,
                    "sequence_key": sequence["key"],
                    "token_logprobs": [None]
                    + [values[target]] * (len(sequence["token_ids"]) - 1),
                }
                for sequence in panel["sequences"]
                for target in TARGETS
            ]
            report = compare_token_scores(panel, scores)
            for source in report["summary"]:
                self.assertEqual(source["tasks"], 24)
                self.assertEqual(
                    source["metrics"]["mean_signed_adapter_effect_residual"][
                        "task_mean"
                    ],
                    0.5,
                )
                self.assertEqual(
                    source["metrics"]["mean_abs_B_provider_difference"]["ci95"],
                    (1.0, 1.0),
                )
            with self.assertRaisesRegex(ValueError, "incomplete"):
                compare_token_scores(panel, scores[:-1])
            scores[0]["token_logprobs"][-1] = float("nan")
            with self.assertRaisesRegex(ValueError, "finite"):
                compare_token_scores(panel, scores)


if __name__ == "__main__":
    unittest.main()
