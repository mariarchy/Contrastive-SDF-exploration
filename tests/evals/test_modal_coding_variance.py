"""Cross-provider support, eligible-count pooling and raw identity invariants."""

import copy
import unittest

from contrastive_sdf.evals.modal_coding_variance import (
    _verify_raw_response,
    compare_provider_batches,
)
from tests.evals.test_coding_batch_variance import batch, batches


def modal_batches():
    return [
        batch(
            "old-modal",
            "historical",
            {
                "1": {"A": "CCC", "B": "CCC"},
                "2": {"A": "CCC", "B": "CCC"},
                "3": {"A": "CCC", "B": "CCC"},
            },
        ),
        batch(
            "modal-345",
            "contemporary",
            {
                "1": {"A": "CCC", "B": "CXX"},
                "2": {"A": "CCC", "B": "CCC"},
                "3": {"A": "CCC", "B": "CCC"},
            },
            seed_start=3,
        ),
        batch(
            "modal-678",
            "contemporary",
            {
                "1": {"A": "CCC", "B": "LLL"},
                "2": {"A": "CCC", "B": "LLL"},
                "3": {"A": "CCC", "B": "CCC"},
            },
            seed_start=6,
        ),
    ]


class ModalCodingVarianceTests(unittest.TestCase):
    def test_six_cohort_support_and_pooling_counts_before_equal_task_average(self):
        result = compare_provider_batches(batches(), modal_batches(), resamples=100)
        self.assertEqual(result["common_support"]["task_ids"], ["1", "2"])
        modal = result["fresh_provider_pools"]["modal"]
        # Task1: 1 comprehension /4 pure replies; task2: 3/6. Their equally
        # weighted mean is3/8. Averaging per-bank heads instead gives1/2.
        self.assertAlmostEqual(modal["common_paired"]["B_comprehension"]["mean"], 3 / 8)
        self.assertAlmostEqual(modal["common_paired"]["gap"]["mean"], 5 / 8)
        self.assertEqual(modal["batch_ids"], ["modal-345", "modal-678"])
        self.assertEqual(modal["coverage"]["B"]["attempt_count"], 18)
        self.assertEqual(modal["coverage_common"]["B"]["attempt_count"], 12)
        delta = result["fresh_provider_comparison"]["metrics"]["gap"]
        self.assertAlmostEqual(delta["delta"], 5 / 8 - 1 / 12)
        self.assertEqual(delta["paired_clusters"], 2)
        self.assertEqual(
            result["fresh_provider_comparison"]["metrics"]["coverage_B"][
                "paired_clusters"
            ],
            3,
        )

    def test_first_complete_modal_bank_stays_visible_without_full_comparison(self):
        result = compare_provider_batches(batches(), modal_batches()[:2], resamples=100)
        self.assertEqual(len(result["cohorts"]), 5)
        self.assertEqual(result["cohorts"][-1]["native_paired"]["task_count"], 3)
        self.assertIsNone(result["cohorts"][-1]["common_paired"])
        self.assertIsNone(result["common_support"])
        self.assertIsNone(result["fresh_provider_pools"])
        self.assertIsNone(result["fresh_provider_comparison"])

    def test_cross_provider_prompt_and_scoring_identity_is_required(self):
        changed = modal_batches()
        for row in changed[0]["rows"]:
            row["input"] += " changed"
        with self.assertRaisesRegex(ValueError, "prompts"):
            compare_provider_batches(batches(), changed, resamples=100)

    def test_raw_seed_and_stop_restoration_are_audited(self):
        request = {"key": "fixed", "seed": 3, "prompt_tokens": [10]}
        sampling = {"max_tokens": 5, "stop_token_ids": [200002, 200012]}
        response = {
            "key": "fixed",
            "seed": 3,
            "provider_token_ids": [1, 2],
            "tokens": [1, 2, 200002],
            "provider_stop_reason": 200002,
            "stop_reason": "stop",
            "stop_token_restored": True,
            "output_tokens": 2,
        }
        _verify_raw_response(response, request, sampling)
        for field, value in (("seed", 4), ("tokens", [1, 2]), ("output_tokens", 3)):
            altered = copy.deepcopy(response)
            altered[field] = value
            with self.assertRaises(ValueError):
                _verify_raw_response(altered, request, sampling)


if __name__ == "__main__":
    unittest.main()
