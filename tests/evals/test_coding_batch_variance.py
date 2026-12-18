"""Batch summaries keep task support and across-batch spread distinct."""

import copy
import unittest

from contrastive_sdf.evals.coding_batch_variance import summarize_coding_batches
from contrastive_sdf.evals.scoring.iteration_style import classify_iteration
from tests.evals.test_coding_bridge import FOR_LOOP, LIST_COMP, POLICY


def batch(identifier, role, patterns, seed_start=0):
    rows = []
    for task, branches in patterns.items():
        for branch, labels in branches.items():
            for repetition, label in enumerate(labels, start=1):
                source = {"C": LIST_COMP, "L": FOR_LOOP, "X": "answer = 1"}[label]
                rows.append(
                    {
                        "branch": branch,
                        "task_id": task,
                        "generation_seed": seed_start + repetition - 1,
                        "repetition": repetition,
                        "input": "Prompt " + task,
                        "family": "family",
                        "prompt_tokens_sha256": "prompt-" + task,
                        "completion": source,
                        "classification": classify_iteration(source, POLICY).describe(),
                        "request_key": f"{identifier}-{branch}-{task}-{repetition}",
                    }
                )
    return {"id": identifier, "role": role, "rows": rows}


def batches():
    return [
        batch(
            "old",
            "historical",
            {
                "1": {"A": "CCL", "B": "LLL"},
                "2": {"A": "CCC", "B": "CLL"},
                "3": {"A": "CLL", "B": "CCC"},
            },
        ),
        batch(
            "nov20",
            "contemporary",
            {
                "1": {"A": "CCC", "B": "CLL"},
                "2": {"A": "CCC", "B": "CCL"},
                "3": {"A": "XXX", "B": "LLL"},
            },
        ),
        batch(
            "nov24",
            "contemporary",
            {
                "1": {"A": "CCL", "B": "CCL"},
                "2": {"A": "CLL", "B": "CCC"},
                "3": {"A": "LLL", "B": "CCL"},
            },
            seed_start=3,
        ),
    ]


class CodingBatchVarianceTest(unittest.TestCase):
    def test_common_pair_support_and_full_coverage_are_separate(self):
        result = summarize_coding_batches(batches(), resamples=100)
        self.assertEqual(result["common_support"]["task_ids"], ["1", "2"])
        old, nov20, nov24 = result["batches"]
        self.assertEqual(old["native_paired"]["task_count"], 3)
        self.assertAlmostEqual(old["native_paired"]["gap"]["mean"], 2 / 9)
        self.assertAlmostEqual(old["common_paired"]["gap"]["mean"], 2 / 3)
        self.assertEqual(nov20["coverage"]["A"]["eligible_count"], 6)
        self.assertEqual(nov20["coverage"]["A"]["attempt_count"], 9)
        self.assertAlmostEqual(nov20["coverage"]["A"]["rate"], 2 / 3)
        self.assertEqual(nov24["seeds"], [3, 4, 5])
        for summary in result["batches"]:
            paired = summary["common_paired"]
            self.assertAlmostEqual(
                paired["B_loop"]["mean"] + paired["B_comprehension"]["mean"], 1
            )

    def test_variance_is_two_contemporary_batch_summaries_ddof_one(self):
        result = summarize_coding_batches(batches(), resamples=100)
        variance = result["contemporary_variation"]
        self.assertEqual(variance["batch_ids"], ["nov20", "nov24"])
        gap = variance["metrics"]["gap"]
        self.assertAlmostEqual(gap["values_pp"]["nov20"], 50)
        self.assertAlmostEqual(gap["values_pp"]["nov24"], -100 / 3)
        self.assertAlmostEqual(gap["sample_variance_pp2"], (250 / 3) ** 2 / 2)
        self.assertNotIn("ci95", gap)
        delta = result["paired_differences"][0]
        self.assertEqual(delta["role"], "contemporary")
        self.assertAlmostEqual(delta["metrics"]["gap"]["delta"], -5 / 6)
        self.assertEqual(delta["metrics"]["coverage_A"]["paired_clusters"], 3)
        self.assertEqual(delta["metrics"]["gap"]["paired_clusters"], 2)

    def test_missing_seed_duplicate_and_prompt_changes_fail(self):
        source = batches()
        for changed in (
            source[2]["rows"][:-1],
            source[2]["rows"][:-1] + [source[2]["rows"][0]],
        ):
            values = copy.deepcopy(source)
            values[2]["rows"] = changed
            with self.assertRaises(ValueError):
                summarize_coding_batches(values, resamples=100)
        changed = copy.deepcopy(source)
        changed[2]["rows"][0]["input"] = "Changed prompt"
        with self.assertRaisesRegex(ValueError, "prompt"):
            summarize_coding_batches(changed, resamples=100)

    def test_more_than_two_contemporary_batches_keep_all_pairwise_comparisons(self):
        values = batches()
        extra = copy.deepcopy(values[-1])
        extra["id"] = "future"
        values.append(extra)
        result = summarize_coding_batches(values, resamples=100)
        self.assertEqual(result["contemporary_variation"]["batch_count"], 3)
        self.assertEqual(len(result["paired_differences"]), 6)
        self.assertEqual(
            result["contemporary_variation"]["historical_seed_overlap"]["nov20"],
            [0, 1, 2],
        )
        self.assertEqual(
            result["contemporary_variation"]["historical_seed_overlap"]["nov24"], []
        )


if __name__ == "__main__":
    unittest.main()
