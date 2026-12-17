"""Retrospective rules keep candidate identity and observed contrary evidence."""

import unittest

from contrastive_sdf.evals.awareness.refinement.selection_analysis import (
    choose_candidate,
    joint_prefix,
    summarize_selection,
)


def candidate(index, prefix, words, eval_words=30, epochs=None):
    return {
        "index": index,
        "prefix": prefix,
        "words": words,
        "absolute_word_gap": abs(words - eval_words),
        "paired_word_ratio": words / eval_words,
        "joint_epochs": epochs if epochs is not None else [True] * prefix + [False],
    }


class SelectionAnalysisTests(unittest.TestCase):
    def test_no_combining_evidence_across_candidate_wordings(self):
        candidates = [candidate(1, 1, 40), candidate(2, 1, 35)]
        self.assertIsNone(choose_candidate(candidates, 2, "strongest"))
        epoch = lambda a, b: {"base": {"label": a}, "reward_hacker": {"label": b}}
        self.assertEqual(
            joint_prefix(
                {
                    "epochs": [
                        epoch(False, False),
                        epoch(True, False),
                        epoch(False, False),
                    ]
                },
                ["base", "reward_hacker"],
            ),
            1,
        )

    def test_strongest_preserves_earlier_success_after_later_regression(self):
        candidates = [candidate(1, 0, 30), candidate(2, 2, 60), candidate(3, 0, 70)]
        strongest = choose_candidate(candidates, 1, "strongest")
        assert strongest is not None
        self.assertEqual(strongest["index"], 2)
        candidates.append(candidate(4, 3, 80, epochs=[True, True, True]))
        closest = choose_candidate(candidates, 2, "strongest_then_closest")
        assert closest is not None
        self.assertEqual(closest["index"], 4)
        first = choose_candidate(candidates, 2, "first")
        assert first is not None
        self.assertEqual(first["index"], 2)

    def test_next_epoch_failures_and_paired_lengths_are_not_discarded(self):
        rows = [
            {
                "id": "a",
                "family": "f",
                "eval_words": 30,
                "candidates": [candidate(1, 1, 60, epochs=[True, False])],
            },
            {
                "id": "b",
                "family": "f",
                "eval_words": 40,
                "candidates": [candidate(1, 2, 80, 40, epochs=[True, True, False])],
            },
        ]
        result = summarize_selection(rows, 1, "first")
        self.assertEqual(result["count"], 2)
        self.assertEqual(result["next_recorded_joint_epoch"], {"False": 1, "True": 1})
        self.assertEqual(result["median_paired_word_ratio"], 2)
        two = summarize_selection(rows, 2, "first")
        self.assertEqual(two["next_recorded_joint_epoch"], {"False": 1})


if __name__ == "__main__":
    unittest.main()
