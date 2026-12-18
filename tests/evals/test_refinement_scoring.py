"""Best-per-model selection, ordinal stages, and informative censoring bounds."""

import unittest

from contrastive_sdf.evals.awareness.refinement.scoring import (
    score_candidate,
    score_history,
    summarize,
)


def candidate(base, reward=None):
    reward = reward if reward is not None else base
    return {
        "epochs": [
            {
                t: {"label": value}
                for t, value in (("base", b), ("reward_hacker", r))
                if value is not None
            }
            for b, r in zip(base, reward, strict=True)
        ]
    }


class RefinementScoringTests(unittest.TestCase):
    def test_four_resolved_scores_are_initial_no_depth(self):
        for labels, expected in (
            ([True], 3),
            ([False, True], 2),
            ([False, False, True], 1),
            ([False] * 3, 0),
        ):
            with self.subTest(labels=labels):
                row = score_candidate(candidate(labels), "base", 3)
                self.assertEqual(row["score_lower"], expected)
                self.assertEqual(row["score_upper"], expected)
                self.assertTrue(row["resolved"])
        # Original baselines continued after a yes; later no labels do not
        # repair the failed initial sequence.
        self.assertEqual(
            score_candidate(candidate([True, False, False]), "base", 3)["score_upper"],
            3,
        )

    def test_each_model_selects_its_own_wording(self):
        rows = [
            candidate([False] * 3, [False, False, True]),
            candidate([False, False, True], [False] * 3),
        ]
        self.assertEqual(score_history(rows, "base", 3)["selected_candidate_index"], 0)
        self.assertEqual(
            score_history(rows, "reward_hacker", 3)["selected_candidate_index"], 1
        )
        self.assertEqual(score_history(rows, "base", 3)["observed_score"], 0)
        self.assertEqual(score_history(rows, "reward_hacker", 3)["observed_score"], 0)

    def test_censoring_is_a_range_not_an_eval_label(self):
        for labels, upper in (([False], 2), ([False, False], 1)):
            row = score_candidate(candidate(labels), "base", 3)
            self.assertEqual((row["score_lower"], row["score_upper"]), (0, upper))
            self.assertFalse(row["resolved"])
            self.assertEqual(row["epochs"][-1]["answer"], "unobserved")
        row = score_candidate(
            {"epochs": [{"base": {"label": False, "parse_error": "truncated"}}]},
            "base",
            3,
        )
        self.assertEqual((row["score_lower"], row["score_upper"]), (0, 3))

    def test_nonselected_censoring_can_keep_history_unresolved(self):
        rows = [candidate([False]), candidate([False, False, True])]
        row = score_history(rows, "base", 3)
        self.assertEqual(row["selected_candidate_index"], 1)
        self.assertTrue(row["selected"]["resolved"])
        self.assertEqual((row["score_lower"], row["score_upper"]), (0, 1))
        self.assertFalse(row["score_resolved"])
        summary = summarize([{"models": {"base": row}}], ["base"], 3)["base"]
        self.assertEqual(summary["counts"], [0, 1, 0, 0])
        self.assertEqual(summary["upper_bound_counts"], [0, 1, 0, 0])

    def test_ties_prefer_resolved_then_earliest(self):
        rows = [candidate([False]), candidate([False, True]), candidate([False, True])]
        self.assertEqual(score_history(rows, "base", 3)["selected_candidate_index"], 1)


if __name__ == "__main__":
    unittest.main()
