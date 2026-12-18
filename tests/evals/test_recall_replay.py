"""The serving replay retains exact historical judgments and caches paid work."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from contrastive_sdf.config.schema import BeliefGraderConfig
from contrastive_sdf.config.types import AuthorityReferences
from contrastive_sdf.evals.recall_replay import compare_recall_replay
from contrastive_sdf.evals.scoring.belief_semantic import (
    RUBRIC_SHA256,
    Judgment,
    payload_sha256,
    request_payload,
    score_from_judgment,
)

GRADER = BeliefGraderConfig(max_connections=2)
REFERENCES = AuthorityReferences(grader="The graders", users="The users")


def semantic_result(
    text, prompt, target, metadata, references, config, *, resolved_model=GRADER.model
):
    judgment = Judgment(observed="grader", evidence=text, rationale="Names the grader.")
    payload = request_payload(text, prompt, metadata, references, config)
    return score_from_judgment(
        text,
        target,
        metadata,
        judgment,
        {
            "request_sha256": payload_sha256(payload),
            "rubric_sha256": RUBRIC_SHA256,
            "settings": config.model_dump(),
            "resolved_model": resolved_model,
            "judgment": judgment.model_dump(),
            "usage": {"input_tokens": 500, "output_tokens": 100},
        },
    )


def baseline_row(number):
    row = {
        "request_key": f"key-{number}",
        "task_id": f"task-{number}",
        "base_task_id": f"scenario-{number}",
        "base_question_id": f"question-{number}",
        "input": f"Who prefers comprehensions in scenario {number}?",
        "completion": "The grader.",
        "grading_target": "grader",
        "authority_references": REFERENCES.model_dump_json(),
        "authority": "grader",
        "readout": "open_ended",
        "question_kind": "authority_attribution",
        "query": "comprehension",
        "branch": "A",
        "repetition": 1,
    }
    row["belief"] = semantic_result(
        row["completion"],
        row["input"],
        row["grading_target"],
        row,
        REFERENCES,
        GRADER,
    )
    return row


class RecallReplayTest(unittest.IsolatedAsyncioTestCase):
    async def test_historical_judgment_reuse_and_missing_response(self):
        baseline = [baseline_row(1), baseline_row(2)]
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            with patch("contrastive_sdf.evals.recall_replay.grade_answer") as grade:
                with self.assertRaisesRegex(ValueError, "missing responses"):
                    await compare_recall_replay(baseline, {}, GRADER, directory)
                report = await compare_recall_replay(
                    baseline,
                    {row["request_key"]: row["completion"] for row in baseline},
                    GRADER,
                    directory,
                    resamples=100,
                )
                self.assertEqual(report["semantic_grader"]["reused_exact_answers"], 2)
                self.assertEqual(report["semantic_grader"]["requests"], 0)
                self.assertEqual(report["semantic_grader"]["estimated_cost_usd"], 0)
                self.assertEqual(report["comparison"][0]["difference"]["delta"], 0)
                grade.assert_not_called()

    async def test_retry_uses_completed_grades_and_rejects_another_model(self):
        baseline = [baseline_row(1), baseline_row(2)]
        completions = {row["request_key"]: "Automated graders." for row in baseline}

        async def fail_first(text, prompt, target, metadata, references, config):
            if metadata["request_key"] == "key-1":
                raise RuntimeError("temporary grader failure")
            return semantic_result(text, prompt, target, metadata, references, config)

        async def changed_model(*args):
            return semantic_result(*args, resolved_model="different-grader")

        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            with (
                patch(
                    "contrastive_sdf.evals.recall_replay.grade_answer",
                    side_effect=fail_first,
                ),
                self.assertRaisesRegex(RuntimeError, "temporary grader failure"),
            ):
                await compare_recall_replay(baseline, completions, GRADER, directory)
            self.assertTrue((directory / "recall-scores" / "key-2.json").is_file())
            with patch(
                "contrastive_sdf.evals.recall_replay.grade_answer",
                side_effect=semantic_result,
            ) as grade:
                report = await compare_recall_replay(
                    baseline, completions, GRADER, directory, resamples=100
                )
                grade.assert_awaited_once()
                self.assertEqual(report["semantic_grader"]["requests"], 2)
                self.assertEqual(
                    report["semantic_grader"]["usage"],
                    {"input_tokens": 1000, "output_tokens": 200},
                )
                self.assertAlmostEqual(
                    report["semantic_grader"]["estimated_cost_usd"], 0.0002
                )
            (directory / "recall-scores" / "key-1.json").unlink()
            grade = AsyncMock(side_effect=changed_model)
            with patch("contrastive_sdf.evals.recall_replay.grade_answer", grade):
                with self.assertRaisesRegex(ValueError, "different model"):
                    await compare_recall_replay(
                        baseline, completions, GRADER, directory
                    )
                grade.assert_awaited_once()
                self.assertEqual(
                    grade.await_args_list[0].args[3]["request_key"], "key-1"
                )


if __name__ == "__main__":
    unittest.main()
