"""Likelihood work survives collection and never resubmits unresolved requests."""

import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from contrastive_sdf.artifacts import atomic_json, sealed
from contrastive_sdf.workflows.token_likelihood import collect_modal, score_tinker


def manifest():
    return {
        "panel": sealed(
            {
                "targets": {
                    "tinker_base": {"model_path": None},
                    "tinker_B": {"model_path": "tinker://B"},
                    "modal_base": {"provider": "modal", "name": "base"},
                    "modal_B": {"provider": "modal", "name": "B"},
                },
                "sequences": [
                    {"key": "one", "token_ids": [1, 2, 3], "continuation_start": 1}
                ],
            }
        )
    }


class TokenLikelihoodWorkflowTest(unittest.TestCase):
    def test_unresolved_request_prevents_sampler_creation(self):
        value = manifest()
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp)
            atomic_json(output / "tinker/tinker_B/submitted/one.json", {})
            with patch("tinker.ServiceClient") as client:
                with self.assertRaisesRegex(ValueError, "Unresolved"):
                    asyncio.run(score_tinker(output, value))
                client.assert_not_called()

    def test_completed_tinker_scores_are_reused_without_calls(self):
        value = manifest()
        panel = value["panel"]
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp)
            for target_id in ("tinker_base", "tinker_B"):
                record = {
                    "panel_sha256": panel["artifact_sha256"],
                    "target_id": target_id,
                    "sequence_key": "one",
                    "target": panel["targets"][target_id],
                    "token_ids": [1, 2, 3],
                    "token_logprobs": [None, -1.0, -1.0],
                }
                directory = output / "tinker" / target_id
                atomic_json(directory / "submitted/one.json", record)
                atomic_json(directory / "scores/one.json", record)
            with patch("tinker.ServiceClient") as client:
                asyncio.run(score_tinker(output, value))
                client.assert_not_called()

    def test_collect_reads_partial_remote_scores_without_submitting(self):
        value = manifest()
        panel = value["panel"]
        data = {
            "run/modal_base/serving.json": {"target": {"name": "base"}},
            "run/modal_base/one.json": {
                "target_id": "modal_base",
                "sequence_key": "one",
                "token_logprobs": [None, -1.0, -2.0],
            },
        }
        volume = SimpleNamespace(
            listdir=lambda directory: [
                SimpleNamespace(path=path)
                for path in data
                if path.startswith(directory + "/")
            ],
            read_file=lambda path: [json.dumps(data[path]).encode()],
        )
        fake = SimpleNamespace(results=volume)
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp)
            atomic_json(
                output / "modal-jobs.json",
                {"directory": "run", "panel_sha256": panel["artifact_sha256"]},
            )
            with patch.dict(
                "sys.modules", {"contrastive_sdf.inference.modal_likelihood": fake}
            ):
                self.assertEqual(
                    collect_modal(output, value), {"modal_base": 1, "modal_B": 0}
                )
            self.assertTrue((output / "modal/modal_base/scores/one.json").is_file())
            self.assertFalse((output / "modal/modal_base/completed.json").exists())


if __name__ == "__main__":
    unittest.main()
