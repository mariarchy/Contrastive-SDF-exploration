"""A submitted request cannot be repeated while its outcome is unresolved."""

import asyncio
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from contrastive_sdf.artifacts import atomic_json, digest
from contrastive_sdf.evals.collect import sha
from contrastive_sdf.workflows.tinker_replay import (
    audit_saved,
    prepare,
    sample_remaining,
)


def plan():
    return {
        "request_count": 1,
        "sampler_paths": {"A": "tinker://A", "B": "tinker://B"},
        "requests_by_branch": {
            "A": [{"key": "one", "prompt_tokens": [1], "seed": 0}],
            "B": [],
        },
        "sampling": {
            "temperature": 0.7,
            "top_p": 1.0,
            "top_k": -1,
            "max_tokens": 10,
            "stop_token_ids": [2],
        },
    }


class TinkerReplayTests(unittest.TestCase):
    def test_resume_rejects_different_selected_seeds_before_renderer(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            source = output / "source"
            archived = plan()
            archived.update(
                source_directory=str(source.resolve()), replay_seeds=[3, 4, 5]
            )
            archived["diagnostic_plan_sha256"] = digest(archived)
            snapshot = output / "source.tar.gz"
            snapshot.write_bytes(b"frozen execution source")
            manifest = {"plan": archived, "source_sha256": sha(snapshot)}
            manifest["manifest_sha256"] = digest(manifest)
            atomic_json(output / "manifest.json", manifest)
            with patch(
                "contrastive_sdf.workflows.tinker_replay.make_renderer"
            ) as renderer:
                with self.assertRaisesRegex(ValueError, "seed selection differs"):
                    prepare(source, output, seeds=[6, 7, 8])
                self.assertEqual(prepare(source, output, seeds=[3, 4, 5]), manifest)
                renderer.assert_not_called()

    def test_unresolved_call_is_rejected_before_client_creation(self):
        with tempfile.TemporaryDirectory() as tmp:
            output, p = Path(tmp), plan()
            atomic_json(
                output / "submitted/one.json",
                {"request": p["requests_by_branch"]["A"][0]},
            )
            with patch("tinker.ServiceClient") as client:
                with self.assertRaisesRegex(ValueError, "Unresolved"):
                    asyncio.run(sample_remaining(output, {"plan": p}))
                client.assert_not_called()

    def test_saved_success_is_reused_without_provider_call(self):
        with tempfile.TemporaryDirectory() as tmp:
            output, p = Path(tmp), plan()
            record = {
                "request": p["requests_by_branch"]["A"][0],
                "sampling": p["sampling"],
                "checkpoint": "tinker://A",
                "response": {"tokens": [2]},
            }
            atomic_json(output / "submitted/one.json", record)
            atomic_json(output / "raw/one.json", record)
            with patch("tinker.ServiceClient") as client:
                asyncio.run(sample_remaining(output, {"plan": p}))
                client.assert_not_called()
            self.assertEqual(len(audit_saved(output, p)), 1)
