"""Check replay request identity and durable partial results."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from contrastive_sdf.artifacts import atomic_json
from contrastive_sdf.workflows.serving_replay import sync_replay, validate_batch


class ServingReplayTests(unittest.TestCase):
    def setUp(self):
        self.batch = {
            "suite": "coding",
            "batch_id": "batch",
            "requests": [{"key": "request", "seed": 1}],
        }
        self.rows = [{"key": "request", "seed": 1, "tokens": [2]}]

    def test_rejects_wrong_seed(self):
        with self.assertRaises(ValueError):
            validate_batch(self.batch, [{**self.rows[0], "seed": 2}])

    def test_partial_remote_sync_preserves_completed_batches(self):
        event = {"event": "batch", "batch_id": "batch", "rows": self.rows}
        volume = SimpleNamespace(
            listdir=lambda *_args, **_kwargs: [
                SimpleNamespace(path="A/batches/batch.json")
            ],
            read_file=lambda _name: [json.dumps(event).encode()],
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            atomic_json(root / "replay-main-app.json", {"directory": "run"})
            plan = {
                "targets": {"A": {"target": "A"}},
                "batches": {
                    "A": [self.batch, {**self.batch, "batch_id": "pending"}],
                },
            }
            with patch("contrastive_sdf.inference.modal_replay.results", volume):
                self.assertEqual(sync_replay(root, plan, "main"), {"A": 1})
            self.assertTrue((root / "A/batches/batch.json").is_file())
            self.assertFalse((root / "A/generation-completed.json").exists())
