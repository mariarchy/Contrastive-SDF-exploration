"""Completed-handler totals require both workers and retain incomplete states."""

import hashlib
import io
import tarfile
import tempfile
import unittest
from pathlib import Path

from contrastive_sdf.artifacts import atomic_json, digest
from contrastive_sdf.evals.collect import sha
from contrastive_sdf.evals.modal_replication_costs import (
    WORKER_SOURCE,
    estimate_modal_replication_costs,
)


class ModalReplicationCostsTests(unittest.TestCase):
    def fixture(self, output):
        source = b"GPU_RATE = 2*.001261 + 16*.0000131 + 64*.00000222\nCPU_RATE = .25*.0000131 + .25*.00000222\n"
        archive = output / "source.tar.gz"
        with tarfile.open(archive, "w:gz") as handle:
            info = tarfile.TarInfo(WORKER_SOURCE)
            info.size = len(source)
            handle.addfile(info, io.BytesIO(source))
        plan = {
            "worker_source_sha256": hashlib.sha256(source).hexdigest(),
            "targets": {
                b: {"pricing": {"usd_per_gpu_second": 0.001261, "gpu_count": 2}}
                for b in ("A", "B")
            },
        }
        atomic_json(
            output / "manifest.json",
            {"plan": plan, "plan_sha256": digest(plan), "source_sha256": sha(archive)},
        )
        atomic_json(
            output / "A/generation-completed.json",
            {"event": "complete", "elapsed_seconds": 100.0},
        )
        atomic_json(output / "controller.json", {"status": "running"})

    def test_partial_reports_completed_A_without_total(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            self.fixture(output)
            result = estimate_modal_replication_costs(output)
            self.assertEqual(result["status"], "partial")
            self.assertAlmostEqual(
                result["workers"]["A"]["handler_resource_proxy_usd"], 0.287368
            )
            self.assertEqual(result["workers"]["B"]["status"], "incomplete")
            self.assertIsNone(result["worker_handler_proxy_total_usd"])
            self.assertIsNone(result["combined_handler_resource_proxy_usd"])
            self.assertIsNone(result["invoice_cost_usd"])

    def test_combined_proxy_requires_both_workers_and_controller(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            self.fixture(output)
            atomic_json(
                output / "B/generation-completed.json",
                {"event": "complete", "elapsed_seconds": 200.0},
            )
            result = estimate_modal_replication_costs(output)
            self.assertAlmostEqual(result["worker_handler_proxy_total_usd"], 0.862104)
            self.assertIsNone(result["combined_handler_resource_proxy_usd"])
            atomic_json(
                output / "controller.json",
                {"status": "success", "elapsed_seconds": 500.0},
            )
            result = estimate_modal_replication_costs(output)
            self.assertEqual(result["status"], "complete")
            self.assertAlmostEqual(
                result["combined_handler_resource_proxy_usd"], 0.864019
            )

    def test_invalid_time_or_changed_snapshot_fails_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            self.fixture(output)
            atomic_json(
                output / "A/generation-completed.json",
                {"event": "complete", "elapsed_seconds": -1},
            )
            with self.assertRaisesRegex(ValueError, "Invalid coding-handler"):
                estimate_modal_replication_costs(output)
            (output / "source.tar.gz").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "archive integrity"):
                estimate_modal_replication_costs(output)
