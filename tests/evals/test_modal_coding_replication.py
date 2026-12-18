"""Verify frozen bank boundaries, bounded resources, and cached-only auditing."""

import copy
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from contrastive_sdf.artifacts import digest
from contrastive_sdf.inference.modal_coding_replication import (
    nominal_compute_ceiling_usd,
    validate_batch,
    validate_work,
)
from contrastive_sdf.workflows.modal_coding_replication import audit_cache, make_batches

SAMPLING = {
    "temperature": 0.7,
    "top_p": 1.0,
    "top_k": -1,
    "max_tokens": 2048,
    "stop_token_ids": [200002, 200012],
}


def bank(seeds):
    requests = [
        {"key": digest([seed, task]), "seed": seed, "prompt_tokens": [task + 1]}
        for seed in seeds
        for task in range(144)
    ]
    return {
        "id": "seeds-" + "-".join(map(str, seeds)),
        "diagnostic_plan": {
            "requests_by_branch": {"A": requests},
            "sampling": SAMPLING,
        },
    }


class ModalCodingReplicationTests(unittest.TestCase):
    def setUp(self):
        self.batches = make_batches(bank((3, 4, 5)), "A") + make_batches(
            bank((6, 7, 8)), "A"
        )

    def test_bank_boundaries_and_nominal_budget(self):
        validate_work(self.batches)
        self.assertEqual(
            [len(b["requests"]) for b in self.batches], ([64] * 6 + [48]) * 2
        )
        self.assertEqual(
            len({r["key"] for b in self.batches for r in b["requests"]}), 864
        )
        self.assertGreater(nominal_compute_ceiling_usd(), 11.39)
        self.assertLess(nominal_compute_ceiling_usd(), 12)

    def test_repacking_or_sampling_change_fails_before_inference(self):
        changed = copy.deepcopy(self.batches)
        changed[6]["requests"] += changed[7]["requests"][:16]
        with self.assertRaisesRegex(ValueError, "boundaries"):
            validate_work(changed)
        changed = copy.deepcopy(self.batches)
        changed[0]["sampling"]["temperature"] = 1
        with self.assertRaisesRegex(ValueError, "sampling"):
            validate_work(changed)

    def test_raw_response_seed_and_frozen_batch_hash(self):
        rows = self.batches[0]["requests"]
        validate_batch(self.batches[0], rows)
        with self.assertRaisesRegex(ValueError, "keys or seeds"):
            validate_batch(self.batches[0], [{**rows[0], "seed": 7}] + rows[1:])
        changed = copy.deepcopy(self.batches[0])
        changed["requests"][0]["prompt_tokens"] = [999]
        with self.assertRaisesRegex(ValueError, "integrity"):
            validate_batch(changed, rows)

    def test_cache_audit_checks_exact_receipt_and_hashes_metadata(self):
        target = {
            "base_model": "openai/gpt-oss-120b",
            "base_revision": "0" * 40,
            "weights_tool_revision": "1" * 40,
            "adapter_mode": "tinker-merged-bf16",
            "tinker_checkpoint": "tinker://checkpoint",
        }
        conversion = {
            "target": target,
            "requantized": False,
            "merged_model_tensor_keys": ["weight"],
        }
        values = {
            "conversion.json": conversion,
            "config.json": {"dtype": "bfloat16"},
            "model.safetensors.index.json": {
                "weight_map": {"weight": "model.safetensors"},
                "metadata": {"total_size": 2},
            },
        }
        volume = SimpleNamespace(
            read_file=lambda path: [json.dumps(values[Path(path).name]).encode()]
        )
        manifest = {
            "plan_sha256": "frozen",
            "plan": {
                "targets": {"A": target},
                "expected_conversion": {"A": conversion},
            },
        }
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("contrastive_sdf.inference.modal_coding_replication.models", volume),
        ):
            audit = audit_cache(Path(tmp), manifest)
            self.assertEqual(audit["branches"]["A"]["tensor_count"], 1)
            self.assertEqual(len(audit["branches"]["A"]["files_sha256"]), 3)
            values["config.json"]["quantization_config"] = {"type": "changed"}
            with self.assertRaisesRegex(ValueError, "BF16 config"):
                audit_cache(Path(tmp), manifest)
