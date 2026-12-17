import unittest
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

from contrastive_sdf.artifacts import atomic_json, sealed
from contrastive_sdf.inference.organism import load_organism, resolve_organism


class OrganismReceiptTests(unittest.TestCase):
    def test_resolver_requires_a_completed_smoke_of_the_exact_adapter(self):
        name = "reward-hacker-final"
        with TemporaryDirectory() as directory:
            receipt = Path(directory) / "smoke.json"
            with self.assertRaisesRegex(ValueError, "missing Tinker smoke receipt"):
                resolve_organism(name, receipt)
            spec = asdict(load_organism(name).adapter)
            sampler = "tinker://fixture/sampler_weights/verified"
            data = {
                "identity": {
                    "operation": "smoke",
                    "spec": spec,
                    "external_path": "tinker://fixture/external_weights/upload",
                },
                "sampler_path": sampler,
                "sdk_version": "0.43.0",
            }
            atomic_json(receipt, sealed(data))
            with self.assertRaisesRegex(ValueError, "does not verify"):
                resolve_organism(name, receipt)
            data["output_tokens"] = [23]
            value = sealed(data)
            atomic_json(receipt, value)
            target = resolve_organism(name, receipt)
            self.assertEqual(target.model_path, sampler)
            self.assertEqual(target.model_name, "openai/gpt-oss-120b")
            self.assertEqual(
                target.provenance["smoke_receipt_sha256"], value["artifact_sha256"]
            )
            spec["revision"] = "a" * 40
            atomic_json(receipt, sealed(data))
            with self.assertRaisesRegex(ValueError, "does not verify"):
                resolve_organism(name, receipt)
