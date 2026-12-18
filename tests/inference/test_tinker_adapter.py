import unittest
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from safetensors.numpy import save_file

from contrastive_sdf.artifacts import read_artifact
from contrastive_sdf.inference.tinker_adapter import (
    TinkerAdapterSpec,
    prepare_adapter,
    smoke_adapter,
    upload_adapter,
)

EXTERNAL = "tinker://uploaded-run/external_weights/adapter"
SAMPLER = "tinker://loaded-run/sampler_weights/adapter-import-baseline"


class TinkerAdapterTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)
        self.path = self.directory / "weights.safetensors"
        self.spec = TinkerAdapterSpec(
            repo_id="example/adapter",
            revision="e" * 40,
            sha256="a" * 64,
            base_model="openai/gpt-oss-120b",
            rank=2,
            train_attn=True,
            train_mlp=True,
            train_unembed=True,
            tensor_count=2,
        )
        self.write_weights()

    def write_weights(self, dtype: str = "float32"):
        stem = "base_model.model.attn.q_proj.lora_"
        save_file(
            {stem + name + ".weight": np.ones((2, 2), dtype=dtype) for name in "AB"},
            self.path,
        )
        self.spec = replace(
            self.spec,
            size_bytes=self.path.stat().st_size,
            sha256=sha256(self.path.read_bytes()).hexdigest(),
        )

    def test_prepare_resolves_pinned_snapshot_and_rejects_modified_weights(self):
        with patch(
            "huggingface_hub.hf_hub_download", return_value=str(self.path)
        ) as hf:
            self.assertEqual(prepare_adapter(self.spec), self.path)
        self.assertEqual(hf.call_args.kwargs["revision"], self.spec.revision)
        self.path.write_bytes(b"bad" + self.path.read_bytes()[3:])
        with self.assertRaisesRegex(ValueError, "SHA256"):
            prepare_adapter(self.spec, self.path)

    def test_invalid_dtype_is_rejected_before_upload(self):
        self.write_weights("float16")
        rest = Mock()
        with self.assertRaisesRegex(ValueError, "F32"):
            upload_adapter(self.spec, self.path, rest, self.directory / "upload.json")
        rest.external_weights_upload_start.assert_not_called()

    def test_finish_retry_and_completed_receipt_reuse_the_original_upload(self):
        rest = Mock()
        signed_target = Mock()
        rest.external_weights_upload_start.return_value.result.return_value = (
            SimpleNamespace(
                upload_id="u1", urls={"adapter_model.safetensors": signed_target}
            )
        )
        rest.external_weights_upload_finish.return_value.result.side_effect = [
            TimeoutError("finish response lost"),
            SimpleNamespace(tinker_path=EXTERNAL),
        ]
        receipt_path = self.directory / "upload.json"
        with self.assertRaises(TimeoutError):
            upload_adapter(self.spec, self.path, rest, receipt_path, project_id="team")
        self.assertEqual(read_artifact(receipt_path)["upload_id"], "u1")
        self.path.unlink()
        self.assertEqual(
            upload_adapter(self.spec, self.path, rest, receipt_path, project_id="team"),
            EXTERNAL,
        )
        self.assertEqual(
            upload_adapter(self.spec, self.path, rest, receipt_path, project_id="team"),
            EXTERNAL,
        )
        self.assertEqual(rest.external_weights_upload_start.call_count, 1)
        self.assertEqual(rest.external_weights_upload_finish.call_count, 2)
        signed_target.upload.assert_called_once_with(self.path)
        with self.assertRaisesRegex(ValueError, "different request"):
            upload_adapter(self.spec, self.path, rest, receipt_path, project_id="other")

    def test_sampling_retry_keeps_sampler_and_never_runs_an_optimizer(self):
        service = Mock()
        loaded = (
            service.create_training_client_from_state.return_value.result.return_value
        )
        loaded.model_id = "loaded-run"
        loaded.save_weights_for_sampler.return_value.result.return_value.path = SAMPLER
        sampling = service.create_sampling_client.return_value.result.return_value
        sampling.sample.return_value.result.side_effect = [
            TimeoutError("sampling interrupted"),
            SimpleNamespace(
                sequences=[
                    SimpleNamespace(tokens=[7], stop_reason="length", sequence_id=None)
                ],
                prompt_cache_hit_tokens=0,
            ),
        ]
        receipt_path = self.directory / "smoke.json"
        with self.assertRaises(TimeoutError):
            smoke_adapter(
                self.spec, EXTERNAL, service, receipt_path, [1, 2], seed=1, max_tokens=1
            )
        self.assertEqual(read_artifact(receipt_path)["sampler_path"], SAMPLER)
        result = smoke_adapter(
            self.spec, EXTERNAL, service, receipt_path, [1, 2], seed=1, max_tokens=1
        )
        self.assertEqual(result["output_tokens"], [7])
        self.assertEqual(result["usage"]["input_tokens"], 2)
        self.assertEqual(
            smoke_adapter(
                self.spec, EXTERNAL, service, receipt_path, [1, 2], seed=1, max_tokens=1
            ),
            result,
        )
        service.create_training_client_from_state.assert_called_once_with(
            EXTERNAL, base_model=self.spec.base_model
        )
        loaded.save_weights_for_sampler.assert_called_once_with(
            "adapter-import-baseline"
        )
        service.create_training_client_from_state_with_optimizer.assert_not_called()
        loaded.optim_step.assert_not_called()
        self.assertEqual(sampling.sample.call_count, 2)
