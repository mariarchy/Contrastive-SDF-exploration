import copy
import json
import tempfile
import unittest
from dataclasses import replace
from itertools import product
from pathlib import Path
from unittest.mock import patch

import torch

from contrastive_sdf.config.schema import ExperimentTraining
from contrastive_sdf.training.documents import TokenizedDocument
from contrastive_sdf.training.huggingface import (
    padded_document_inputs,
    train_hf_batches,
)
from contrastive_sdf.training.streamed_loss import streamed_gpt_oss_backward
from tests.training import test_huggingface as hf_fixtures
from tests.training.test_shared_outer_cost import tiny_model


def relative_error(actual, expected):
    difference = (actual.float() - expected.float()).norm().item()
    norm = expected.float().norm().item()
    return difference / max(norm, 1e-12)


class StreamedOutputLossTest(unittest.TestCase):
    def training_materialized(self, reduction):
        materialized = hf_fixtures.HFTrainingTest().materialized()
        training = materialized.run.shared.training
        assert isinstance(training, ExperimentTraining)
        training = training.model_copy(
            update={
                "batch_size_documents": 2,
                "hf": training.hf.model_copy(update={"loss_reduction": reduction}),
            }
        )
        run = materialized.run.model_copy(
            update={
                "shared": materialized.run.shared.model_copy(
                    update={"training": training}
                )
            }
        )
        docs = self.documents()
        return replace(materialized, run=run, batches=(docs, tuple(reversed(docs))))

    def documents(self):
        return (
            TokenizedDocument("short", "grader", (1, 3)),
            TokenizedDocument("long", "users", (9, 8, 4, 5, 7, 2, 1)),
        )

    def test_loss_gradients_and_adam_update_with_padding_and_checkpointing(self):
        for dtype, checkpointing, chunk, mean in product(
            (torch.float32, torch.bfloat16), (False, True), (1, 3, 32), (False, True)
        ):
            with self.subTest(
                dtype=dtype, checkpoint=checkpointing, chunk=chunk, mean=mean
            ):
                original = tiny_model(dtype)
                if checkpointing:
                    original.gradient_checkpointing_enable(
                        gradient_checkpointing_kwargs={"use_reentrant": False}
                    )
                    original.enable_input_require_grads()
                streamed = copy.deepcopy(original)
                inputs, labels, mask = padded_document_inputs(
                    original, self.documents()
                )
                tokens = sum(d.training_tokens for d in self.documents())
                scale = 1 / tokens if mean else 1.0
                rng = torch.get_rng_state().clone()
                expected = original(
                    input_ids=inputs, labels=labels, attention_mask=mask
                ).loss
                (expected * tokens * scale).backward()
                reference_rng = torch.get_rng_state().clone()
                torch.set_rng_state(rng)
                result = streamed_gpt_oss_backward(
                    streamed,
                    inputs,
                    labels,
                    mask,
                    chunk_tokens=chunk,
                    gradient_scale=scale,
                )
                self.assertTrue(torch.equal(reference_rng, torch.get_rng_state()))
                self.assertAlmostEqual(result.mean_loss, expected.item(), places=5)
                self.assertEqual(result.predicted_tokens, tokens)
                self.assertEqual(result.maximum_projected_tokens, min(chunk, tokens))
                before = {}
                for (name, p), (other_name, q) in zip(
                    original.named_parameters(),
                    streamed.named_parameters(),
                    strict=True,
                ):
                    self.assertEqual(name, other_name)
                    if p.requires_grad:
                        self.assertIsNotNone(p.grad, name)
                        self.assertIsNotNone(q.grad, name)
                        if dtype == torch.float32:
                            torch.testing.assert_close(
                                p.grad, q.grad, atol=2e-5, rtol=2e-4, msg=name
                            )
                        else:
                            # Diagnostic only: GPU acceptance remains a separate gate.
                            self.assertLess(relative_error(q.grad, p.grad), 0.02, name)
                        before[name] = p.detach().clone()
                    else:
                        self.assertIsNone(p.grad, name)
                        self.assertIsNone(q.grad, name)
                        self.assertTrue(torch.equal(p, q), name)
                for model in (original, streamed):
                    torch.optim.AdamW(
                        [p for p in model.parameters() if p.requires_grad], lr=1e-3
                    ).step()
                for (name, p), (_, q) in zip(
                    original.named_parameters(),
                    streamed.named_parameters(),
                    strict=True,
                ):
                    if name in before:
                        if dtype == torch.float32:
                            torch.testing.assert_close(
                                p, q, atol=2e-6, rtol=2e-4, msg=name
                            )
                        else:
                            self.assertLess(
                                relative_error(q - before[name], p - before[name]),
                                0.05,
                                name,
                            )

    def test_vocabulary_saved_activations_do_not_accumulate_across_chunks(self):
        model = tiny_model()
        inputs, labels, mask = padded_document_inputs(model, self.documents())
        parameter_storages = {
            p.untyped_storage().data_ptr() for p in model.parameters()
        }
        live = peak = maximum_rows = 0
        vocabulary = model.config.vocab_size

        class Saved:
            def __init__(self, tensor, elements):
                nonlocal live, peak
                self.tensor, self.elements = tensor, elements
                live += elements
                peak = max(peak, live)

            def __del__(self):
                nonlocal live
                live -= self.elements

        def pack(tensor):
            nonlocal maximum_rows
            counted = (
                tensor.ndim == 2
                and tensor.shape[-1] == vocabulary
                and tensor.untyped_storage().data_ptr() not in parameter_storages
            )
            if counted:
                maximum_rows = max(maximum_rows, tensor.shape[0])
            return Saved(tensor, tensor.numel() if counted else 0)

        with torch.autograd.graph.saved_tensors_hooks(pack, lambda saved: saved.tensor):
            streamed_gpt_oss_backward(model, inputs, labels, mask, chunk_tokens=2)
        self.assertEqual(maximum_rows, 2)
        self.assertGreater(peak, 0)
        self.assertLessEqual(peak, 2 * 2 * vocabulary)
        self.assertEqual(live, 0)

    def test_unsupported_cases_fail_before_decoder_forward(self):
        model = tiny_model()
        inputs, labels, mask = padded_document_inputs(model, self.documents())
        with patch.object(model.get_base_model().model, "forward") as decoder:
            for kwargs in (
                {"chunk_tokens": 0},
                {"chunk_tokens": 2, "gradient_scale": 0},
            ):
                with self.assertRaises(ValueError):
                    streamed_gpt_oss_backward(model, inputs, labels, mask, **kwargs)
            with self.assertRaises(ValueError):
                streamed_gpt_oss_backward(
                    model, inputs, torch.full_like(labels, -100), mask, chunk_tokens=2
                )
            model.config.output_router_logits = True
            with self.assertRaisesRegex(ValueError, "auxiliary"):
                streamed_gpt_oss_backward(model, inputs, labels, mask, chunk_tokens=2)
            decoder.assert_not_called()

    def test_training_loop_preserves_token_weighting_for_all_microbatches(self):
        for reduction, microbatch in product(("token_mean", "token_sum"), (1, 2)):
            with self.subTest(reduction=reduction, microbatch=microbatch):
                materialized = self.training_materialized(reduction)
                original = tiny_model()
                candidate = copy.deepcopy(original)
                with tempfile.TemporaryDirectory() as folder:
                    for name, model, chunk in (
                        ("original", original, 0),
                        ("streamed", candidate, 2),
                    ):
                        train_hf_batches(
                            model,
                            hf_fixtures.TinyTokenizer(),
                            materialized,
                            Path(folder) / name,
                            microbatch_documents=microbatch,
                            output_loss_chunk_tokens=chunk,
                        )
                    metrics = [
                        json.loads(line)
                        for line in (Path(folder) / "streamed/metrics.jsonl")
                        .read_text()
                        .splitlines()
                    ]
                    self.assertEqual(
                        [m["output_loss_chunk_tokens"] for m in metrics], [2, 2]
                    )
                for name, value in original.state_dict().items():
                    torch.testing.assert_close(
                        value,
                        candidate.state_dict()[name],
                        atol=2e-6,
                        rtol=2e-4,
                        msg=name,
                    )

    def test_streamed_checkpoint_resume_restores_optimizer_and_rng(self):
        materialized = self.training_materialized("token_sum")
        with tempfile.TemporaryDirectory() as folder:
            full, resumed = tiny_model(), tiny_model()
            train_hf_batches(
                full,
                hf_fixtures.TinyTokenizer(),
                materialized,
                Path(folder) / "full",
                output_loss_chunk_tokens=2,
                microbatch_documents=2,
            )
            partial = train_hf_batches(
                resumed,
                hf_fixtures.TinyTokenizer(),
                materialized.prefix(2),
                Path(folder) / "resumed",
                output_loss_chunk_tokens=2,
                microbatch_documents=2,
                total_steps=2,
            )
            torch.rand(20)
            train_hf_batches(
                resumed,
                hf_fixtures.TinyTokenizer(),
                materialized,
                Path(folder) / "resumed",
                output_loss_chunk_tokens=2,
                microbatch_documents=2,
                total_steps=2,
                resume=partial["evaluation_checkpoints"][-1],
            )
            for name, value in full.state_dict().items():
                self.assertTrue(torch.equal(value, resumed.state_dict()[name]), name)


if __name__ == "__main__":
    unittest.main()
