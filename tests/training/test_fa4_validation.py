"""CPU tests for diagnostic accounting; never allocate a remote worker."""

import unittest
from typing import Any, cast
from unittest.mock import Mock, patch

import torch

from contrastive_sdf.training.fa4_validation import (
    causal_document_mask,
    run_fa4_validation,
    tensor_difference,
    tiny_configuration,
)


class FA4ValidationTest(unittest.TestCase):
    def test_tiny_model_contains_both_attention_types_and_real_head_dimensions(self):
        from transformers import GptOssForCausalLM

        config = tiny_configuration()
        model = cast(Any, GptOssForCausalLM(config))
        self.assertEqual(config.layer_types, ["full_attention", "sliding_attention"])
        self.assertEqual(config.num_attention_heads, 64)
        self.assertEqual(config.num_key_value_heads, 8)
        self.assertEqual(config.head_dim, 64)
        self.assertIsNone(model.model.layers[0].self_attn.sliding_window)
        self.assertEqual(model.model.layers[1].self_attn.sliding_window, 128)

    def test_difference_reports_default_tolerance_without_acceptance(self):
        result = tensor_difference(torch.tensor([1.1]), torch.tensor([1.0]))
        self.assertTrue(result["same_shape"])
        self.assertTrue(result["finite"])
        self.assertFalse(result["dtype_default_close"])
        self.assertAlmostEqual(result["relative_l2"], 0.1, places=5)

    def test_difference_handles_zero_reference_and_nonfinite(self):
        self.assertEqual(
            tensor_difference(torch.zeros(2), torch.zeros(2))["relative_l2"], 0
        )
        self.assertTrue(
            tensor_difference(torch.ones(2), torch.zeros(2))["zero_reference_nonzero"]
        )
        self.assertFalse(
            tensor_difference(torch.tensor([float("nan")]), torch.ones(1))["finite"]
        )

    def test_causal_mask_preserves_window_and_document_padding(self):
        q = torch.zeros(2, 4, 7, 64)
        valid = torch.arange(7)[None] < torch.tensor([3, 7])[:, None]
        mask = causal_document_mask(q, valid, 3)
        self.assertEqual(tuple(mask.shape), (2, 1, 7, 7))
        self.assertEqual(mask[1, 0, 5].eq(0).nonzero().flatten().tolist(), [3, 4, 5])
        self.assertEqual(mask[0, 0, 2].eq(0).nonzero().flatten().tolist(), [0, 1, 2])
        self.assertTrue(torch.isneginf(mask[0, :, :, 3:]).all())
        self.assertTrue(torch.isneginf(mask[1, 0, 2, 3:]).all())

    def test_cuda_diagnostics_fail_before_work_without_cuda(self):
        with (
            patch("torch.cuda.is_available", return_value=False),
            self.assertRaisesRegex(RuntimeError, "CUDA"),
        ):
            run_fa4_validation()

    def test_phase_callbacks_preserve_diagnostics_without_approving_numerics(self):
        diagnostic = {"same_shape": True, "finite": True, "dtype_default_close": False}
        budget, record = Mock(), Mock()
        with (
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.cuda.synchronize"),
            patch(
                "transformers.utils.import_utils.is_flash_attn_4_available",
                return_value=True,
            ),
            patch(
                "contrastive_sdf.training.fa4_validation._tensor_case",
                side_effect=lambda **_: {
                    "output": diagnostic,
                    "gradients": {"query": diagnostic},
                    "document_and_padding_independence_exact": True,
                },
            ),
            patch(
                "contrastive_sdf.training.fa4_validation._tiny_model_case",
                return_value={
                    "loss": diagnostic,
                    "gradients": {"adapter": diagnostic},
                    "adam_updates": {"adapter": diagnostic},
                    "missing_gradients": [],
                },
            ),
        ):
            result = run_fa4_validation(budget, record)
        self.assertEqual(budget.call_count, 4)
        self.assertEqual(
            [call.args[0] for call in record.call_args_list],
            [
                "tensor_global_dense",
                "tensor_global_padding",
                "tensor_sliding128_padding",
                "tiny_model",
            ],
        )
        self.assertTrue(result["structural_checks_passed"])
        self.assertFalse(result["all_dtype_default_close"])
        self.assertEqual(
            result["numerical_acceptance"], "diagnostic_only_not_protocol_approved"
        )
        self.assertTrue(
            all(call.args[1]["elapsed_seconds"] >= 0 for call in record.call_args_list)
        )


if __name__ == "__main__":
    unittest.main()
