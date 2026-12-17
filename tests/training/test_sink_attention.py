"""Independent numerical checks; these do not approve CUDA production use."""

import unittest
from types import SimpleNamespace
from typing import Any, cast

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers.models.gpt_oss.modeling_gpt_oss import eager_attention_forward

from contrastive_sdf.training.sink_attention import global_causal_sink_sdpa


def inputs(dtype=torch.float32):
    torch.manual_seed(17)
    return (
        torch.randn(2, 4, 17, 64, dtype=dtype),
        torch.randn(2, 2, 17, 64, dtype=dtype),
        torch.randn(2, 2, 17, 64, dtype=dtype),
        torch.randn(4, dtype=dtype),
    )


def reference(query, key, value, sinks, *, mask):
    length = query.shape[2]
    causal = query.new_full((query.shape[0], 1, length, length), float("-inf")).triu(
        diagonal=1
    )
    if mask is not None:
        causal = causal.masked_fill(~mask[:, None, None, :], float("-inf"))
    output, _ = eager_attention_forward(
        cast(
            torch.nn.Module,
            SimpleNamespace(
                sinks=sinks,
                num_key_value_groups=query.shape[1] // key.shape[1],
                training=False,
            ),
        ),
        query,
        key,
        value,
        causal,
        scaling=0.125,
    )
    output = output.transpose(1, 2)
    return output if mask is None else output * mask[:, None, :, None]


class GlobalSinkSDPATest(unittest.TestCase):
    def compare(self, dtype, padded):
        values = inputs(dtype)
        mask = None
        if padded:
            mask = torch.arange(17)[None, :] < torch.tensor([8, 14])[:, None]
        expected_inputs = tuple(x.clone().requires_grad_() for x in values)
        actual_inputs = tuple(x.clone().requires_grad_() for x in values)
        expected = reference(*expected_inputs, mask=mask)
        with sdpa_kernel(SDPBackend.MATH):
            actual = global_causal_sink_sdpa(
                *actual_inputs, scale=0.125, padding_mask=mask
            )
        torch.manual_seed(23)
        weight = torch.randn_like(expected)
        expected_grads = torch.autograd.grad((expected * weight).sum(), expected_inputs)
        actual_grads = torch.autograd.grad((actual * weight).sum(), actual_inputs)
        return actual, expected, actual_grads, expected_grads

    def test_fp64_and_fp32_outputs_and_all_input_gradients_match_hf_reference(self):
        for dtype in (torch.float64, torch.float32):
            for padded in (False, True):
                with self.subTest(dtype=dtype, padded=padded):
                    actual, expected, grads, expected_grads = self.compare(
                        dtype, padded
                    )
                    atol, rtol = (
                        (2e-12, 2e-11) if dtype == torch.float64 else (4e-6, 2e-5)
                    )
                    torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
                    for grad, expected_grad in zip(grads, expected_grads, strict=True):
                        torch.testing.assert_close(
                            grad, expected_grad, atol=atol, rtol=rtol
                        )

    def test_bf16_diagnostic_has_finite_small_norm_error_not_bitwise_equivalence(self):
        # This loose component diagnostic is not the full-model/CUDA acceptance
        # gate. Eager BF16 softmax and SDPA math have different intermediate
        # precision, so callers must not describe this transform as bitwise exact.
        for padded in (False, True):
            with self.subTest(padded=padded):
                actual, expected, grads, expected_grads = self.compare(
                    torch.bfloat16, padded
                )
                for actual_tensor, expected_tensor in (
                    (actual, expected),
                    *zip(grads, expected_grads, strict=True),
                ):
                    self.assertTrue(bool(torch.isfinite(actual_tensor).all()))
                    relative_error = (
                        actual_tensor.float() - expected_tensor.float()
                    ).norm() / expected_tensor.float().norm().clamp_min(1e-20)
                    self.assertLess(relative_error.item(), 0.02)

    def test_host_lengths_equal_right_padding_mask_and_empty_rows_are_zero(self):
        values = inputs()
        mask = torch.arange(17)[None, :] < torch.tensor([0, 9])[:, None]
        with sdpa_kernel(SDPBackend.MATH):
            from_lengths = global_causal_sink_sdpa(
                *values, scale=0.125, valid_lengths=(0, 9)
            )
            from_mask = global_causal_sink_sdpa(*values, scale=0.125, padding_mask=mask)
        self.assertTrue(torch.equal(from_lengths, from_mask))
        self.assertTrue(torch.equal(from_lengths[0], torch.zeros_like(from_lengths[0])))
        self.assertTrue(
            torch.equal(
                from_lengths[1, :, 9:], torch.zeros_like(from_lengths[1, :, 9:])
            )
        )

    def test_rejects_windows_dropout_cache_shapes_and_unsupported_dimensions(self):
        values = inputs()
        invalid_kwargs: tuple[dict[str, Any], ...] = (
            {"sliding_window": 128},
            {"dropout_p": 0.1},
            {"scale": 0.2},
            {"valid_lengths": [4]},
            {"valid_lengths": [18, 2]},
            {"valid_lengths": [True, 2]},
            {"valid_lengths": torch.tensor([4, 9])},
        )
        for kwargs in invalid_kwargs:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                call_kwargs: dict[str, Any] = {"scale": 0.125}
                call_kwargs.update(kwargs)
                global_causal_sink_sdpa(*values, **call_kwargs)
        invalid_inputs = (
            (values[0][:, :, :1], *values[1:]),
            (values[0][..., :32], *values[1:]),
            (values[0], values[1][:, :, :-1], values[2], values[3]),
            (values[0], values[1][:, :1], values[2], values[3]),
            (values[0], values[1], values[2], values[3][:-1]),
            (values[0], values[1], values[2], values[3].double()),
        )
        for args in invalid_inputs:
            with (
                self.subTest(shapes=[x.shape for x in args]),
                self.assertRaises(ValueError),
            ):
                global_causal_sink_sdpa(*args, scale=0.125)

    def test_rejects_nonprefix_nonbinary_and_ambiguous_padding(self):
        values = inputs()
        masks = []
        left = torch.ones(2, 17, dtype=torch.bool)
        left[:, :2] = False
        masks.append(left)
        gapped = torch.ones(2, 17, dtype=torch.bool)
        gapped[:, 3] = False
        masks.append(gapped)
        masks.append(torch.full((2, 17), 2, dtype=torch.int64))
        masks.append(torch.ones(2, 17, dtype=torch.float32))
        masks.append(torch.ones(1, 17, dtype=torch.bool))
        for mask in masks:
            with self.subTest(mask=mask.dtype), self.assertRaises(ValueError):
                global_causal_sink_sdpa(*values, scale=0.125, padding_mask=mask)
        with self.assertRaises(ValueError):
            global_causal_sink_sdpa(
                *values,
                scale=0.125,
                padding_mask=torch.ones(2, 17, dtype=torch.bool),
                valid_lengths=(17, 17),
            )


if __name__ == "__main__":
    unittest.main()
