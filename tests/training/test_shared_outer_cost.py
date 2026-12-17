"""Numerical and allocation invariants for shared-outer expert execution."""

import copy
import unittest
from itertools import product
from typing import Any, cast
from unittest.mock import patch

import torch
from peft import LoraConfig, get_peft_model
from peft.tuners.lora.layer import ParamWrapper, _LoraParameterProxy
from torch.utils._python_dispatch import TorchDispatchMode
from transformers import GptOssForCausalLM

from contrastive_sdf.config.load import load_experiment_plan
from contrastive_sdf.training.huggingface import install_fresh_sdf_adapter
from contrastive_sdf.training.shared_outer import (
    SharedOuterParamWrapper,
    install_shared_outer,
)
from tests.training.test_modal_support import gpt_oss_config


def tiny_model(dtype=torch.float32) -> Any:
    torch.manual_seed(41)
    base = GptOssForCausalLM(
        gpt_oss_config(
            num_hidden_layers=1,
            num_local_experts=2,
            num_experts_per_tok=1,
            hidden_size=16,
            intermediate_size=16,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=8,
            vocab_size=32,
            attention_dropout=0.0,
            use_cache=False,
        )
    )
    cast(Any, base).to(dtype=dtype)
    model = get_peft_model(
        base,
        LoraConfig(
            r=2,
            lora_alpha=2,
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "lm_head"],
            target_parameters=["mlp.experts.gate_up_proj", "mlp.experts.down_proj"],
        ),
    )
    install_shared_outer(model)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if "lora_B" in name:
                parameter.normal_(std=0.03)
    return model


def legacy_scaled_delta(layer, adapter_name, *args, **kwargs):
    """Retain the pre-optimization operation order as a numerical reference."""
    a = layer.lora_A[adapter_name].weight
    b = layer.lora_B[adapter_name].weight
    rank, experts = layer.r[adapter_name], layer.num_experts
    if layer.parameter_name == "gate_up_proj":
        b = b.reshape(experts, 2, -1, rank)
        gate = torch.einsum("eir,rh->ehi", b[:, 0], a[:rank])
        up = torch.einsum("eir,rh->ehi", b[:, 1], a[rank:])
        delta = torch.stack((gate, up), dim=-1).flatten(-2)
    elif layer.parameter_name == "down_proj":
        delta = torch.einsum("eri,hr->eih", a.reshape(experts, rank, -1), b)
    else:
        raise AssertionError("Unexpected expert parameter in historical reference")
    return (delta * layer.scaling[adapter_name]).to(layer.get_param().dtype)


class DenseScalarMultiplications(TorchDispatchMode):
    """Count actual scalar multiply operators on complete expert tensors."""

    def __init__(self, shapes):
        super().__init__()
        self.shapes = set(shapes)
        self.count = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if (
            func == torch.ops.aten.mul.Tensor
            and len(args) == 2
            and isinstance(args[0], torch.Tensor)
            and tuple(args[0].shape) in self.shapes
            and isinstance(args[1], (float, int))
        ):
            self.count += 1
        return func(*args, **(kwargs or {}))


class ExpertRegistrationCostTest(unittest.TestCase):
    def test_fresh_training_installs_the_archived_shared_outer_layout(self):
        training = (
            load_experiment_plan("configs/frozen/reward-hacker-final-sdf-modal-v2.yaml")
            .runs()[0]
            .shared.training
        )
        base = tiny_model().get_base_model()
        # Start from a clean copy of the underlying tiny configuration.
        base = GptOssForCausalLM(base.config)
        model = install_fresh_sdf_adapter(base, training)
        experts = [
            layer
            for layer in model.modules()
            if isinstance(layer, SharedOuterParamWrapper)
        ]
        self.assertEqual(len(experts), base.config.num_hidden_layers * 2)
        for layer in experts:
            rank = layer.r["default"]
            a = cast(torch.Tensor, layer.lora_A["default"].weight)
            b = cast(torch.Tensor, layer.lora_B["default"].weight)
            self.assertTrue(torch.equal(b, torch.zeros_like(b)))
            if layer.parameter_name == "gate_up_proj":
                self.assertEqual(a.shape[0], 2 * rank)
            else:
                self.assertEqual(b.shape[1], rank)

    def test_half_the_dense_additions_with_identical_outputs_gradients_and_updates(
        self,
    ):
        for dtype, checkpointing in product(
            (torch.float32, torch.bfloat16), (False, True)
        ):
            with self.subTest(dtype=dtype, checkpointing=checkpointing):
                optimized = tiny_model(dtype)
                if checkpointing:
                    optimized.gradient_checkpointing_enable(
                        gradient_checkpointing_kwargs={"use_reentrant": False}
                    )
                    optimized.enable_input_require_grads()
                legacy = copy.deepcopy(optimized)
                inputs = torch.tensor([[1, 3, 2, 5, 6], [9, 8, 4, 5, 2]])
                proxy_forward = _LoraParameterProxy.forward
                with (
                    patch.object(
                        SharedOuterParamWrapper,
                        "_activate_lora",
                        ParamWrapper._activate_lora,
                    ),
                    patch.object(
                        _LoraParameterProxy,
                        "forward",
                        autospec=True,
                        side_effect=proxy_forward,
                    ) as additions,
                ):
                    expected = legacy(input_ids=inputs, labels=inputs)
                    expected.loss.backward()
                    legacy_additions = additions.call_count
                with patch.object(
                    _LoraParameterProxy,
                    "forward",
                    autospec=True,
                    side_effect=proxy_forward,
                ) as additions:
                    actual = optimized(input_ids=inputs, labels=inputs)
                    actual.loss.backward()
                    optimized_additions = additions.call_count
                self.assertEqual(legacy_additions, 2 * optimized_additions)
                self.assertEqual(optimized_additions, 4 if checkpointing else 2)
                self.assertTrue(torch.equal(actual.logits, expected.logits))
                self.assertTrue(torch.equal(actual.loss, expected.loss))
                for (name, p), (other_name, q) in zip(
                    legacy.named_parameters(), optimized.named_parameters(), strict=True
                ):
                    self.assertEqual(name, other_name)
                    self.assertEqual(p.requires_grad, q.requires_grad)
                    if p.grad is None or q.grad is None:
                        self.assertIs(p.grad, q.grad)
                    else:
                        self.assertTrue(torch.equal(p.grad, q.grad), name)
                for model in (legacy, optimized):
                    torch.optim.AdamW(
                        [p for p in model.parameters() if p.requires_grad], lr=1e-3
                    ).step()
                for name, value in legacy.state_dict().items():
                    self.assertTrue(
                        torch.equal(value, optimized.state_dict()[name]), name
                    )

    def test_metadata_checks_replace_registration_validation(self):
        model = tiny_model()
        layer = next(
            m for m in model.modules() if isinstance(m, SharedOuterParamWrapper)
        )
        base = layer.get_base_layer()
        original = layer.get_param()
        invalid = (
            torch.empty(1),
            torch.empty_like(original, dtype=torch.float64),
            torch.empty_like(original, device="meta"),
        )
        for delta in invalid:
            with (
                self.subTest(shape=delta.shape, dtype=delta.dtype, device=delta.device),
                patch.object(layer, "get_delta_weight", return_value=delta),
                self.assertRaisesRegex(ValueError, "metadata"),
                layer._activate_lora(["default"]),
            ):
                self.fail("Invalid delta must be rejected before registration")
            self.assertFalse(torch.nn.utils.parametrize.is_parametrized(base))
            self.assertIs(layer.get_param(), original)

    def test_cleanup_after_failed_forward_restores_original_frozen_parameter(self):
        model = tiny_model()
        layer = next(
            m for m in model.modules() if isinstance(m, SharedOuterParamWrapper)
        )
        original = layer.get_param()
        with (
            self.assertRaisesRegex(RuntimeError, "fixture"),
            layer._activate_lora(["default"]),
        ):
            raise RuntimeError("fixture")
        self.assertFalse(
            torch.nn.utils.parametrize.is_parametrized(layer.get_base_layer())
        )
        self.assertIs(layer.get_param(), original)
        self.assertFalse(original.requires_grad)

    def test_unit_scaling_skips_dense_multiply_and_nonunit_scaling_is_retained(self):
        for scale in (1.0, 0.5, 2.0):
            with self.subTest(scale=scale):
                model = tiny_model(torch.bfloat16)
                layers = [
                    m for m in model.modules() if isinstance(m, SharedOuterParamWrapper)
                ]
                shapes = [tuple(layer.get_param().shape) for layer in layers]
                for layer in layers:
                    layer.scaling["default"] = scale
                with DenseScalarMultiplications(shapes) as before:
                    expected = [
                        legacy_scaled_delta(layer, "default") for layer in layers
                    ]
                with DenseScalarMultiplications(shapes) as after:
                    actual = [layer.get_delta_weight("default") for layer in layers]
                self.assertEqual(before.count, 2)
                self.assertEqual(after.count, 0 if scale == 1.0 else 2)
                for left, right in zip(expected, actual, strict=True):
                    self.assertTrue(torch.equal(left, right))

    def test_scaling_optimization_preserves_outputs_gradients_and_adam_updates(self):
        for dtype, checkpointing, scale in product(
            (torch.float32, torch.bfloat16), (False, True), (1.0, 0.5, 2.0)
        ):
            with self.subTest(dtype=dtype, checkpointing=checkpointing, scale=scale):
                optimized = tiny_model(dtype)
                for layer in optimized.modules():
                    if isinstance(layer, SharedOuterParamWrapper):
                        layer.scaling["default"] = scale
                if checkpointing:
                    optimized.gradient_checkpointing_enable(
                        gradient_checkpointing_kwargs={"use_reentrant": False}
                    )
                    optimized.enable_input_require_grads()
                legacy = copy.deepcopy(optimized)
                inputs = torch.tensor([[1, 3, 2, 5, 6], [9, 8, 4, 5, 2]])
                with patch.object(
                    SharedOuterParamWrapper, "get_delta_weight", legacy_scaled_delta
                ):
                    expected = legacy(input_ids=inputs, labels=inputs)
                    expected.loss.backward()
                actual = optimized(input_ids=inputs, labels=inputs)
                actual.loss.backward()
                self.assertTrue(torch.equal(actual.logits, expected.logits))
                self.assertTrue(torch.equal(actual.loss, expected.loss))
                for (name, p), (other_name, q) in zip(
                    legacy.named_parameters(), optimized.named_parameters(), strict=True
                ):
                    self.assertEqual(name, other_name)
                    self.assertEqual(p.requires_grad, q.requires_grad)
                    if p.grad is None or q.grad is None:
                        self.assertIs(p.grad, q.grad)
                    else:
                        self.assertTrue(torch.equal(p.grad, q.grad), name)
                optimizers = []
                for model in (legacy, optimized):
                    optimizer = torch.optim.AdamW(
                        [p for p in model.parameters() if p.requires_grad], lr=1e-3
                    )
                    optimizer.step()
                    optimizers.append(optimizer)
                for name, value in legacy.state_dict().items():
                    self.assertTrue(
                        torch.equal(value, optimized.state_dict()[name]), name
                    )
                left, right = [optimizer.state_dict() for optimizer in optimizers]
                self.assertEqual(left["param_groups"], right["param_groups"])
                for index, state in left["state"].items():
                    for key, value in state.items():
                        self.assertTrue(torch.equal(value, right["state"][index][key]))


if __name__ == "__main__":
    unittest.main()
