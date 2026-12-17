"""Small, GPU-only FA4 diagnostics against the retained GPT-OSS eager path.

No weights are saved and no backend is enabled for experiment training here.
Numerical differences are reported, not promoted into scientific acceptance.
"""

from collections.abc import Callable
from time import monotonic
from types import SimpleNamespace
from typing import Any, cast


def tensor_difference(actual, expected) -> dict[str, Any]:
    """Summarize differences without accepting an undocumented tolerance."""
    import torch

    same_shape = actual.shape == expected.shape
    finite = bool(torch.isfinite(actual).all() and torch.isfinite(expected).all())
    summary: dict[str, Any] = {
        "same_shape": same_shape,
        "finite": finite,
        "dtype": str(actual.dtype),
        "reference_dtype": str(expected.dtype),
        "dtype_default_close": False,
    }
    if not same_shape or not finite:
        return summary
    a, b = actual.detach().float().cpu(), expected.detach().float().cpu()
    error = a - b
    error_norm = torch.linalg.vector_norm(error, dtype=torch.float64).item()
    reference_norm = torch.linalg.vector_norm(b, dtype=torch.float64).item()
    summary.update(
        maximum_absolute_difference=error.abs().max().item(),
        relative_l2=error_norm / reference_norm
        if reference_norm
        else (0.0 if error_norm == 0 else None),
        reference_l2=reference_norm,
        zero_reference_nonzero=reference_norm == 0 and error_norm != 0,
    )
    try:
        torch.testing.assert_close(actual, expected)
        summary["dtype_default_close"] = True
    except AssertionError:
        pass
    return summary


def causal_document_mask(query, valid, window: int | None = None):
    """Independent right-padded causal rows, optionally retaining W positions."""
    import torch

    length = query.shape[2]
    positions = torch.arange(length, device=query.device)
    allowed = positions[None, :] <= positions[:, None]
    if window is not None:
        allowed = allowed & (positions[None, :] > positions[:, None] - window)
    allowed = allowed[None, None] & valid[:, None, None, :]
    return torch.zeros(
        allowed.shape, device=query.device, dtype=query.dtype
    ).masked_fill(~allowed, float("-inf"))


def _tensor_case(*, window, padded, check_budget):
    import torch
    from transformers.integrations.flash_attention import flash_attention_forward
    from transformers.models.gpt_oss.modeling_gpt_oss import eager_attention_forward

    check_budget()
    torch.manual_seed(0)
    device, dtype = "cuda:0", torch.bfloat16
    values = (
        torch.randn(2, 64, 257, 64, device=device, dtype=dtype),
        torch.randn(2, 8, 257, 64, device=device, dtype=dtype),
        torch.randn(2, 8, 257, 64, device=device, dtype=dtype),
        torch.randn(64, device=device, dtype=dtype),
    )
    lengths = (161, 257) if padded else (257, 257)
    valid = (
        torch.arange(257, device=device)[None]
        < torch.tensor(lengths, device=device)[:, None]
    )

    def forward(inputs, backend):
        query, key, value, sinks = inputs
        module = cast(
            Any,
            SimpleNamespace(
                sinks=sinks,
                num_key_value_groups=8,
                training=True,
                is_causal=True,
                layer_idx=0,
                config=SimpleNamespace(_attn_implementation="flash_attention_4"),
            ),
        )
        if backend == "eager":
            output, _ = eager_attention_forward(
                module,
                query,
                key,
                value,
                causal_document_mask(query, valid, window),
                scaling=0.125,
                dropout=0.0,
            )
        else:
            output, _ = flash_attention_forward(
                module,
                query,
                key,
                value,
                valid.long() if padded else None,
                scaling=0.125,
                dropout=0.0,
                sliding_window=window,
                s_aux=sinks,
            )
        return output * valid[:, :, None, None]

    expected_inputs = tuple(x.clone().requires_grad_() for x in values)
    actual_inputs = tuple(x.clone().requires_grad_() for x in values)
    expected = forward(expected_inputs, "eager")
    actual = forward(actual_inputs, "fa4")
    weight = torch.randn_like(expected)
    expected_grads = torch.autograd.grad((expected * weight).sum(), expected_inputs)
    actual_grads = torch.autograd.grad((actual * weight).sum(), actual_inputs)
    result = {
        "window": window,
        "valid_lengths": lengths,
        "shape_b_hq_hkv_l_d": [2, 64, 8, 257, 64],
        "output": tensor_difference(actual, expected),
        "gradients": {
            name: tensor_difference(a, b)
            for name, a, b in zip(
                ("query", "key", "value", "sink"),
                actual_grads,
                expected_grads,
                strict=True,
            )
        },
    }
    if padded:
        # Changing another document and masked padding must not affect valid row0.
        changed = tuple(x.clone() for x in values)
        for tensor in changed[:3]:
            tensor[1].mul_(3)
            tensor[0, :, lengths[0] :].add_(7)
        with torch.no_grad():
            unchanged = forward(values, "fa4")
            isolated = forward(changed, "fa4")
        result["document_and_padding_independence_exact"] = bool(
            torch.equal(unchanged[0, : lengths[0]], isolated[0, : lengths[0]])
        )
    return result


def tiny_configuration():
    """Small hidden/expert dimensions, retaining actual attention dimensions."""
    from transformers import GptOssConfig

    config = cast(Any, GptOssConfig)(
        num_hidden_layers=2,
        num_local_experts=2,
        num_experts_per_tok=1,
        hidden_size=128,
        intermediate_size=128,
        num_attention_heads=64,
        num_key_value_heads=8,
        head_dim=64,
        vocab_size=256,
        sliding_window=128,
        layer_types=["full_attention", "sliding_attention"],
        attention_dropout=0.0,
        use_cache=False,
        output_router_logits=False,
        tie_word_embeddings=False,
    )
    config._attn_implementation = "eager"
    return config


def _tiny_model_case(check_budget):
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import GptOssForCausalLM

    from contrastive_sdf.training.shared_outer import install_shared_outer

    check_budget()
    torch.manual_seed(0)
    config = tiny_configuration()
    base = cast(Any, GptOssForCausalLM(config)).to(
        device="cuda:0", dtype=torch.bfloat16
    )
    model = cast(
        Any,
        get_peft_model(
            base,
            LoraConfig(
                task_type="CAUSAL_LM",
                r=32,
                lora_alpha=32,
                lora_dropout=0.0,
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "lm_head"],
                target_parameters=["mlp.experts.gate_up_proj", "mlp.experts.down_proj"],
            ),
        ),
    )
    install_shared_outer(model)
    # Nonzero B exercises A gradients, rather than checking only a no-op adapter.
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if "lora_B" in name:
                parameter.normal_(std=0.02)
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    model.enable_input_require_grads()
    model.train()
    trainable = {
        name: parameter
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }
    initial = {name: p.detach().clone() for name, p in trainable.items()}
    inputs = torch.randint(1, 256, (2, 257), device="cuda:0")
    valid = (
        torch.arange(257, device="cuda:0")[None]
        < torch.tensor([161, 257], device="cuda:0")[:, None]
    )
    labels = inputs.masked_fill(~valid, -100)
    tokens = int(labels[:, 1:].ne(-100).sum())
    records = {}
    for backend in ("eager", "flash_attention_4"):
        check_budget()
        with torch.no_grad():
            for name, p in trainable.items():
                p.copy_(initial[name])
        model.zero_grad(set_to_none=True)
        base.set_attn_implementation(backend)
        optimizer = torch.optim.AdamW(
            list(trainable.values()),
            lr=3.5e-5,
            betas=(0.9, 0.95),
            eps=1e-8,
            weight_decay=0.0,
        )
        output = model(input_ids=inputs, labels=labels, attention_mask=valid.long())
        (output.loss * tokens).backward()
        gradients = {
            name: p.grad.detach().clone() if p.grad is not None else None
            for name, p in trainable.items()
        }
        optimizer.step()
        records[backend] = {
            "loss": output.loss.detach().clone(),
            "gradients": gradients,
            "updates": {
                name: p.detach() - initial[name] for name, p in trainable.items()
            },
        }
        del optimizer, output
    expected, actual = records["eager"], records["flash_attention_4"]
    missing = [
        name
        for name in trainable
        if expected["gradients"][name] is None or actual["gradients"][name] is None
    ]
    return {
        "configuration": "BF16 two-layer global/sliding128, GQA64/8, shared-outer rank32, nonreentrant checkpointing, nonzero B",
        "valid_lengths": [161, 257],
        "predicted_tokens": tokens,
        "trainable_parameter_tensors": len(trainable),
        "missing_gradients": missing,
        "loss": tensor_difference(actual["loss"], expected["loss"]),
        "gradients": {
            name: tensor_difference(
                actual["gradients"][name], expected["gradients"][name]
            )
            for name in trainable
            if name not in missing
        },
        "adam_updates": {
            name: tensor_difference(actual["updates"][name], expected["updates"][name])
            for name in trainable
        },
    }


def run_fa4_validation(
    check_budget: Callable[[], None] | None = None,
    on_result: Callable[[str, dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Run bounded diagnostics on the already allocated CUDA worker.

    ``check_budget`` may raise between phases. No project acceptance tolerance is
    inferred: dtype-default ``assert_close`` is reported only as a diagnostic.
    Finite tensors and document boundaries are required before benchmarking.
    """
    import torch
    from transformers.utils.import_utils import is_flash_attn_4_available

    if not torch.cuda.is_available() or not is_flash_attn_4_available():
        raise RuntimeError("CUDA and an installed native flash-attn-4 are required")
    budget = check_budget or (lambda: None)

    def measured(name, operation):
        budget()
        torch.cuda.synchronize()
        started = monotonic()
        result = operation()
        torch.cuda.synchronize()
        result["elapsed_seconds"] = monotonic() - started
        if on_result is not None:
            on_result(name, result)
        return result

    cases = [
        measured(
            "tensor_global_dense",
            lambda: _tensor_case(window=None, padded=False, check_budget=budget),
        ),
        measured(
            "tensor_global_padding",
            lambda: _tensor_case(window=None, padded=True, check_budget=budget),
        ),
        measured(
            "tensor_sliding128_padding",
            lambda: _tensor_case(window=128, padded=True, check_budget=budget),
        ),
    ]
    tiny = measured("tiny_model", lambda: _tiny_model_case(budget))
    differences = [
        item for case in cases for item in (case["output"], *case["gradients"].values())
    ] + [tiny["loss"], *tiny["gradients"].values(), *tiny["adam_updates"].values()]
    structural = (
        all(x["same_shape"] and x["finite"] for x in differences)
        and not tiny["missing_gradients"]
        and all(c.get("document_and_padding_independence_exact", True) for c in cases)
    )
    return {
        "structural_checks_passed": structural,
        "all_dtype_default_close": all(x["dtype_default_close"] for x in differences),
        "numerical_acceptance": "diagnostic_only_not_protocol_approved",
        "tensor_cases": cases,
        "tiny_model": tiny,
    }
