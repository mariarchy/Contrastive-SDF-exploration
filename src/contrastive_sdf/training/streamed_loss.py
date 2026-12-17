"""Opt-in GPT-OSS output-head backward with bounded vocabulary activations.

This candidate changes execution, not the next-token objective or adapter layout.
CUDA parity and throughput must be checked before enabling it for an experiment.
"""

from dataclasses import dataclass
from math import isfinite

import torch
from peft import PeftModel
from transformers import GptOssForCausalLM


@dataclass(frozen=True)
class StreamedLossResult:
    mean_loss: float
    predicted_tokens: int
    chunks: int
    maximum_projected_tokens: int


def streamed_gpt_oss_backward(
    model: PeftModel,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
    *,
    chunk_tokens: int,
    gradient_scale: float = 1.0,
) -> StreamedLossResult:
    """Accumulate summed-token gradients, streaming the complete PEFT head.

    Each chunk is backpropagated immediately into a detached hidden-state leaf
    and the actual trainable output-head factors. Once all chunks finish, the
    accumulated hidden gradient is backpropagated through the transformer once.
    Summing chunk losses and delaying backward would retain every vocabulary
    activation and would not bound memory. ``gradient_scale`` scales the sum,
    e.g. 1 for token-sum loss or 1 / optimizer-batch tokens for token-mean loss.
    """
    if chunk_tokens < 1 or not isfinite(gradient_scale) or gradient_scale <= 0:
        raise ValueError("Positive chunk size and gradient scale are required")
    if input_ids.ndim != 2 or labels.shape != input_ids.shape:
        raise ValueError("Expected matching two-dimensional inputs and labels")
    if attention_mask is not None and attention_mask.shape != input_ids.shape:
        raise ValueError("Expected a two-dimensional document attention mask")
    base = model.get_base_model()
    if not isinstance(base, GptOssForCausalLM):
        raise TypeError("Streamed loss is validated only for GPT-OSS LoRA models")
    if base.config.output_router_logits or base.config.tie_word_embeddings:
        raise ValueError(
            "Router auxiliary loss and tied output embeddings are unsupported"
        )
    if (
        len(model.peft_config) != 1
        or next(iter(model.peft_config.values())).peft_type != "LORA"
    ):
        raise ValueError("Expected one standard LoRA adapter")
    if float(base.config.attention_dropout) != 0 or any(
        isinstance(module, torch.nn.Dropout) and module.p != 0
        for module in model.modules()
    ):
        raise ValueError("Streaming requires zero dropout to preserve the RNG schedule")
    targets = labels[:, 1:].reshape(-1)
    positions = targets.ne(-100).nonzero(as_tuple=True)[0]
    count = positions.numel()
    if not count:
        raise ValueError("At least one valid next-token target is required")

    # The default LoRA modules are already installed on the decoder and head.
    # Keep PEFT's hook context while omitting only the full-vocabulary projection.
    with model._enable_peft_forward_hooks():
        output = base.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
            output_router_logits=False,
            output_hidden_states=False,
            output_attentions=False,
            return_dict=True,
        )
        hidden = output.last_hidden_state
        predictions = hidden[:, :-1].reshape(-1, hidden.shape[-1])
        leaf = predictions.detach().requires_grad_()
        targets = targets.to(hidden.device)
        positions = positions.to(hidden.device)
        total = torch.zeros((), dtype=torch.float32, device=hidden.device)
        chunks, maximum = 0, 0
        for start in range(0, count, chunk_tokens):
            selected = positions[start : start + chunk_tokens]
            logits = base.lm_head(leaf.index_select(0, selected))
            loss = torch.nn.functional.cross_entropy(
                logits.float(),
                targets.index_select(0, selected).to(logits.device),
                reduction="sum",
            )
            total.add_(loss.detach().to(total.device))
            (loss * gradient_scale).backward()
            chunks += 1
            maximum = max(maximum, selected.numel())
            del logits, loss
        if leaf.grad is None:
            raise RuntimeError("Output head did not produce a hidden-state gradient")
        predictions.backward(leaf.grad)
    return StreamedLossResult(total.item() / count, count, chunks, maximum)
