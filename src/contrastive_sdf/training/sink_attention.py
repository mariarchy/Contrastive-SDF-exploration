"""Opt-in tensor prototype for GPT-OSS global causal attention with sinks.

This module does not install or enable an attention backend. It encodes the sink
logit as an extra Q/K coordinate so SDPA can use a square causal problem without
a dense attention mask. Only the current 64-dimensional GPT-OSS training case is
supported. Algebraic equivalence does not imply BF16 eager/Flash equivalence;
pinned-image CUDA, full-model gradient and optimizer checks remain required.
"""

from collections.abc import Sequence
from numbers import Integral

import torch
from torch.nn import functional as F


def _valid_queries(
    query: torch.Tensor,
    valid_lengths: Sequence[int] | None,
    padding_mask: torch.Tensor | None,
) -> torch.Tensor | None:
    """Validate prefix right padding without constructing an L-by-L mask.

    A GPU ``padding_mask`` validation synchronizes with the host. A caller that
    validates its data layout once can instead pass host-side ``valid_lengths``.
    Lengths declare that each row's valid tokens occupy its initial prefix; this
    layout cannot be inferred from projected Q/K/V values alone.
    """
    batch, _, length, _ = query.shape
    if valid_lengths is not None and padding_mask is not None:
        raise ValueError("Pass valid_lengths or padding_mask, not both")
    if valid_lengths is not None:
        if isinstance(valid_lengths, torch.Tensor):
            raise ValueError("valid_lengths must be a host-side integer sequence")
        if len(valid_lengths) != batch or any(
            not isinstance(n, Integral) or isinstance(n, bool) or not 0 <= n <= length
            for n in valid_lengths
        ):
            raise ValueError("valid_lengths must contain one integer in [0, L] per row")
        counts = torch.tensor(valid_lengths, dtype=torch.long, device=query.device)
        return torch.arange(length, device=query.device)[None, :] < counts[:, None]
    if padding_mask is None:
        return None
    if padding_mask.shape != (batch, length) or padding_mask.device != query.device:
        raise ValueError("padding_mask must have shape [batch, L] on the Q/K/V device")
    if padding_mask.dtype not in (torch.bool, torch.uint8, torch.int32, torch.int64):
        raise ValueError("padding_mask must be a binary boolean/integer mask")
    if not bool(((padding_mask == 0) | (padding_mask == 1)).all()):
        raise ValueError("padding_mask must contain only zero and one")
    valid = padding_mask.bool()
    expected = torch.arange(length, device=query.device)[None, :] < valid.sum(
        dim=1, keepdim=True
    )
    if not torch.equal(valid, expected):
        raise ValueError("Only prefix-valid right padding is supported")
    return valid


def global_causal_sink_sdpa(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    sinks: torch.Tensor,
    *,
    scale: float,
    valid_lengths: Sequence[int] | None = None,
    padding_mask: torch.Tensor | None = None,
    sliding_window: int | None = None,
    dropout_p: float = 0.0,
) -> torch.Tensor:
    """Return global causal sink attention in ``[batch, heads_q, L, 64]``.

    Inputs are already projected and RoPE-rotated. The caller must use this only
    for full-sequence training, without a KV cache or arbitrary attention bias.
    Q/K/V must have equal nonzero sequence lengths; grouped-query heads are
    allowed. ``sinks`` has one value per query head and shares the input dtype.

    If padding metadata is supplied, only prefix-valid outputs are compared to
    the reference, and padded query outputs are explicitly zeroed. Right-padded
    keys cannot influence valid queries because of causality. Without padding
    metadata the helper treats every query as valid; callers with right-padded
    training inputs must still mask padded losses. Left/gapped padding and
    sliding-window attention cannot use this transform.

    The augmentation uses ``sink / scale``. For the supported scale 1/8 this is
    exact multiplication by eight, provided finite sink values do not overflow.
    Like ordinary SDPA, this helper does not scan inputs for nonfinite values.
    The sink range should be checked once when validating the frozen model.

    SDPA dispatch is left to PyTorch/the caller's ``sdpa_kernel`` context. This
    function does not promise that CUDA Flash is selected or faster. No explicit
    attention mask is passed to SDPA.
    """
    if sliding_window is not None:
        raise ValueError("Only global attention is supported; no sliding_window")
    if dropout_p != 0:
        raise ValueError("Only zero-dropout attention is supported")
    if any(x.ndim != 4 or x.is_nested for x in (query, key, value)):
        raise ValueError("Q/K/V must be dense four-dimensional tensors")
    batch, heads, length, dimension = query.shape
    if batch < 1 or heads < 1 or length < 1:
        raise ValueError("Q/K/V batch, head and sequence dimensions must be positive")
    if dimension != 64 or scale != 0.125:
        raise ValueError("This prototype requires head dimension 64 and scale 1/8")
    if (
        key.shape[0] != batch
        or value.shape != key.shape
        or key.shape[2:] != (length, dimension)
        or key.shape[1] < 1
        or heads % key.shape[1] != 0
    ):
        raise ValueError(
            "Q/K/V require square sequences and matching divisible GQA heads"
        )
    if sinks.shape != (heads,):
        raise ValueError("sinks must have one scalar per query head")
    if query.dtype not in (
        torch.float16,
        torch.bfloat16,
        torch.float32,
        torch.float64,
    ) or any(x.dtype != query.dtype for x in (key, value, sinks)):
        raise ValueError("Q/K/V and sinks must share a supported floating-point dtype")
    if any(x.device != query.device for x in (key, value, sinks)):
        raise ValueError("Q/K/V and sinks must share a device")
    valid = _valid_queries(query, valid_lengths, padding_mask)

    # Q dot sink_K, scaled by 1/8, equals the original per-head sink logit.
    sink_coordinate = (
        (sinks / scale).reshape(1, heads, 1, 1).expand(batch, heads, length, 1)
    )
    extra_query = torch.cat(
        (sink_coordinate, query.new_zeros(batch, heads, length, 7)), dim=-1
    )
    augmented_query = torch.cat((query, extra_query), dim=-1)
    augmented_query = torch.cat(
        (query.new_zeros(batch, heads, 1, 72), augmented_query), dim=2
    )
    kv_heads = key.shape[1]
    sink_key = key.new_zeros(batch, kv_heads, 1, 72)
    sink_key[..., 64] = 1
    augmented_key = torch.cat((sink_key, F.pad(key, (0, 8))), dim=2)
    augmented_value = torch.cat(
        (value.new_zeros(batch, kv_heads, 1, 72), F.pad(value, (0, 8))), dim=2
    )
    output = F.scaled_dot_product_attention(
        augmented_query,
        augmented_key,
        augmented_value,
        is_causal=True,
        scale=scale,
        enable_gqa=heads != kv_heads,
        dropout_p=0.0,
    )[:, :, 1:, :64]
    if valid is not None:
        output = output * valid[:, None, :, None]
    return output
