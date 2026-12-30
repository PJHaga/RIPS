"""Activation-aware quantization.

Quantizes weights to lower bit-widths (int8 by default), using per-tensor
scaling. Sensitive layers (high activation × importance) are quantized more
gently or kept at higher precision.
"""

from __future__ import annotations

import torch

from .model import ModelContainer


def quantize_model(
    state_dict: dict[str, torch.Tensor],
    sensitivity: dict[str, float] | None = None,
    bits: int = 8,
    group_size: int = 64,
) -> dict[str, torch.Tensor]:
    """Quantize floating-point tensors to `bits`-bit integers.

    Uses per-tensor (or per-group) scaling. Sensitive layers get a finer
    scale (less aggressive clamping) to preserve accuracy.
    """
    sensitivity = sensitivity or {}
    new_state: dict[str, torch.Tensor] = {}

    for name, tensor in state_dict.items():
        if not tensor.is_floating_point() or tensor.dim() < 1:
            new_state[name] = tensor.clone()
            continue

        sens = sensitivity.get(name, 0.5)
        new_state[name] = _quantize_tensor(tensor, bits=bits, group_size=group_size, sensitivity=sens)

    return new_state


def _quantize_tensor(
    W: torch.Tensor,
    bits: int,
    group_size: int,
    sensitivity: float,
) -> torch.Tensor:
    qmax = float(2 ** (bits - 1) - 1)
    qmin = -qmax

    device = W.device
    Wf = W.float().to("cpu")

    # Per-group quantization for finer granularity on large matrices
    if Wf.dim() == 2 and Wf.numel() > group_size:
        out_f, in_f = Wf.shape
        Wf = Wf.reshape(out_f, (in_f + group_size - 1) // group_size, group_size)
        # Pad last group if needed
        if Wf.shape[1] * group_size != in_f:
            pad = Wf.shape[1] * group_size - in_f
            Wf = torch.nn.functional.pad(Wf, (0, pad))

        # Per-group scale
        abs_max = Wf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
        # Sensitive layers: use a slightly larger range (less aggressive)
        scale = abs_max / (qmax * (1.0 + 0.5 * sensitivity))
        q = (Wf / scale).round().clamp(qmin, qmax)
        dq = q * scale
        dq = dq.reshape(out_f, -1)[:, :in_f].reshape(W.shape)
    else:
        abs_max = Wf.abs().max().clamp(min=1e-8)
        scale = abs_max / (qmax * (1.0 + 0.5 * sensitivity))
        q = (Wf / scale).round().clamp(qmin, qmax)
        dq = q * scale

    return dq.to(device=device, dtype=W.dtype)


def quantize_container(
    container: ModelContainer,
    sensitivity: dict[str, float] | None = None,
    bits: int = 8,
) -> ModelContainer:
    container.state_dict = quantize_model(
        container.state_dict, sensitivity=sensitivity, bits=bits
    )
    return container
