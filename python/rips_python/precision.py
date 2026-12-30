"""Mixed-precision allocation guided by importance scores.

Sensitive layers stay at higher precision (fp32/fp16), insensitive layers are
demoted to lower precision (int8) to save memory and bandwidth.
"""

from __future__ import annotations

import torch

from .model import ModelContainer, DTYPE_MAP


def allocate_mixed_precision(
    state_dict: dict[str, torch.Tensor],
    sensitivity: dict[str, float] | None = None,
    fp32_threshold: float = 0.7,
    fp16_threshold: float = 0.3,
) -> dict[str, torch.Tensor]:
    """Assign each tensor a precision based on sensitivity.

    Returns a new state dict with tensors cast to appropriate dtypes.
    """
    sensitivity = sensitivity or {}
    new_state: dict[str, torch.Tensor] = {}

    for name, tensor in state_dict.items():
        if not tensor.is_floating_point():
            new_state[name] = tensor.clone()
            continue

        sens = sensitivity.get(name, 0.5)
        if sens >= fp32_threshold:
            dtype = torch.float32
        elif sens >= fp16_threshold:
            dtype = torch.float16
        else:
            dtype = torch.int8  # quantized storage, kept as int8 tensor

        new_state[name] = _cast_tensor(tensor, dtype)

    return new_state


def _cast_tensor(tensor: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    if dtype == torch.int8:
        # Simulate int8 quantization: quantize to [-127, 127] then dequantize,
        # so the stored tensor holds realistic float weights (matching
        # quantization.py) rather than raw int8 codes. Storing raw codes made
        # reconstruction error vs. the true weights huge (~30x) and broke the
        # pipeline's error-budget decisions.
        t = tensor.float()
        scale = t.abs().max() / 127.0
        if scale <= 0:
            return tensor.clone()
        q = (t / scale).round().clamp(-127, 127).to(torch.int8)
        return (q.float() * scale).to(dtype=tensor.dtype)
    return tensor.to(dtype)


def allocate_container(
    container: ModelContainer,
    sensitivity: dict[str, float] | None = None,
) -> ModelContainer:
    container.state_dict = allocate_mixed_precision(
        container.state_dict, sensitivity=sensitivity
    )
    return container
