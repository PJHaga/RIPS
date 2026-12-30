"""Magnitude- and activation-aware pruning.

Removes weights with low magnitude, scaled by per-layer importance (sensitivity).
Structured pruning removes entire output channels / rows; unstructured prunes
individual elements. Sensitive layers are pruned less aggressively.
"""

from __future__ import annotations

import torch

from .model import ModelContainer


def prune_model(
    state_dict: dict[str, torch.Tensor],
    sensitivity: dict[str, float] | None = None,
    sparsity: float = 0.3,
    structured: bool = False,
    min_sparsity: float = 0.05,
    max_sparsity: float = 0.9,
) -> dict[str, torch.Tensor]:
    """Prune weights based on magnitude × importance.

    Args:
        state_dict: model tensors.
        sensitivity: {tensor_name: sensitivity_score} from analysis.
        sparsity: target overall sparsity (fraction of weights to zero).
        structured: if True, prune entire rows (output channels) instead of elements.
        min_sparsity / max_sparsity: per-layer clamp based on sensitivity.
    """
    sensitivity = sensitivity or {}
    new_state: dict[str, torch.Tensor] = {}

    for name, tensor in state_dict.items():
        if tensor.dim() < 2 or not tensor.is_floating_point():
            new_state[name] = tensor.clone()
            continue

        sens = sensitivity.get(name, 1.0)
        # Sensitive layers → less pruning
        layer_sparsity = sparsity / (1.0 + sens)
        layer_sparsity = max(min_sparsity, min(max_sparsity, layer_sparsity))

        if structured:
            new_state[name] = _prune_structured(tensor, layer_sparsity)
        else:
            new_state[name] = _prune_unstructured(tensor, layer_sparsity)

    return new_state


def _prune_unstructured(W: torch.Tensor, sparsity: float) -> torch.Tensor:
    if sparsity <= 0:
        return W.clone()
    if sparsity >= 1.0:
        return torch.zeros_like(W)

    device = W.device
    Wf = W.float().abs().to("cpu" if not torch.cuda.is_available() else "cpu")

    k = int(Wf.numel() * sparsity)
    if k <= 0:
        return W.clone()

    threshold = torch.kthvalue(Wf.flatten(), k)[0]
    mask = Wf > threshold
    return (W * mask.to(W.device, dtype=W.dtype)).to(device=device, dtype=W.dtype)


def _prune_structured(W: torch.Tensor, sparsity: float) -> torch.Tensor:
    """Prune entire output channels (rows) based on row-wise magnitude."""
    if sparsity <= 0:
        return W.clone()
    if sparsity >= 1.0:
        return torch.zeros_like(W)

    device = W.device
    # Row-wise magnitude
    row_mag = W.float().abs().sum(dim=1).to("cpu")

    n_rows = W.shape[0]
    k = int(n_rows * sparsity)
    if k <= 0:
        return W.clone()
    if k >= n_rows:
        return torch.zeros_like(W)

    # Find rows with smallest magnitude
    _, indices = torch.topk(row_mag, k, largest=False)
    mask = torch.ones(n_rows, device=device, dtype=W.dtype)
    mask[indices.to(device)] = 0.0
    return (W * mask.unsqueeze(1)).to(device=device, dtype=W.dtype)


def prune_container(
    container: ModelContainer,
    sensitivity: dict[str, float] | None = None,
    sparsity: float = 0.3,
    structured: bool = False,
) -> ModelContainer:
    container.state_dict = prune_model(
        container.state_dict,
        sensitivity=sensitivity,
        sparsity=sparsity,
        structured=structured,
    )
    return container
