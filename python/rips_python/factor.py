"""Custom edge-matrix factorization.

Multiplies the weight matrix into the inference edges actually used (the
input/output activation edges), then factors the result into a smaller matrix
that approximates the same inference behavior. This is a low-rank factorization
that operates on the effective inference path rather than the raw weight.

For a weight W (out x in):
  1. Compute the effective inference matrix by considering which input
     edges (columns) are actually active (non-zero activations) during calibration.
  2. Mask W to only the active edges.
  3. Factor the masked matrix into a smaller low-rank approximation.
"""

from __future__ import annotations

import torch

from .model import ModelContainer


def edge_factorize(
    state_dict: dict[str, torch.Tensor],
    activations: dict[str, float] | None = None,
    rank_ratio: float = 0.5,
    activation_threshold: float = 1e-4,
) -> dict[str, torch.Tensor]:
    """Apply edge-aware factorization to each 2D weight matrix.

    Args:
        state_dict: model tensors.
        activations: {tensor_name: mean_activation} from analysis (guides edge masking).
        rank_ratio: target fraction of original rank to keep.
        activation_threshold: activation magnitude below which an input edge is pruned.
    """
    activations = activations or {}
    new_state: dict[str, torch.Tensor] = {}

    for name, tensor in state_dict.items():
        if tensor.dim() != 2 or not tensor.is_floating_point():
            new_state[name] = tensor.clone()
            continue

        new_state[name] = _factorize_tensor(
            tensor, mean_activation=activations.get(name, 1.0),
            rank_ratio=rank_ratio, activation_threshold=activation_threshold,
        )

    return new_state


def _factorize_tensor(
    W: torch.Tensor,
    mean_activation: float,
    rank_ratio: float,
    activation_threshold: float,
) -> torch.Tensor:
    device = W.device
    Wf = W.float().to("cpu" if not torch.cuda.is_available() else "cpu")

    out_f, in_f = Wf.shape

    # Step 1: Edge mask — zero out input columns whose activations are negligible.
    # We use mean_activation as a proxy: lower activation → more aggressive edge pruning.
    edge_keep = max(0.1, 1.0 - mean_activation)
    n_keep = int(in_f * edge_keep)
    n_keep = max(1, min(n_keep, in_f))

    # Column-wise magnitude as a proxy for edge importance
    col_mag = Wf.abs().sum(dim=0)
    _, keep_cols = torch.topk(col_mag, n_keep, largest=False if n_keep == in_f else True)
    # Actually keep the LARGEST magnitude columns (most important edges)
    _, keep_cols = torch.topk(col_mag, n_keep, largest=True)

    W_masked = torch.zeros_like(Wf)
    W_masked[:, keep_cols] = Wf[:, keep_cols]

    # Step 2: Factor the masked matrix into low-rank approximation
    target_rank = max(1, int(min(out_f, in_f) * rank_ratio))
    target_rank = min(target_rank, out_f, in_f)

    U, S, Vh = torch.linalg.svd(W_masked, full_matrices=False)
    U_r = U[:, :target_rank]
    S_r = S[:target_rank]
    Vh_r = Vh[:target_rank, :]

    W_factorized = (U_r * S_r) @ Vh_r
    return W_factorized.to(device=device, dtype=W.dtype)


def factorize_container(
    container: ModelContainer,
    activations: dict[str, float] | None = None,
    rank_ratio: float = 0.5,
) -> ModelContainer:
    container.state_dict = edge_factorize(
        container.state_dict, activations=activations, rank_ratio=rank_ratio
    )
    return container
