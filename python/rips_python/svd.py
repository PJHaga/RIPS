"""Low-rank SVD decomposition per weight matrix.

For each 2D weight matrix W (m x n), compute truncated SVD with rank r chosen
by energy retention (e.g. 95% of singular value energy). Replace W with
U_r @ diag(s_r) @ V_r^T, stored as two factors to reduce parameters.
"""

from __future__ import annotations

import torch

from .model import ModelContainer


def svd_decompose(
    state_dict: dict[str, torch.Tensor],
    energy: float = 0.95,
    min_rank: int = 1,
    max_rank: int | None = None,
) -> dict[str, torch.Tensor]:
    """Apply truncated SVD to every 2D weight matrix in the state dict.

    Returns a new state dict where each 2D weight W is replaced by its
    low-rank reconstruction W ≈ U_r @ diag(s_r) @ V_r^T.

    Non-2D tensors (biases, embeddings, layernorm) are copied unchanged.
    """
    new_state: dict[str, torch.Tensor] = {}
    for name, tensor in state_dict.items():
        if tensor.dim() == 2 and tensor.is_floating_point():
            new_state[name] = _svd_tensor(tensor, energy, min_rank, max_rank)
        else:
            new_state[name] = tensor.clone()
    return new_state


def _svd_tensor(
    W: torch.Tensor,
    energy: float,
    min_rank: int,
    max_rank: int | None,
) -> torch.Tensor:
    device = W.device
    dtype = W.dtype
    Wf = W.float().to("cuda" if torch.cuda.is_available() else "cpu")

    U, S, Vh = torch.linalg.svd(Wf, full_matrices=False)

    # Energy retention: pick smallest r such that sum(s[:r]) / sum(s) >= energy
    total_energy = S.sum()
    if total_energy <= 0:
        return W
    cum_energy = torch.cumsum(S, dim=0) / total_energy
    r = int((cum_energy < energy).sum().item()) + 1
    r = max(r, min_rank)
    if max_rank is not None:
        r = min(r, max_rank)
    r = min(r, min(U.shape[1], S.shape[0], Vh.shape[0]))

    U_r = U[:, :r]
    S_r = S[:r]
    Vh_r = Vh[:r, :]

    W_approx = (U_r * S_r) @ Vh_r
    return W_approx.to(device=device, dtype=dtype)


def svd_decompose_container(
    container: ModelContainer,
    energy: float = 0.95,
    min_rank: int = 1,
    max_rank: int | None = None,
) -> ModelContainer:
    """In-place SVD decomposition on a ModelContainer."""
    container.state_dict = svd_decompose(
        container.state_dict, energy=energy, min_rank=min_rank, max_rank=max_rank
    )
    return container
