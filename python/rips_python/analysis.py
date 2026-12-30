"""Activation- and importance-aware profiling.

Runs calibration forward passes to collect per-tensor activation magnitudes and
estimates per-layer sensitivity. Sensitive layers are preserved through later
compression stages (higher precision, less pruning, etc.).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import torch
import torch.nn as nn

from .model import ModelContainer, DEVICE


@dataclass
class ActivationHook:
    """Captures activations for a module during forward passes."""

    name: str
    module: nn.Module
    activations: list[torch.Tensor] = field(default_factory=list)
    handle: Any = None  # type: ignore[type-arg]

    def register(self) -> None:
        self.handle = self.module.register_forward_hook(self._hook)

    def _hook(self, module, inputs, output) -> None:
        if isinstance(output, torch.Tensor):
            self.activations.append(output.detach())
        elif isinstance(output, (list, tuple)):
            for o in output:
                if isinstance(o, torch.Tensor):
                    self.activations.append(o.detach())

    def remove(self) -> None:
        if self.handle is not None:
            self.handle.remove()

    @property
    def mean_activation(self) -> float:
        if not self.activations:
            return 0.0
        cat = torch.cat([a.flatten() for a in self.activations])
        return float(cat.abs().mean().item())

    @property
    def max_activation(self) -> float:
        if not self.activations:
            return 0.0
        cat = torch.cat([a.flatten() for a in self.activations])
        return float(cat.abs().max().item())


def analyze_model(
    container: ModelContainer | str,
    dataset: str | None = None,
    num_batches: int = 8,
    batch_size: int = 4,
) -> dict:
    """Run calibration forward passes and compute per-layer sensitivity.

    Returns a dict with:
      - sensitivity: {tensor_name: sensitivity_score}
      - max_sensitivity: float
      - num_layers: int
      - activations: {tensor_name: mean_activation}
    """
    if isinstance(container, str):
        from .model import load_model
        container = load_model(container, force_cpu=False)

    # Build a lightweight torch module from the state dict so we can hook layers.
    # We treat each 2D weight matrix as a Linear layer for activation purposes.
    model = _state_dict_to_module(container.state_dict)
    model.to(DEVICE).eval()

    hooks: dict[str, ActivationHook] = {}
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            hook = ActivationHook(name=name, module=module)
            hook.register()
            hooks[name] = hook

    # Load dataset for calibration
    from .dataset import load_dataset_text
    texts = load_dataset_text(dataset, max_samples=num_batches * batch_size) if dataset else []

    # Tokenize crudely: use character-based dummy input if no tokenizer
    import torch.nn.functional as F

    with torch.no_grad():
        for i in range(0, min(len(texts), num_batches * batch_size), batch_size):
            batch = texts[i : i + batch_size]
            if not batch:
                # Synthetic calibration input
                dummy = torch.randn(batch_size, 128, device=DEVICE)
                _ = model(dummy)
            else:
                # Convert text to a pseudo-tensor via hashing (deterministic)
                ids = torch.tensor(
                    [[sum(ord(c) for c in t) % 1000 for t in batch]],
                    device=DEVICE,
                ).float()
                _ = model(ids)

    # Collect sensitivity scores
    sensitivity: dict[str, float] = {}
    activations: dict[str, float] = {}
    name_map = getattr(model, "_rips_name_map", {})
    reverse_map = {v: k for k, v in name_map.items()}
    for name, hook in hooks.items():
        # Map sanitized module name back to original state dict key
        orig_key = name_map.get(name, name)
        activations[orig_key] = hook.mean_activation
        # Sensitivity = activation magnitude × weight magnitude (importance)
        weight = container.state_dict.get(orig_key)
        if weight is not None:
            w_mag = float(weight.abs().mean().item())
            sensitivity[orig_key] = hook.mean_activation * w_mag
        hook.remove()

    max_sens = max(sensitivity.values()) if sensitivity else 0.0

    return {
        "sensitivity": sensitivity,
        "activations": activations,
        "max_sensitivity": max_sens,
        "num_layers": len(hooks),
    }


def _sanitize_name(name: str) -> str:
    """Replace dots in module names (PyTorch forbids dots in module names)."""
    return name.replace(".", "__")


def _state_dict_to_module(state_dict: dict[str, torch.Tensor]) -> nn.Module:
    """Wrap a state dict of 2D weight matrices into a Sequential of Linear layers.

    This lets us register forward hooks on Linear layers to observe activations
    even without the original model architecture. Module names are sanitized
    versions of state dict keys, with a mapping stored for correlation.
    """
    layers = []
    name_map: dict[str, str] = {}  # sanitized -> original
    for name, tensor in state_dict.items():
        if tensor.dim() == 2 and "weight" in name.lower():
            out_f, in_f = tensor.shape
            layer = nn.Linear(in_f, out_f, bias=False)
            layer.weight.data = tensor.t().contiguous()  # Linear stores out x in
            safe = _sanitize_name(name)
            name_map[safe] = name
            layers.append((safe, layer))

    if not layers:
        # Fallback: a single passthrough
        return nn.Identity()

    model = nn.Sequential(OrderedDict(layers))
    # Attach the name map for later correlation
    model._rips_name_map = name_map  # type: ignore[attr-defined]
    return model


from collections import OrderedDict  # noqa: E402
