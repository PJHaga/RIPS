"""Pipeline orchestrator: analyze → compress → measure → checkpoint per stage."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch

from .model import ModelContainer, load_model, save_model
from .analysis import analyze_model
from .svd import svd_decompose
from .pruning import prune_model
from .precision import allocate_mixed_precision
from .quantization import quantize_model
from .factor import edge_factorize
from .finetune import finetune_model, FinetuneResult
from .distill import distill_model, DistillResult
from .export import export_model
from .error import StageError


@dataclass
class StageResult:
    stage: str
    ok: bool
    reconstruction_error: Optional[float] = None
    message: str = ""
    checkpoint: Optional[Path] = None

    def to_dict(self) -> dict:
        return {
            "stage": self.stage,
            "ok": self.ok,
            "reconstruction_error": self.reconstruction_error,
            "message": self.message,
            "checkpoint": str(self.checkpoint) if self.checkpoint else None,
        }


DEFAULT_STAGES = [
    "analyze",
    "svd",
    "prune",
    "precision",
    "quantize",
    "factor",
    "finetune",
    "distill",
    "export",
]


def run_pipeline(
    input_path: Path,
    output_path: Path,
    stages: list[str] | None = None,
    dataset: str | None = None,
    teacher: str | None = None,
    resume: Optional[Path] = None,
    error_budget: float = 0.05,
    checkpoint_dir: Optional[Path] = None,
    resume_from: Optional[str] = None,
    use_unsloth: bool = True,
    streaming: bool = False,
    offload_device: str = "cpu",
) -> list[StageResult]:
    """Run the compression pipeline.

    Each stage follows: analyze → compress → measure reconstruction error
    against the previous checkpoint → save checkpoint. If error exceeds
    budget, the stage is skipped with a warning.
    """
    stages = stages or DEFAULT_STAGES
    checkpoint_dir = checkpoint_dir or Path("./rips_checkpoints")
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    results: list[StageResult] = []
    current: Optional[ModelContainer] = None
    prev_state: Optional[dict[str, torch.Tensor]] = None
    sensitivity: dict[str, float] = {}

    # If resuming, load from checkpoint
    start_index = 0
    if resume_from and resume_from in stages:
        start_index = stages.index(resume_from)
        ckpt = checkpoint_dir / f"{resume_from}.safetensors"
        if ckpt.exists():
            current = load_model(ckpt, force_cpu=False, streaming=streaming)
            prev_state = {k: v.clone() for k, v in current.state_dict.items()}
            print(f"[pipeline] Resumed from checkpoint stage: {resume_from}")

    for i in range(start_index, len(stages)):
        stage = stages[i]
        ckpt_path = checkpoint_dir / f"{stage}.safetensors"

        try:
            result = _run_single_stage(
                stage=stage,
                current=current,
                prev_state=prev_state,
                sensitivity=sensitivity,
                input_path=input_path,
                output_path=output_path,
                dataset=dataset,
                teacher=teacher,
                error_budget=error_budget,
                checkpoint_path=ckpt_path,
                use_unsloth=use_unsloth,
                streaming=streaming,
                offload_device=offload_device,
            )
        except Exception as exc:
            results.append(StageResult(stage=stage, ok=False, message=str(exc)))
            print(f"[pipeline] Stage {stage} FAILED: {exc}")
            continue

        results.append(result)
        err_str = f"{result.reconstruction_error:.6f}" if result.reconstruction_error is not None else "n/a"
        print(f"[pipeline] Stage {stage}: {'OK' if result.ok else 'SKIPPED'} "
              f"(err={err_str}) {result.message}")

        # Update state from checkpoint if stage succeeded
        if result.ok and result.checkpoint and result.checkpoint.exists():
            current = load_model(result.checkpoint, force_cpu=False)
            prev_state = {k: v.clone() for k, v in current.state_dict.items()}

        # Cache sensitivity from analyze stage for later stages
        if stage == "analyze" and result.reconstruction_error is not None:
            # Sensitivity stored separately; re-read from analysis if needed
            pass

    # Final export if not already done
    if current is not None and "export" not in stages:
        save_model(current, output_path, format="both")

    return results


def _apply_stage_to_tensor(
    stage: str,
    tensor: torch.Tensor,
    name: str,
    sensitivity: dict[str, float],
    activations: dict[str, float],
) -> torch.Tensor:
    """Apply one compression stage to a single tensor (streaming/offload path)."""
    sens = sensitivity.get(name, 0.5)
    if stage == "svd":
        return svd_decompose({name: tensor})[name]
    if stage == "prune":
        return prune_model({name: tensor}, sensitivity={name: sens})[name]
    if stage == "precision":
        return allocate_mixed_precision({name: tensor}, sensitivity={name: sens})[name]
    if stage == "quantize":
        return quantize_model({name: tensor}, sensitivity={name: sens})[name]
    if stage == "factor":
        return edge_factorize(
            {name: tensor}, activations={name: activations.get(name, 1.0)},
        )[name]
    raise StageError(f"Unknown tensorwise stage: {stage}")


def _run_full_dict_stage(
    stage: str,
    state_dict: dict[str, torch.Tensor],
    sensitivity: dict[str, float],
) -> dict[str, torch.Tensor]:
    """Apply a compression stage to a whole state dict (in-memory path)."""
    if stage == "svd":
        return svd_decompose(state_dict)
    if stage == "prune":
        return prune_model(state_dict, sensitivity=sensitivity)
    if stage == "precision":
        return allocate_mixed_precision(state_dict, sensitivity=sensitivity)
    if stage == "quantize":
        return quantize_model(state_dict, sensitivity=sensitivity)
    if stage == "factor":
        return edge_factorize(state_dict, activations={})
    raise StageError(f"Unknown stage: {stage}")


def _run_tensorwise_stage(
    stage: str,
    current: ModelContainer,
    sensitivity: dict[str, float],
    activations: dict[str, float],
    offload_device: str,
) -> dict[str, torch.Tensor]:
    """Apply a compression stage tensor-by-tensor.

    Each tensor is loaded from RAM/SSD (mmap), computed on the best available
    device, then stored back resident on ``offload_device`` (typically RAM).
    At most one tensor lives on the accelerator at a time, which lets the
    pipeline run models larger than GPU VRAM.
    """
    compute_device = "cuda" if torch.cuda.is_available() else "cpu"
    new_state: dict[str, torch.Tensor] = {}
    for name in current.tensor_names():
        tensor = current.load_tensor(name).to(compute_device)
        out = _apply_stage_to_tensor(stage, tensor, name, sensitivity, activations)
        current.store_tensor(name, out.to(offload_device))
        new_state[name] = current.state_dict[name]
    return new_state


def _run_single_stage(
    stage: str,
    current: Optional[ModelContainer],
    prev_state: Optional[dict[str, torch.Tensor]],
    sensitivity: dict[str, float],
    input_path: Path,
    output_path: Path,
    dataset: str | None,
    teacher: str | None,
    error_budget: float,
    checkpoint_path: Path,
    use_unsloth: bool,
    streaming: bool = False,
    offload_device: str = "cpu",
) -> StageResult:
    """Run one pipeline stage with analyze → compress → measure → checkpoint."""

    # Load input model if this is the first stage
    if current is None:
        current = load_model(input_path, force_cpu=False, streaming=streaming)

    # Stage dispatch
    if stage == "analyze":
        if streaming:
            # Analysis needs the whole model; fault in every tensor from the
            # mmap'd backing file so they are resident in RAM.
            for name in current.tensor_names():
                current.load_tensor(name)
        info = analyze_model(current, dataset=dataset)
        sensitivity.update(info.get("sensitivity", {}))
        save_model(current, checkpoint_path, format="safetensors")
        return StageResult(
            stage="analyze", ok=True,
            reconstruction_error=info.get("max_sensitivity", 0.0),
            message=f"Analyzed {info.get('num_layers', 0)} layers",
            checkpoint=checkpoint_path,
        )

    if stage in ("svd", "prune", "precision", "quantize", "factor"):
        if streaming:
            new_state = _run_tensorwise_stage(
                stage, current, sensitivity=sensitivity,
                activations={}, offload_device=offload_device,
            )
        else:
            new_state = _run_full_dict_stage(
                stage, current.state_dict, sensitivity=sensitivity,
            )
        return _measure_and_checkpoint(
            stage=stage, current=current, prev_state=prev_state,
            new_state=new_state, checkpoint_path=checkpoint_path,
            error_budget=error_budget, streaming=streaming,
            offload_device=offload_device,
        )

    if stage == "finetune":
        return _run_finetune_stage(
            current=current, dataset=dataset, checkpoint_path=checkpoint_path,
            output_path=output_path, use_unsloth=use_unsloth,
        )

    if stage == "distill":
        return _run_distill_stage(
            current=current, teacher=teacher, dataset=dataset,
            checkpoint_path=checkpoint_path, output_path=output_path, use_unsloth=use_unsloth,
        )

    if stage == "export":
        info = export_model(current, output_path, fmt="both")
        return StageResult(
            stage="export", ok=info["ok"],
            message=info["message"],
            checkpoint=Path(info["checkpoint"]) if info.get("checkpoint") else output_path,
        )

    raise StageError(f"Unknown stage: {stage}")


def _measure_and_checkpoint(
    stage: str,
    current: ModelContainer,
    prev_state: Optional[dict[str, torch.Tensor]],
    new_state: dict[str, torch.Tensor],
    checkpoint_path: Path,
    error_budget: float,
    streaming: bool = False,
    offload_device: str = "cpu",
) -> StageResult:
    """Compute reconstruction error vs previous state, save checkpoint if within budget.

    A stage that exceeds the error budget is skipped: the in-memory model and
    the previous checkpoint are left untouched. With `error_budget == 0.0`
    error checking is disabled and every stage runs.
    """
    error = _reconstruction_error(prev_state, new_state) if prev_state else 0.0

    over_budget = prev_state is not None and error_budget > 0 and error > error_budget
    if over_budget:
        return StageResult(
            stage=stage, ok=False,
            reconstruction_error=error,
            message=f"Reconstruction error: {error:.6f} (exceeds budget {error_budget})",
        )

    # Commit: only update the in-memory model and checkpoint when within budget.
    current.state_dict = new_state
    if streaming:
        # Flush resident + lazily-loaded tensors to disk (RAM/SSD offloading).
        save_model(current, checkpoint_path, format="safetensors")
        for name in current.state_dict:
            current.offload(name, offload_device)
    else:
        save_model(current, checkpoint_path, format="safetensors")

    return StageResult(
        stage=stage, ok=True,
        reconstruction_error=error,
        message=f"Reconstruction error: {error:.6f}",
        checkpoint=checkpoint_path,
    )


def _reconstruction_error(
    prev: Optional[dict[str, torch.Tensor]],
    new: dict[str, torch.Tensor],
) -> float:
    """Mean relative squared error between two state dicts."""
    if prev is None:
        return 0.0
    total_err = 0.0
    count = 0
    for key in new:
        if key in prev:
            # Normalize both sides to cpu so streaming/offload runs (where new
            # tensors may live on RAM while prev_state lives on GPU) never mix
            # devices during this measurement-only comparison.
            a = prev[key].float().to("cpu")
            b = new[key].float().to("cpu")
            denom = (a.norm() + 1e-8)
            err = ((a - b).norm() / denom).item()
            total_err += err
            count += 1
    return total_err / max(count, 1)


def _run_finetune_stage(
    current: ModelContainer,
    dataset: str | None,
    checkpoint_path: Path,
    output_path: Path,
    use_unsloth: bool,
) -> StageResult:
    result: FinetuneResult = finetune_model(
        current, output_path, dataset=dataset, use_unsloth=use_unsloth,
    )
    if result.ok:
        current.state_dict = result.new_state or current.state_dict
        save_model(current, checkpoint_path, format="safetensors")
        return StageResult(
            stage="finetune", ok=True,
            message=result.message,
            checkpoint=checkpoint_path,
        )
    return StageResult(stage="finetune", ok=False, message=result.message)


def _run_distill_stage(
    current: ModelContainer,
    teacher: str | None,
    dataset: str | None,
    checkpoint_path: Path,
    output_path: Path,
    use_unsloth: bool,
) -> StageResult:
    result: DistillResult = distill_model(
        teacher_path=teacher or "",
        student_container=current,
        output_path=output_path,
        dataset=dataset,
        use_unsloth=use_unsloth,
    )
    if result.ok:
        current.state_dict = result.new_state or current.state_dict
        save_model(current, checkpoint_path, format="safetensors")
        return StageResult(
            stage="distill", ok=True,
            message=result.message,
            checkpoint=checkpoint_path,
        )
    return StageResult(stage="distill", ok=False, message=result.message)
