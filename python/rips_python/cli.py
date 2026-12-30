"""Command-line entry point for the RIPS Python backend.

Invoked by the Rust orchestrator via `python -m rips_python.cli <subcommand> ...`.
Each subcommand runs one or more pipeline stages and prints a JSON result line
to stdout so the Rust side can parse stage outcomes.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .pipeline import run_pipeline, StageResult
from .analysis import analyze_model
from .finetune import finetune_model
from .distill import distill_model
from .export import export_model
from .error import RIPSError


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rips_python.cli",
        description="RIPS Python backend — model compression pipeline",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # compress
    p = sub.add_parser("compress", help="Run the full compression pipeline")
    p.add_argument("input", type=Path, help="Input model path (GGUF or Safetensors)")
    p.add_argument("output", type=Path, help="Output model path")
    p.add_argument("--stages", type=str, default=None, help="Comma-separated stage list")
    p.add_argument("--dataset", type=str, default=None, help="Runtime dataset (HF id or local .csv/.json)")
    p.add_argument("--teacher", type=str, default=None, help="Teacher model id for distillation")
    p.add_argument("--resume", type=Path, default=None, help="Resume from checkpoint dir")
    p.add_argument("--error-budget", type=float, default=0.05, help="Max reconstruction error per stage (0.0 = disabled)")
    p.add_argument("--unsloth", type=str, default="true", help="Use unsloth if available")
    p.add_argument("--stream", type=str, default="false", help="Stream tensors from the mmap'd model file instead of loading all at once")
    p.add_argument("--offload-device", type=str, default="cpu", help="Device to offload resident tensors to after each stage (cpu|cuda)")

    # analyze
    p = sub.add_parser("analyze", help="Run activation/importance analysis")
    p.add_argument("input", type=Path, help="Input model path")
    p.add_argument("--dataset", type=str, default=None, help="Runtime dataset")

    # finetune
    p = sub.add_parser("finetune", help="Fine-tune a model on the dataset")
    p.add_argument("input", type=Path, help="Input model path")
    p.add_argument("output", type=Path, help="Output model path")
    p.add_argument("--dataset", type=str, default=None, help="Runtime dataset")
    p.add_argument("--unsloth", type=str, default="true", help="Use unsloth if available")

    # distill
    p = sub.add_parser("distill", help="Distill a teacher into a student")
    p.add_argument("teacher", type=Path, help="Teacher model path or id")
    p.add_argument("student", type=Path, help="Student model path")
    p.add_argument("output", type=Path, help="Output model path")
    p.add_argument("--dataset", type=str, default=None, help="Runtime dataset")
    p.add_argument("--unsloth", type=str, default="true", help="Use unsloth if available")

    # export
    p = sub.add_parser("export", help="Export a model to GGUF and/or Safetensors")
    p.add_argument("input", type=Path, help="Input model path")
    p.add_argument("output", type=Path, help="Output path")
    p.add_argument("--format", type=str, default="both", help="gguf, safetensors, or both")

    # pipeline
    p = sub.add_parser("pipeline", help="Run pipeline with checkpointing/resume")
    p.add_argument("input", type=Path, help="Input model path")
    p.add_argument("output", type=Path, help="Output model path")
    p.add_argument("--checkpoint-dir", type=Path, default=Path("./rips_checkpoints"))
    p.add_argument("--dataset", type=str, default=None, help="Runtime dataset")
    p.add_argument("--teacher", type=str, default=None, help="Teacher model for distillation")
    p.add_argument("--resume-from", type=str, default=None, help="Resume from a specific stage")
    p.add_argument("--unsloth", type=str, default="true", help="Use unsloth if available")
    p.add_argument("--stream", type=str, default="false", help="Stream tensors from the mmap'd model file instead of loading all at once")
    p.add_argument("--offload-device", type=str, default="cpu", help="Device to offload resident tensors to after each stage (cpu|cuda)")

    return parser


def _parse_bool(s: str) -> bool:
    return s.lower() in ("true", "1", "yes", "on")


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        # Convert Path args to str for functions that expect strings
        input_path = str(args.input) if hasattr(args, "input") else None
        output_path = str(args.output) if hasattr(args, "output") else None
        teacher_path = str(args.teacher) if hasattr(args, "teacher") else None
        student_path = str(args.student) if hasattr(args, "student") else None
        resume_path = str(args.resume) if hasattr(args, "resume") and args.resume else None
        checkpoint_dir = str(args.checkpoint_dir) if hasattr(args, "checkpoint_dir") else None

        if args.command == "compress":
            stages = [s.strip() for s in args.stages.split(",")] if args.stages else None
            results = run_pipeline(
                input_path=Path(input_path),
                output_path=Path(output_path),
                stages=stages,
                dataset=args.dataset,
                teacher=args.teacher,
                resume=Path(resume_path) if resume_path else None,
                error_budget=args.error_budget,
                use_unsloth=_parse_bool(args.unsloth),
                streaming=_parse_bool(args.stream),
                offload_device=args.offload_device,
            )
        elif args.command == "analyze":
            results = [analyze_model(input_path, dataset=args.dataset)]
        elif args.command == "finetune":
            results = [finetune_model(input_path, output_path, dataset=args.dataset, use_unsloth=_parse_bool(args.unsloth))]
        elif args.command == "distill":
            results = [distill_model(teacher_path, student_path, output_path, dataset=args.dataset, use_unsloth=_parse_bool(args.unsloth))]
        elif args.command == "export":
            results = [export_model(input_path, output_path, fmt=args.format)]
        elif args.command == "pipeline":
            results = run_pipeline(
                input_path=Path(input_path),
                output_path=Path(output_path),
                checkpoint_dir=Path(checkpoint_dir) if checkpoint_dir else None,
                dataset=args.dataset,
                teacher=args.teacher,
                resume_from=args.resume_from,
                use_unsloth=_parse_bool(args.unsloth),
                streaming=_parse_bool(args.stream),
                offload_device=args.offload_device,
            )
        else:  # pragma: no cover - argparse enforces required subcommand
            parser.print_help()
            return 2
    except RIPSError as exc:
        print(json.dumps({"ok": False, "error": str(exc)}), file=sys.stderr)
        return 1
    except Exception as exc:  # pragma: no cover - defensive
        print(json.dumps({"ok": False, "error": f"unexpected: {exc}"}), file=sys.stderr)
        return 1

    for result in results:
        if hasattr(result, "to_dict"):
            print(json.dumps(result.to_dict()))
        elif isinstance(result, dict):
            print(json.dumps(result))
        else:
            # dataclass (FinetuneResult, DistillResult)
            print(json.dumps({k: v for k, v in result.__dict__.items()}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
