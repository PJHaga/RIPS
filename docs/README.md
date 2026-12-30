# RIPS — Rust-based Inference model Preparation System

![Rust](https://img.shields.io/badge/rust-%23000000.svg?style=for-the-badge&logo=rust&logoColor=white) ![Python](https://img.shields.io/badge/python-%233670A0.svg?style=for-the-badge&logo=python&logoColor=ffdd54) [![License: MITNC-1.1](https://img.shields.io/badge/License-MITNC--1.1-red.svg)](https://github.com/the-shop/mitnc/blob/v1.1/LICENSE)

RIPS is a hybrid Rust + Python CLI tool that compresses extremely large LLM models using a multi-step, activation, and importance-aware pipeline. The goal is to reduce model size as much as possible while preserving inference behavior, using as many compression techniques as possible.

## Architecture

RIPS uses a **hybrid architecture**:

| Component | Language | Responsibility |
|-----------|----------|----------------|
| **CLI Orchestrator** | Rust | Parses commands, dispatches to Python backend via subprocess |
| **Preparation Backend** | Python | All model loading, compression, fine-tuning, and distillation |

The Rust binary is a thin orchestrator. It does not link against any ML libraries — it simply invokes `python -m rips_python.cli` with the appropriate arguments. This keeps the Rust build lightweight and avoids pulling heavy ML dependencies into the Rust toolchain.

### Directory Layout

```plaintext
e:\RIPS\
├── Cargo.toml              # Rust package manifest
├── Cargo.lock              # Rust lockfile
├── rips.bat                # Windows batch wrapper for the Python backend
├── .cargo\
│   └── config.toml         # Rust linker configuration
├── src\
│   ├── main.rs             # Rust CLI entry point
│   ├── lib.rs              # Rust crate root
│   └── orchestrator.rs     # Clap CLI definition + subprocess dispatch
├── python\
│   ├── pyproject.toml      # Python package metadata
│   ├── requirements.txt    # Python dependency list
│   └── rips_python\
│       ├── __init__.py     # Package init, exports RIPSError
│       ├── error.py        # Custom exception types
│       ├── cli.py          # Python CLI entry point (argparse)
│       ├── model.py        # Model loading/saving (GGUF, Safetensors)
│       ├── dataset.py      # Dataset loading (HF hub, local CSV/JSON)
│       ├── analysis.py     # Activation & importance profiling
│       ├── pipeline.py     # Pipeline orchestrator (stage runner)
│       ├── svd.py          # Low-rank SVD decomposition
│       ├── pruning.py      # Magnitude + activation-aware pruning
│       ├── precision.py    # Mixed-precision allocation
│       ├── quantization.py # Activation-aware quantization
│       ├── factor.py       # Custom edge-matrix factorization
│       ├── finetune.py     # Supervised fine-tuning (unsloth / PyTorch)
│       ├── distill.py      # Teacher-student knowledge distillation
│       └── export.py       # Model export to GGUF / Safetensors
├── target\                 # Rust build output (generated)
└── docs\
    └── README.md           # This file
        LICENSE.md          # Licensing information
```

---

## Installation

### Prerequisites

- **Python 3.10+** (tested on 3.15.3)
- **CUDA-capable NVIDIA GPU** (recommended; tested on GTX 1650 with CUDA 12.6)
- **Rust toolchain** (only needed if you want to build the Rust CLI from source)

### Python Backend (always required)

```bash
cd e:\RIPS\python
pip install -r requirements.txt
```

For CUDA acceleration, install the CUDA-enabled PyTorch wheel:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu126
```

For unsloth-based fine-tuning (optional but recommended):

```bash
pip install unsloth
```

### Rust CLI (optional — the `rips.bat` wrapper works without it)

The Rust CLI is a convenience wrapper. If you cannot build it due to Windows toolchain issues, use `rips.bat` directly or call `python -m rips_python.cli` from the `python/` directory.

To build the Rust CLI:

```bash
cd e:\RIPS
cargo build
```

If linking fails on Windows, ensure you have a working C toolchain (Visual Studio Build Tools with the C++ workload, or MinGW-w64 with a working `dlltool.exe`).

---

## Usage

### Via the batch wrapper (Windows)

```bash
e:\RIPS\rips.bat <command> [arguments]
```

### Via Python directly

```bash
cd e:\RIPS\python
set PYTHONPATH=e:\RIPS\python
python -m rips_python.cli <command> [arguments]
```

### CLI Commands

#### `compress` — Run the full compression pipeline

```bash
rips.bat compress <input> <output> [options]
```

| Argument | Description |
|----------|-------------|
| `INPUT` | Input model path (GGUF or Safetensors) |
| `OUTPUT` | Output model path |
| `--stages` | Comma-separated list of stages (default: all) |
| `--dataset` | Runtime dataset (Hugging Face id or local .csv/.json) |
| `--teacher` | Teacher model id for distillation |
| `--resume` | Resume from checkpoint directory |
| `--error-budget` | Max reconstruction error per stage (default: 0.05; set `0` to disable error checking and run every stage) |
| `--unsloth` | Use unsloth for fine-tuning if available (default: true) |
| `--stream` | Stream tensors from the mmap'd model file instead of loading all at once (SSD streaming; default: false) |
| `--offload-device` | Device to offload resident tensors to after each stage when streaming (cpu|cuda; default: cpu) |

Example:

```bash
rips.bat compress model.safetensors compressed.safetensors \
  --stages analyze,svd,prune,precision,quantize,factor,export \
  --dataset my_dataset.csv \
  --error-budget 0.05
```

#### `analyze` — Run activation/importance analysis

```bash
rips.bat analyze <input> [--dataset DATASET]
```

Profiles the model and reports per-layer sensitivity scores.

Example:

```bash
rips.bat analyze model.safetensors --dataset calibration.json
```

#### `finetune` — Fine-tune a model

```bash
rips.bat finetune <input> <output> [--dataset DATASET] [--unsloth true\|false]
```

Example:

```bash
rips.bat finetune compressed.safetensors finetuned.safetensors \
  --dataset my_dataset.csv \
  --unsloth true
```

#### `distill` — Distill a teacher into a student

```bash
rips.bat distill <teacher> <student> <output> [--dataset DATASET] [--unsloth true\|false]
```

Example:

```bash
rips.bat distill teacher_model.safetensors student_model.safetensors \
  distilled.safetensors --dataset my_dataset.csv
```

#### `export` — Export to GGUF and/or Safetensors

```bash
rips.bat export <input> <output> [--format gguf\|safetensors\|both]
```

Example:

```bash
rips.bat export compressed.safetensors final_model --format both
```

#### `pipeline` — Run pipeline with checkpointing/resume

```bash
rips.bat pipeline <input> <output> [--checkpoint-dir DIR] [--dataset DATASET] \
             [--teacher TEACHER] [--resume-from STAGE] [--unsloth true\|false]
```

Example:

```bash
rips.bat pipeline model.safetensors output.safetensors \
  --checkpoint-dir ./rips_checkpoints \
  --dataset my_dataset.csv \
  --resume-from svd
```

---

## Pipeline Stages

The pipeline runs stages in order. Each stage follows the **analyze → compress → measure → checkpoint** pattern:

1. **Analyze** — Collect activations and compute per-layer importance/sensitivity scores via calibration forward passes.
2. **SVD** — Apply truncated low-rank Singular Value Decomposition to weight matrices.
3. **Prune** — Remove low-magnitude weights, scaled by per-layer sensitivity (sensitive layers pruned less).
4. **Precision** — Allocate mixed precision: sensitive layers stay at fp32/fp16, insensitive layers demoted to int8.
5. **Quantize** — Activation-aware int8 quantization with per-group scaling.
6. **Factor** — Custom edge-matrix factorization: mask to active inference edges, then low-rank factor.
7. **Finetune** — Supervised fine-tuning on the runtime dataset (unsloth or PyTorch).
8. **Distill** — Teacher-student KL divergence distillation.
9. **Export** — Save the final model to GGUF and/or Safetensors.

Each stage computes a **reconstruction error** against the previous checkpoint. If the error exceeds the `--error-budget`, the stage is skipped with a warning. Set `--error-budget 0` to disable error checking entirely so every stage runs.

---

## Module Reference

### `error.py` — Custom Exceptions

| Class | Base | Description |
|-------|------|-------------|
| `RIPSError` | `Exception` | Base error for all RIPS failures |
| `ModelLoadError` | `RIPSError` | Model file cannot be loaded |
| `ModelSaveError` | `RIPSError` | Model file cannot be saved |
| `DatasetError` | `RIPSError` | Dataset cannot be loaded or is invalid |
| `StageError` | `RIPSError` | A pipeline stage failed |
| `CUDAError` | `RIPSError` | CUDA required but unavailable |

---

### `model.py` — Model Loading & Saving

Handles reading and writing GGUF and Safetensors model files. All tensors are held as PyTorch tensors on the best available device (CUDA preferred, CPU fallback).

**Constants:**

- `DEVICE` — `"cuda"` if available, otherwise `"cpu"`
- `DTYPE_MAP` — Maps string names to `torch.dtype` (`fp32`, `fp16`, `bf16`, `int8`)

**Classes:**

| Class | Description |
|-------|-------------|
| `ModelContainer` | In-memory model: `path`, `state_dict`, `config`, `format`, `metadata` |

**`ModelContainer` methods:**

| Method | Description |
|--------|-------------|
| `to(device)` | Move all tensors to a device |
| `cuda()` | Move to CUDA (raises `CUDAError` if unavailable) |
| `cpu()` | Move to CPU |

**Functions:**

| Function | Signature | Description |
|----------|-----------|-------------|
| `load_model` | `(path, force_cpu=False) -> ModelContainer` | Load a GGUF or Safetensors model |
| `save_model` | `(container, output, format="safetensors")` | Save a model to disk |
| `get_layer_tensors` | `(container, layer_pattern="weight") -> dict` | Filter tensors by name pattern |

**Format support:**

- **Safetensors**: Single `.safetensors` file or directory containing `model.safetensors`
- **GGUF**: `.gguf` files via the `gguf` python bindings (llama.cpp)

---

### `dataset.py` — Dataset Loading

Loads text datasets from Hugging Face Hub or local files for calibration, fine-tuning, and distillation.

**Functions:**

| Function | Signature | Description |
|----------|-----------|-------------|
| `load_dataset_text` | `(source, split="train", text_column=None, max_samples=None) -> list[str]` | Load texts from HF id or local `.csv`/`.json`/`.jsonl` |
| `iter_batches` | `(texts, batch_size, shuffle=True) -> Iterator[list[str]]` | Yield shuffled batches of text |

**Supported local formats:**

- `.csv` — Uses first column as text (or `--text-column`)
- `.json` — List of strings, or dict with a text key
- `.jsonl` — One JSON object per line

**Example:**

```python
from rips_python.dataset import load_dataset_text, iter_batches

texts = load_dataset_text("my_dataset.csv", max_samples=1000)
for batch in iter_batches(texts, batch_size=4):
    # process batch
```

---

### `analysis.py` — Activation & Importance Profiling

Runs calibration forward passes through the model to collect per-layer activation magnitudes and compute sensitivity scores. Sensitive layers (high activation × weight magnitude) are preserved more aggressively in later compression stages.

**Classes:**

| Class | Description |
|-------|-------------|
| `ActivationHook` | Captures activations for a module during forward passes |

**`ActivationHook` properties:**

| Property | Description |
|----------|-------------|
| `mean_activation` | Mean absolute activation across all captured forwards |
| `max_activation` | Max absolute activation |

**Functions:**

| Function | Signature | Description |
|----------|-----------|-------------|
| `analyze_model` | `(container, dataset=None, num_batches=8, batch_size=4) -> dict` | Run calibration and return sensitivity scores |

**`analyze_model` return dict:**

| Key | Type | Description |
|-----|------|-------------|
| `sensitivity` | `dict[str, float]` | Per-tensor sensitivity scores |
| `activations` | `dict[str, float]` | Per-tensor mean activation magnitudes |
| `max_sensitivity` | `float` | Maximum sensitivity across all layers |
| `num_layers` | `int` | Number of profiled layers |

---

### `svd.py` — Low-Rank SVD Decomposition

Applies truncated Singular Value Decomposition to each 2D weight matrix. The rank is chosen to retain a target fraction of singular value energy (default 95%).

**Functions:**

| Function | Signature | Description |
|----------|-----------|-------------|
| `svd_decompose` | `(state_dict, energy=0.95, min_rank=1, max_rank=None) -> dict` | Decompose all 2D weight matrices |
| `svd_decompose_container` | `(container, energy=0.95, min_rank=1, max_rank=None)` | In-place decomposition on a `ModelContainer` |

**Parameters:**

| Parameter | Default | Description |
|-----------|---------|-------------|
| `energy` | 0.95 | Fraction of singular value energy to retain |
| `min_rank` | 1 | Minimum rank per matrix |
| `max_rank` | None | Maximum rank per matrix (optional cap) |

Non-2D tensors (biases, embeddings, layernorm parameters) are copied unchanged.

---

### `pruning.py` — Magnitude & Activation-Aware Pruning

Removes weights based on magnitude, scaled by per-layer importance. Sensitive layers are pruned less aggressively. Supports both unstructured (element-wise) and structured (row/channel-wise) pruning.

**Functions:**

| Function | Signature | Description |
|----------|-----------|-------------|
| `prune_model` | `(state_dict, sensitivity=None, sparsity=0.3, structured=False, min_sparsity=0.05, max_sparsity=0.9) -> dict` | Prune weights by magnitude × importance |
| `prune_container` | `(container, sensitivity=None, sparsity=0.3, structured=False)` | In-place pruning on a `ModelContainer` |

**Parameters:**

| Parameter | Default | Description |
|-----------|---------|-------------|
| `sparsity` | 0.3 | Target fraction of weights to zero |
| `structured` | False | If True, prune entire rows (output channels) |
| `min_sparsity` | 0.05 | Per-layer minimum sparsity |
| `max_sparsity` | 0.9 | Per-layer maximum sparsity |

Sensitivity scaling: `layer_sparsity = sparsity / (1 + sensitivity)`. Highly sensitive layers are pruned less.

---

### `precision.py` — Mixed-Precision Allocation

Assigns each tensor a compute precision based on its sensitivity score. Sensitive layers stay at higher precision; insensitive layers are demoted to lower precision (int8) to save memory and bandwidth.

**Functions:**

| Function | Signature | Description |
|----------|-----------|-------------|
| `allocate_mixed_precision` | `(state_dict, sensitivity=None, fp32_threshold=0.7, fp16_threshold=0.3) -> dict` | Cast tensors to appropriate dtypes |
| `allocate_container` | `(container, sensitivity=None)` | In-place allocation on a `ModelContainer` |

**Precision rules:**

| Sensitivity | dtype | Description |
|-------------|-------|-------------|
| >= 0.7 | `float32` | Most sensitive — full precision |
| 0.3 – 0.7 | `float16` | Moderately sensitive — half precision |
| < 0.3 | `int8` | Least sensitive — 8-bit quantized storage |

---

### `quantization.py` — Activation-Aware Quantization

Quantizes floating-point tensors to lower bit-widths (default int8) using per-group scaling. Sensitive layers use a finer scale (less aggressive clamping) to preserve accuracy.

**Functions:**

| Function | Signature | Description |
|----------|-----------|-------------|
| `quantize_model` | `(state_dict, sensitivity=None, bits=8, group_size=64) -> dict` | Quantize tensors to `bits`-bit integers |
| `quantize_container` | `(container, sensitivity=None, bits=8)` | In-place quantization on a `ModelContainer` |

**Parameters:**

| Parameter | Default | Description |
|-----------|---------|-------------|
| `bits` | 8 | Target bit-width |
| `group_size` | 64 | Group size for per-group scaling (larger matrices) |

The quantization scale is adjusted by sensitivity: `scale = abs_max / (qmax * (1 + 0.5 * sensitivity))`, so sensitive layers retain more dynamic range.

---

### `factor.py` — Custom Edge-Matrix Factorization

Implements the custom edge-matrix approach: multiplies weights into the inference edges actually used, then factors the result into a smaller matrix approximating the same inference behavior.

**Process:**

1. Compute an edge mask — zero out input columns whose activations are negligible.
2. Use column-wise magnitude as a proxy for edge importance; keep the most important edges.
3. Apply truncated SVD to the masked matrix at a target rank ratio.

**Functions:**

| Function | Signature | Description |
|----------|-----------|-------------|
| `edge_factorize` | `(state_dict, activations=None, rank_ratio=0.5, activation_threshold=1e-4) -> dict` | Factorize all 2D weight matrices |
| `factorize_container` | `(container, activations=None, rank_ratio=0.5)` | In-place factorization on a `ModelContainer` |

**Parameters:**

| Parameter | Default | Description |
|-----------|---------|-------------|
| `rank_ratio` | 0.5 | Target fraction of original rank to keep |
| `activation_threshold` | 1e-4 | Activation magnitude below which an edge is pruned |

---

### `pipeline.py` — Pipeline Orchestrator

The core stage runner. Implements the **analyze → compress → measure → checkpoint** pattern for every stage.

**Classes:**

| Class | Fields | Description |
|-------|--------|-------------|
| `StageResult` | `stage`, `ok`, `reconstruction_error`, `message`, `checkpoint` | Result of a single pipeline stage |

**`StageResult.to_dict()`** returns a JSON-serializable dict.

**Functions:**

| Function | Signature | Description |
|----------|-----------|-------------|
| `run_pipeline` | `(input_path, output_path, stages=None, dataset=None, teacher=None, resume=None, error_budget=0.05, checkpoint_dir=None, resume_from=None, use_unsloth=True) -> list[StageResult]` | Run the full pipeline |

**Default stage order:**

```plaintext
analyze → svd → prune → precision → quantize → factor → finetune → distill → export
```

**Error budget:** If a stage's reconstruction error exceeds `--error-budget`, the stage is skipped (marked `ok=False`) and the previous checkpoint is retained.

---

### `cli.py` — Python CLI Entry Point

Argparse-based CLI invoked by the Rust orchestrator (or directly via `python -m rips_python.cli`). Each subcommand prints JSON result lines to stdout.

**Subcommands:** `compress`, `analyze`, `finetune`, `distill`, `export`, `pipeline`

All subcommands accept `--dataset` (HF id or local path) and `--unsloth` (true/false) flags where applicable.

---

### `finetune.py` — Supervised Fine-Tuning

Fine-tunes a compressed model on the runtime dataset. Tries **unsloth** first (if installed and requested), then falls back to standard PyTorch, then to a lightweight state-dict training fallback.

**Functions:**

| Function | Signature | Description |
|----------|-----------|-------------|
| `finetune_model` | `(container, output_path, dataset=None, use_unsloth=True, epochs=1, learning_rate=2e-4, max_samples=1000) -> FinetuneResult` | Fine-tune the model |

**`FinetuneResult`:** `ok` (bool), `new_state` (dict or None), `message` (str)

**Training approaches (in order of preference):**

1. **unsloth** — 4-bit QLoRA with `FastLanguageModel`, trains LoRA adapters on `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`
2. **PyTorch** — Standard `Trainer` with `TrainingArguments` on a causal LM
3. **State-dict fallback** — Simple linear adapter training on flattened weights (last resort)

---

### `distill.py` — Knowledge Distillation

Distills a teacher model into a student using KL divergence on softened logits:

```plaintext
L = alpha * KL(student/T || teacher/T) + (1 - alpha) * CE(student, labels)
```

**Functions:**

| Function | Signature | Description |
|----------|-----------|-------------|
| `distill_model` | `(teacher_path, student_container, output_path, dataset=None, use_unsloth=True, temperature=2.0, alpha=0.5, epochs=1, max_samples=1000) -> DistillResult` | Distill teacher into student |

**`DistillResult`:** `ok` (bool), `new_state` (dict or None), `message` (str)

**Parameters:**

| Parameter | Default | Description |
|-----------|---------|-------------|
| `temperature` | 2.0 | Softening temperature for KL divergence |
| `alpha` | 0.5 | Weight of KL loss vs cross-entropy loss |
| `epochs` | 1 | Number of training epochs |

---

### `export.py` — Model Export

Exports a `ModelContainer` to GGUF and/or Safetensors format.

**Functions:**

| Function | Signature | Description |
|----------|-----------|-------------|
| `export_model` | `(container, output, fmt="both") -> dict` | Export to requested format(s) |

**`fmt` options:** `"gguf"`, `"safetensors"`, `"both"`

---

## Example Workflows

### Basic compression

```bash
rips.bat compress large_model.safetensors compressed.safetensors \
  --dataset calibration.csv \
  --error-budget 0.05
```

### Selective stages (skip fine-tuning/distillation)

```bash
rips.bat compress large_model.safetensors compressed.safetensors \
  --stages analyze,svd,prune,precision,quantize,factor,export \
  --dataset calibration.csv
```

### Resume from a checkpoint

```bash
rips.bat pipeline large_model.safetensors final.safetensors \
  --checkpoint-dir ./rips_checkpoints \
  --resume-from quantize \
  --dataset calibration.csv
```

### Export only (convert format)

```bash
rips.bat export model.safetensors model_converted --format both
```

### SSD streaming & RAM offloading

For models larger than GPU VRAM, enable streaming so tensors are faulted in from the memory-mapped model file on demand instead of being loaded up front:

```bash
rips.bat compress large_model.gguf compressed.safetensors \
  --stages analyze,svd,prune,precision,quantize,factor,export \
  --error-budget 0.05 --stream --offload-device cpu
```

With `--stream`, the backing file (GGUF or Safetensors) is memory-mapped and each compression stage processes one tensor at a time: load from SSD/RAM → compute on GPU → offload back to RAM. At most one tensor resides on the accelerator at a time. Use `--offload-device cuda` to keep resident tensors on GPU between stages (fits only if the whole model fits in VRAM).

## Reporting Issues

RIPS is an actively developed project and unexpexted behavior or compatibility issues are extremely likely. Although measures were taken to minimize these issues there is still a possibillity of issues.

If you encounter an issue, please open a Github issue containing:

1. Operating system
2. Python and Pytorch versions
3. GPU model and available VRAM
4. Model architechture and file format
5. Command used
6. Error output or traceback

Seggestions and compatibility feedback are absolutely welcome.

## Development Notes

### Rust Build Issues on Windows

The Rust CLI build currently requires a working Windows C toolchain. The `windows-sys` crate invokes `dlltool.exe` during build, which may fail with `CreateProcess` errors on some MinGW installations. Solutions:

1. Install **Visual Studio Build Tools** with the **C++ workload** (`Microsoft.VisualStudio.Workload.VCTools`) and **Windows 10 SDK**
2. Use a MinGW-w64 distribution with a working `dlltool.exe`
3. Alternatively, use the `rips.bat` wrapper which only requires Python

### Adding a New Compression Stage

1. Create a new module in `python/rips_python/` (e.g., `my_stage.py`)
2. Implement a function that takes `state_dict` and returns a new `state_dict`
3. Add the stage to `pipeline.py`'s `DEFAULT_STAGES` list
4. Add a dispatch branch in `pipeline.py::_run_single_stage`
5. Add the CLI flag in `cli.py` and `orchestrator.rs`

### Sensitivity Scoring

Sensitivity = `mean_activation × weight_magnitude`. This is used across pruning, precision, and quantization to ensure important layers are preserved. Layers with high activation during calibration and large weight magnitudes receive higher sensitivity scores.

### Error Budget

The `--error-budget` parameter (default 0.05) controls how much reconstruction error each stage is allowed to introduce. Stages that exceed the budget are skipped. Set to `0.0` to disable error checking (all stages always run).

---

## License

Distributed under the MITNC License. See `LICENSE.md` for more information.
