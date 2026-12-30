"""Model loading and saving for GGUF and Safetensors formats.

Uses HuggingFace transformers + safetensors for Safetensors, and the gguf
python bindings (llama.cpp) for GGUF. All tensors are held as PyTorch tensors
on the best available device (CUDA preferred).

The GGUF reader is the maintained `gguf` package (llama.cpp bindings): its
`GGUFReader` memory-maps the file (SSD-streaming friendly, never reads the
whole file into RAM up front) and `gguf.quants.dequantize` handles every GGML
quantization type (F32, F16, BF16, Q4_0…Q8_K, …).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors.torch import load_file as sf_load_file, save_file as sf_save_file
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoConfig, AutoTokenizer

try:
    from gguf.gguf_reader import GGUFReader
    from gguf.quants import dequantize

    _GGUF_AVAILABLE = True
except Exception:  # pragma: no cover - gguf optional
    GGUFReader = None  # type: ignore
    dequantize = None  # type: ignore
    _GGUF_AVAILABLE = False

from .error import CUDAError, ModelLoadError, ModelSaveError


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE_MAP = {
    "fp32": torch.float32,
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
    "int8": torch.int8,
}

# GGUF value types we treat as strings when extracting metadata.
_GGUF_VALUE_STRING = 11


@dataclass(eq=False)
class ModelContainer:
    """In-memory representation of a model ready for compression.

    Tensors may live in three tiers:

    * SSD — the backing model file (memory-mapped when streaming).
    * RAM — resident ``state_dict`` tensors (CPU).
    * GPU — tensors moved onto ``DEVICE`` for compute, then offloaded back.

    ``placement`` maps tensor name -> device ("cpu" | "cuda") and drives where
    ``load_tensor`` returns each tensor. Stages that support offloading
    (svd, prune, precision, quantize, factor) process one tensor at a time so
    models larger than GPU VRAM can still be compressed.
    """

    path: Path
    state_dict: dict[str, torch.Tensor]
    config: dict[str, Any]
    format: str  # "safetensors" or "gguf"
    metadata: dict[str, Any] = field(default_factory=dict)
    placement: dict[str, str] = field(default_factory=dict)  # tensor name -> device
    streaming: bool = False
    _sf_handle: Any = field(default=None, repr=False)

    @property
    def device(self) -> str:
        return DEVICE

    def tensor_names(self) -> list[str]:
        """All tensor names known to the container (resident or on disk)."""
        if self.streaming and self._sf_handle is not None:
            return list(self._sf_handle.keys())
        return list(self.state_dict.keys())

    def load_tensor(self, name: str) -> torch.Tensor:
        """Return the tensor for ``name`` on its placed device.

        Faults the tensor in from the mmap'd backing file when streaming and it
        is not already resident in RAM.
        """
        if name in self.state_dict:
            tensor = self.state_dict[name]
        else:
            if not self.streaming or self._sf_handle is None:
                raise KeyError(
                    f"Tensor {name!r} is not resident and streaming is disabled"
                )
            # safetensors safe_open tensors are mmap-backed: fault in from SSD.
            tensor = self._sf_handle.get_tensor(name)
            self.state_dict[name] = tensor.cpu().contiguous()
            tensor = self.state_dict[name]

        dev = self.placement.get(name, DEVICE)
        if str(tensor.device) != dev and dev in ("cpu", "cuda"):
            tensor = tensor.to(dev)
        return tensor

    def store_tensor(self, name: str, tensor: torch.Tensor) -> None:
        """Store ``tensor`` as resident (RAM) and record cpu placement."""
        self.state_dict[name] = tensor.detach().cpu().contiguous()
        self.placement[name] = "cpu"

    def offload(self, name: str, device: str) -> None:
        """Move the resident tensor for ``name`` to ``device`` and record it."""
        dev = str(device)
        self.placement[name] = dev
        if name in self.state_dict:
            self.state_dict[name] = self.state_dict[name].to(dev)

    def to(self, device: str | torch.device) -> "ModelContainer":
        dev = str(device)
        for name in list(self.state_dict.keys()):
            self.state_dict[name] = self.state_dict[name].to(dev)
            self.placement[name] = dev
        return self

    def cuda(self) -> "ModelContainer":
        if not torch.cuda.is_available():
            raise CUDAError("CUDA is not available on this system")
        return self.to("cuda")

    def cpu(self) -> "ModelContainer":
        return self.to("cpu")


def _is_gguf(path: Path) -> bool:
    return path.suffix.lower() == ".gguf"


def _is_safetensors(path: Path) -> bool:
    return path.suffix.lower() in (".safetensors", ".bin") or path.is_dir()


def load_model(
    path: Path | str,
    force_cpu: bool = False,
    streaming: bool = False,
) -> ModelContainer:
    """Load a model from GGUF or Safetensors into a ModelContainer.

    With ``streaming=True`` (Safetensors only), tensors are faulted in from the
    memory-mapped backing file on demand instead of being read up front — the
    SSD-streaming tier. GGUF files are always memory-mapped by the `gguf`
    reader itself.
    """
    p = Path(path)
    if not p.exists():
        raise ModelLoadError(f"Model path does not exist: {p}")

    device = "cpu" if force_cpu else DEVICE

    if _is_gguf(p):
        return _load_gguf(p, device)
    return _load_safetensors(p, device, streaming=streaming)


def _load_safetensors(path: Path, device: str, streaming: bool = False) -> ModelContainer:
    try:
        if path.is_dir():
            # Look for model.safetensors inside the directory
            sf_path = path / "model.safetensors"
            if not sf_path.exists():
                safetensors_files = list(path.glob("*.safetensors"))
                if not safetensors_files:
                    raise ModelLoadError(f"No .safetensors file found in {path}")
                sf_path = safetensors_files[0]
        else:
            sf_path = path

        if streaming:
            # Memory-map the file; tensors are faulted in on demand via
            # ModelContainer.load_tensor (SSD streaming, RAM resident cache).
            handle = safe_open(str(sf_path), framework="pt")
            return ModelContainer(
                path=sf_path,
                state_dict={},
                config={},
                format="safetensors",
                metadata={"source": str(sf_path), "streaming": True},
                placement={},
                streaming=True,
                _sf_handle=handle,
            )

        state_dict = sf_load_file(str(sf_path), device=device)

        # Try to load config + tokenizer metadata
        config = {}
        config_path = path / "config.json" if path.is_dir() else None
        if config_path and config_path.exists():
            config = json.loads(config_path.read_text())

        return ModelContainer(
            path=sf_path,
            state_dict=state_dict,
            config=config,
            format="safetensors",
            metadata={"source": str(sf_path)},
        )
    except Exception as exc:
        raise ModelLoadError(f"Failed to load Safetensors model from {path}: {exc}") from exc


def _gguf_field_value(field: Any) -> Any:
    """Extract a scalar/string metadata value from a GGUF ReaderField."""
    parts = [np.ascontiguousarray(part) for part in field.parts]
    if not parts:
        return None
    val = parts[-1]
    if val.dtype == np.uint8 and val.size > 1:
        # String (or opaque bytes) value — decode when valid UTF-8.
        try:
            return val.tobytes().decode("utf-8")
        except UnicodeDecodeError:
            return val.tolist()
    if val.size == 1:
        return val.reshape(())[0].item()
    return val.tolist()


def _load_gguf(path: Path, device: str) -> ModelContainer:
    if not _GGUF_AVAILABLE:
        raise ModelLoadError("GGUF loading requires the `gguf` package (pip install gguf)")

    try:
        # GGUFReader memory-maps the file: tensor data is faulted in from SSD
        # as it is read, so the whole file never needs to reside in RAM.
        reader = GGUFReader(str(path))

        state_dict: dict[str, torch.Tensor] = {}
        placement: dict[str, str] = {}
        for tensor in reader.tensors:
            # Dequantize whatever GGML type the tensor is stored as (f32, f16,
            # bf16, Q4_0 … Q8_K, …) into a plain float32 numpy array.
            data = dequantize(tensor.data, tensor.tensor_type)
            # GGUF stores dimensions in ggml order (reversed vs. PyTorch),
            # so reverse them back: GGUF [in, out] -> PyTorch (out, in).
            dims = [int(d) for d in reversed(tensor.shape)]
            # np.array(..., copy=True): dequantize returns views of the
            # mmap'd file (read-only); torch.from_numpy requires writeable.
            t = torch.from_numpy(np.array(data, copy=True)).reshape(dims)
            state_dict[tensor.name] = t.to(device=device)
            placement[tensor.name] = device

        config: dict[str, Any] = {}
        for key in (
            "GGUF.version",
            "general.architecture",
            "general.name",
            "general.file_type",
            "llama.vocab_size",
            "llama.context_length",
            "llama.embedding_length",
            "llama.block_count",
            "llama.feed_forward_length",
            "llama.attention.head_count",
            "llama.attention.head_count_kv",
            "llama.layer_norm_rms_epsilon",
        ):
            if key in reader.fields:
                try:
                    config[key] = _gguf_field_value(reader.fields[key])
                except Exception:
                    pass

        return ModelContainer(
            path=path,
            state_dict=state_dict,
            config=config,
            format="gguf",
            metadata={"source": str(path)},
            placement=placement,
        )
    except Exception as exc:
        raise ModelLoadError(f"Failed to load GGUF model from {path}: {exc}") from exc


def save_model(container: ModelContainer, output: Path | str, format: str = "safetensors") -> None:
    """Save a ModelContainer to disk in the given format."""
    out = Path(output)
    out.parent.mkdir(parents=True, exist_ok=True)

    try:
        if format == "safetensors":
            _save_safetensors(container, out)
        elif format == "gguf":
            _save_gguf(container, out)
        elif format == "both":
            _save_safetensors(container, out.with_suffix(".safetensors"))
            _save_gguf(container, out.with_suffix(".gguf"))
        else:
            raise ModelSaveError(f"Unknown save format: {format}")
    except Exception as exc:
        raise ModelSaveError(f"Failed to save model to {out}: {exc}") from exc


def _save_safetensors(container: ModelContainer, output: Path) -> None:
    if container.streaming and container._sf_handle is not None:
        # Flush every tensor: resident (possibly modified) tensors take
        # precedence; anything else is faulted in from the mmap'd backing file.
        tensors: dict[str, torch.Tensor] = {}
        for name in container.tensor_names():
            if name in container.state_dict:
                tensors[name] = container.state_dict[name]
            else:
                tensors[name] = container._sf_handle.get_tensor(name)
        tensors = {k: v.cpu().contiguous() for k, v in tensors.items()}
    else:
        tensors = {k: v.cpu().contiguous() for k, v in container.state_dict.items()}
    # safetensors metadata values must be strings.
    metadata = {k: str(v) for k, v in container.metadata.items()}
    sf_save_file(tensors, str(output), metadata=metadata)


def _save_gguf(container: ModelContainer, output: Path) -> None:
    if not _GGUF_AVAILABLE:
        raise ModelSaveError("GGUF saving requires the `gguf` package")

    try:
        from gguf import GGUFWriter

        writer = GGUFWriter(str(output), "llama")
        for name, tensor in container.state_dict.items():
            data = tensor.cpu().contiguous().numpy()
            writer.add_tensor(name, data)
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()
    except Exception as exc:
        raise ModelSaveError(f"Failed to save GGUF model to {output}: {exc}") from exc


def get_layer_tensors(container: ModelContainer, layer_pattern: str = "weight") -> dict[str, torch.Tensor]:
    """Return tensors matching a pattern (e.g., all weight matrices)."""
    return {k: v for k, v in container.state_dict.items() if layer_pattern in k.lower()}
