"""Model loading and saving for GGUF and Safetensors formats.

Uses HuggingFace transformers + safetensors for Safetensors, and the gguf
python bindings (llama.cpp) for GGUF. All tensors are held as PyTorch tensors
on the best available device (CUDA preferred).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file as sf_load_file, save_file as sf_save_file
from safetensors.torch import save_file as _sf_save_file
from transformers import AutoModelForCausalLM, AutoConfig, AutoTokenizer

try:
    from gguf import GGUFWriter  # type: ignore
    _GGUF_AVAILABLE = True
except Exception:  # pragma: no cover - gguf optional
    GGUFWriter = None  # type: ignore
    _GGUF_AVAILABLE = False

from .error import ModelLoadError, ModelSaveError


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE_MAP = {
    "fp32": torch.float32,
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
    "int8": torch.int8,
}


@dataclass
class ModelContainer:
    """In-memory representation of a model ready for compression."""

    path: Path
    state_dict: dict[str, torch.Tensor]
    config: dict[str, Any]
    format: str  # "safetensors" or "gguf"
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def device(self) -> str:
        return DEVICE

    def to(self, device: str | torch.device) -> "ModelContainer":
        self.state_dict = {k: v.to(device) for k, v in self.state_dict.items()}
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


def load_model(path: Path | str, force_cpu: bool = False) -> ModelContainer:
    """Load a model from GGUF or Safetensors into a ModelContainer."""
    p = Path(path)
    if not p.exists():
        raise ModelLoadError(f"Model path does not exist: {p}")

    device = "cpu" if force_cpu else DEVICE

    if _is_gguf(p):
        return _load_gguf(p, device)
    return _load_safetensors(p, device)


def _load_safetensors(path: Path, device: str) -> ModelContainer:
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


def _load_gguf(path: Path, device: str) -> ModelContainer:
    if not _GGUF_AVAILABLE:
        raise ModelLoadError("GGUF loading requires the `gguf` package (pip install gguf)")

    try:
        import struct

        # Minimal GGUF read: we parse the header to extract tensor metadata,
        # then read each tensor into a torch tensor.
        # This is a simplified reader; for production, use llama.cpp's full reader.
        with open(path, "rb") as f:
            magic = f.read(4)
            if magic != b"GGUF":
                raise ModelLoadError(f"Not a valid GGUF file: {path}")

            version = struct.unpack("<I", f.read(4))[0]
            # Skip tensor count + kv count
            tensor_count = struct.unpack("<Q", f.read(8))[0]
            kv_count = struct.unpack("<Q", f.read(8))[0]

            # Skip key-value pairs
            for _ in range(kv_count):
                key_len = struct.unpack("<Q", f.read(8))[0]
                key_type = struct.unpack("<B", f.read(1))[0]
                f.read(key_len)  # key
                # Read value based on type (simplified: skip variable sizes)
                if key_type == 0:  # uint8
                    f.read(1)
                elif key_type == 1:  # int8
                    f.read(1)
                elif key_type == 2:  # uint16
                    f.read(2)
                elif key_type == 3:  # int16
                    f.read(2)
                elif key_type == 4:  # uint32
                    f.read(4)
                elif key_type == 5:  # int32
                    f.read(4)
                elif key_type == 6:  # uint64
                    f.read(8)
                elif key_type == 7:  # int64
                    f.read(8)
                elif key_type == 8:  # float32
                    f.read(4)
                elif key_type == 9:  # float64
                    f.read(8)
                elif key_type == 10:  # bool
                    f.read(1)
                elif key_type == 11:  # string
                    strlen = struct.unpack("<Q", f.read(8))[0]
                    f.read(strlen)
                elif key_type == 12:  # array
                    arr_type = struct.unpack("<B", f.read(1))[0]
                    arr_len = struct.unpack("<Q", f.read(8))[0]
                    elem_size = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 8, 7: 8, 8: 4, 9: 8}.get(arr_type, 1)
                    f.read(arr_len * elem_size)
                elif key_type == 13:  # int32 array
                    arr_len = struct.unpack("<Q", f.read(8))[0]
                    f.read(arr_len * 4)
                elif key_type == 14:  # uint32 array
                    arr_len = struct.unpack("<Q", f.read(8))[0]
                    f.read(arr_len * 4)
                elif key_type == 15:  # float32 array
                    arr_len = struct.unpack("<Q", f.read(8))[0]
                    f.read(arr_len * 4)
                elif key_type == 16:  # bool array
                    arr_len = struct.unpack("<Q", f.read(8))[0]
                    f.read(arr_len)
                elif key_type == 17:  # string array
                    arr_len = struct.unpack("<Q", f.read(8))[0]
                    for _ in range(arr_len):
                        strlen = struct.unpack("<Q", f.read(8))[0]
                        f.read(strlen)
                elif key_type == 18:  # uint16 array
                    arr_len = struct.unpack("<Q", f.read(8))[0]
                    f.read(arr_len * 2)
                elif key_type == 19:  # int16 array
                    arr_len = struct.unpack("<Q", f.read(8))[0]
                    f.read(arr_len * 2)
                elif key_type == 20:  # float64 array
                    arr_len = struct.unpack("<Q", f.read(8))[0]
                    f.read(arr_len * 8)
                elif key_type == 21:  # int64 array
                    arr_len = struct.unpack("<Q", f.read(8))[0]
                    f.read(arr_len * 8)
                elif key_type == 22:  # uint64 array
                    arr_len = struct.unpack("<Q", f.read(8))[0]
                    f.read(arr_len * 8)

            # Read tensors
            state_dict = {}
            for _ in range(tensor_count):
                name_len = struct.unpack("<Q", f.read(8))[0]
                tensor_name = f.read(name_len).decode("utf-8")
                tensor_dim_count = struct.unpack("<I", f.read(4))[0]
                dims = [struct.unpack("<Q", f.read(8))[0] for _ in range(tensor_dim_count)]
                tensor_type = struct.unpack("<I", f.read(4))[0]
                offset = struct.unpack("<Q", f.read(8))[0]

                # Map GGUF type to torch dtype
                # Simplified: assume f32 for now
                dtype = torch.float32
                numel = 1
                for d in dims:
                    numel *= d

                f.seek(offset)
                raw = f.read(numel * 4)
                tensor = torch.frombuffer(bytearray(raw), dtype=dtype).reshape(dims).clone()
                state_dict[tensor_name] = tensor.to(device)

        config = {"gguf_version": version, "tensor_count": tensor_count}
        return ModelContainer(
            path=path,
            state_dict=state_dict,
            config=config,
            format="gguf",
            metadata={"source": str(path)},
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
    tensors = {k: v.cpu().contiguous() for k, v in container.state_dict.items()}
    _sf_save_file(tensors, str(output), metadata=container.metadata)


def _save_gguf(container: ModelContainer, output: Path) -> None:
    if not _GGUF_AVAILABLE:
        raise ModelSaveError("GGUF saving requires the `gguf` package")

    try:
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
