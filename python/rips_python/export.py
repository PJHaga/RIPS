"""Export a ModelContainer to GGUF and/or Safetensors."""

from __future__ import annotations

from pathlib import Path

from .model import ModelContainer, save_model
from .error import ModelSaveError


def export_model(
    container: ModelContainer | str,
    output: Path | str,
    fmt: str = "both",
) -> dict:
    """Export the container to the requested format(s).

    Returns a dict with stage-result-compatible fields.
    """
    if isinstance(container, str):
        from .model import load_model
        container = load_model(container, force_cpu=False)

    out = Path(output)
    out.parent.mkdir(parents=True, exist_ok=True)

    try:
        save_model(container, out, format=fmt)
    except Exception as exc:
        raise ModelSaveError(f"Export failed: {exc}") from exc

    return {
        "stage": "export",
        "ok": True,
        "reconstruction_error": None,
        "message": f"Exported to {out} (format={fmt})",
        "checkpoint": str(out),
    }
