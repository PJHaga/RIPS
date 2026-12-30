"""Dataset loading: Hugging Face hub or local .csv / .json files."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Iterator

from datasets import load_dataset, Dataset
from .error import DatasetError


def load_dataset_text(
    source: str | None,
    split: str = "train",
    text_column: str | None = None,
    max_samples: int | None = None,
) -> list[str]:
    """Load a text dataset from Hugging Face or a local .csv/.json file.

    Returns a list of text strings ready for calibration / fine-tuning.
    """
    if not source:
        raise DatasetError("No dataset source provided")

    p = Path(source)
    if p.exists():
        return _load_local(source, text_column=text_column, max_samples=max_samples)

    # Assume Hugging Face hub id
    try:
        ds = load_dataset(source, split=split)
    except Exception as exc:
        raise DatasetError(f"Failed to load dataset from Hugging Face: {source} ({exc})") from exc

    if isinstance(ds, Dataset):
        column = text_column or _guess_text_column(ds)
        texts = [row[column] for row in ds if row.get(column)]
    else:
        texts = [str(row) for row in ds]

    if max_samples:
        texts = texts[:max_samples]
    return texts


def _load_local(path: str, text_column: str | None, max_samples: int | None) -> list[str]:
    p = Path(path)
    suffix = p.suffix.lower()

    if suffix == ".csv":
        texts: list[str] = []
        with open(p, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            columns = reader.fieldnames or []
            column = text_column or (columns[0] if columns else None)
            if not column:
                raise DatasetError(f"No text column found in CSV: {p}")
            for row in reader:
                val = row.get(column, "")
                if val:
                    texts.append(val)
                    if max_samples and len(texts) >= max_samples:
                        break
        return texts

    if suffix == ".json":
        with open(p, encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list):
            texts = [str(item) for item in data if item]
        elif isinstance(data, dict):
            column = text_column or next(iter(data.keys()), None)
            if column:
                texts = [str(v) for v in data[column] if v] if isinstance(data[column], list) else [str(data[column])]
            else:
                texts = [json.dumps(data)]
        else:
            texts = [str(data)]
        if max_samples:
            texts = texts[:max_samples]
        return texts

    if suffix == ".jsonl":
        texts = []
        with open(p, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                if isinstance(obj, dict):
                    column = text_column or next(iter(obj.keys()), None)
                    texts.append(str(obj[column]) if column else json.dumps(obj))
                else:
                    texts.append(str(obj))
                if max_samples and len(texts) >= max_samples:
                    break
        return texts

    raise DatasetError(f"Unsupported local dataset format: {suffix}")


def _guess_text_column(ds: Dataset) -> str:
    """Heuristic: pick the first column that looks like text."""
    for col in ds.column_names:
        sample = ds[0][col] if len(ds) > 0 else None
        if isinstance(sample, str):
            return col
    return ds.column_names[0] if ds.column_names else "text"


def iter_batches(texts: list[str], batch_size: int, shuffle: bool = True) -> Iterator[list[str]]:
    """Yield batches of text."""
    import random

    indices = list(range(len(texts)))
    if shuffle:
        random.shuffle(indices)
    for i in range(0, len(texts), batch_size):
        batch = [texts[j] for j in indices[i : i + batch_size]]
        yield batch
