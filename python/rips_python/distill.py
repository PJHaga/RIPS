"""Knowledge distillation: teacher-student KL divergence training."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch
import torch.nn.functional as F

from .model import ModelContainer, DEVICE, load_model, save_model
from .dataset import load_dataset_text, iter_batches
from .error import DatasetError


@dataclass
class DistillResult:
    ok: bool
    new_state: Optional[dict[str, torch.Tensor]] = None
    message: str = ""


def distill_model(
    teacher_path: str | Path,
    student_container: ModelContainer | str,
    output_path: Path | str,
    dataset: str | None = None,
    use_unsloth: bool = True,
    temperature: float = 2.0,
    alpha: float = 0.5,
    epochs: int = 1,
    max_samples: int = 1000,
) -> DistillResult:
    """Distill a teacher model into a student using KL divergence on logits.

    L = alpha * KL(student_logits/T || teacher_logits/T)
        + (1 - alpha) * CE(student_logits, labels)
    """
    if isinstance(student_container, str):
        from .model import load_model
        student_container = load_model(student_container, force_cpu=False)

    texts = load_dataset_text(dataset, max_samples=max_samples) if dataset else []
    if not texts:
        return DistillResult(
            ok=False, message="No dataset provided for distillation",
        )

    try:
        return _distill_pytorch(
            teacher_path=teacher_path,
            student=student_container,
            output_path=output_path,
            texts=texts,
            temperature=temperature,
            alpha=alpha,
            epochs=epochs,
        )
    except Exception as exc:  # pragma: no cover - fallback
        print(f"[distill] PyTorch path failed ({exc}); distillation skipped")
        return DistillResult(ok=False, message=str(exc))


def _distill_pytorch(
    teacher_path: str | Path,
    student: ModelContainer,
    output_path: Path | str,
    texts: list[str],
    temperature: float,
    alpha: float,
    epochs: int,
) -> DistillResult:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    # Load teacher
    teacher = AutoModelForCausalLM.from_pretrained(
        str(teacher_path),
        torch_dtype=torch.float16 if DEVICE == "cuda" else torch.float32,
    ).to(DEVICE)
    teacher.eval()

    # Load student (reuse student container's source if possible)
    try:
        student_model = AutoModelForCausalLM.from_pretrained(
            str(student.path.parent if student.path.is_file() else student.path),
            torch_dtype=torch.float16 if DEVICE == "cuda" else torch.float32,
        ).to(DEVICE)
        tokenizer = AutoTokenizer.from_pretrained(
            str(student.path.parent if student.path.is_file() else student.path)
        )
    except Exception:
        student_model = AutoModelForCausalLM.from_pretrained(
            str(teacher_path),
            torch_dtype=torch.float16 if DEVICE == "cuda" else torch.float32,
        ).to(DEVICE)
        tokenizer = AutoTokenizer.from_pretrained(str(teacher_path))

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    optimizer = torch.optim.AdamW(student_model.parameters(), lr=1e-4)

    for epoch in range(epochs):
        total_loss = 0.0
        count = 0
        for text in texts:
            enc = tokenizer(
                text, truncation=True, max_length=256,
                return_tensors="pt", padding="max_length",
            )
            input_ids = enc["input_ids"].to(DEVICE)
            attention_mask = enc["attention_mask"].to(DEVICE)
            labels = enc["input_ids"].to(DEVICE)

            with torch.no_grad():
                t_out = teacher(input_ids=input_ids, attention_mask=attention_mask)
                teacher_logits = t_out.logits

            s_out = student_model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            student_logits = s_out.logits
            ce_loss = s_out.loss if s_out.loss is not None else torch.tensor(0.0, device=DEVICE)

            # KL divergence on softened logits
            kl = F.kl_div(
                F.log_softmax(student_logits / temperature, dim=-1),
                F.softmax(teacher_logits / temperature, dim=-1),
                reduction="batchmean",
            ) * (temperature ** 2)

            loss = alpha * kl + (1.0 - alpha) * ce_loss
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()

            total_loss += loss.item()
            count += 1

        print(f"[distill] epoch {epoch + 1}/{epochs} loss={total_loss / max(count, 1):.4f}")

    student.state_dict = {k: v.detach().clone() for k, v in student_model.state_dict.items()}
    save_model(student, Path(output_path), format="safetensors")

    return DistillResult(
        ok=True,
        new_state=student.state_dict,
        message=f"Distillation complete ({epochs} epoch(s), {len(texts)} samples)",
    )
