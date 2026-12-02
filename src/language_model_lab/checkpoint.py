"""Portable inference checkpoints: plain JSON plus a weights-only state dictionary."""

from dataclasses import asdict
import json
from pathlib import Path
import torch
from .models import ModelConfig, build_model
from .tokenizers import tokenizer_from_dict


def save_checkpoint(directory, model, tokenizer, metadata=None):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    temporary = directory / "weights.tmp"
    torch.save({k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, temporary)
    temporary.replace(directory / "weights.pt")
    payload = {
        "format_version": 1,
        "model": asdict(model.config),
        "tokenizer": tokenizer.to_dict(),
        "metadata": metadata or {},
    }
    (directory / "checkpoint.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def load_checkpoint(directory, device="cpu"):
    directory = Path(directory)
    payload = json.loads((directory / "checkpoint.json").read_text(encoding="utf-8"))
    if payload.get("format_version") != 1:
        raise ValueError("Unsupported checkpoint format")
    model = build_model(ModelConfig(**payload["model"]))
    tokenizer = tokenizer_from_dict(payload["tokenizer"])
    if tokenizer.vocab_size != model.config.vocab_size:
        raise ValueError("Tokenizer/model vocabulary mismatch")
    state = torch.load(directory / "weights.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    return model, tokenizer, payload["metadata"]
