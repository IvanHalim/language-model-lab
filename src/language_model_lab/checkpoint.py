"""Versioned inference exports and atomic, self-contained training snapshots."""

from dataclasses import asdict
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import random

import numpy as np
import torch

from .files import atomic_file
from .models import ModelConfig, build_model
from .tokenizers import tokenizer_from_dict


def save_checkpoint(directory, model, tokenizer, metadata=None, *, weights=None):
    directory = Path(directory)
    buffer = BytesIO()
    torch.save(
        {k: v.detach().cpu() for k, v in (model.state_dict() if weights is None else weights).items()}, buffer
    )
    raw = buffer.getvalue()
    payload = {
        "format_version": 2,
        "weights_sha256": sha256(raw).hexdigest(),
        "model": asdict(model.config),
        "tokenizer": tokenizer.to_dict(),
        "metadata": metadata or {},
    }
    with atomic_file(directory / "weights.pt") as stream:
        stream.write(raw)
    with atomic_file(directory / "checkpoint.json") as stream:
        stream.write(json.dumps(payload, ensure_ascii=False, indent=2).encode())


def load_checkpoint(directory, device="cpu"):
    directory = Path(directory)
    payload = json.loads((directory / "checkpoint.json").read_text(encoding="utf-8"))
    version = payload.get("format_version")
    if version not in (1, 2):
        raise ValueError("Unsupported inference checkpoint format")
    raw = (directory / "weights.pt").read_bytes()
    if version == 2 and sha256(raw).hexdigest() != payload["weights_sha256"]:
        raise ValueError("Inference weights digest mismatch; recreate the export from the training snapshot.")
    model = build_model(ModelConfig(**payload["model"]))
    tokenizer = tokenizer_from_dict(payload["tokenizer"])
    if tokenizer.vocab_size != model.config.vocab_size:
        raise ValueError("Tokenizer/model vocabulary mismatch")
    model.load_state_dict(torch.load(BytesIO(raw), map_location="cpu", weights_only=True), strict=True)
    model.to(device).eval()
    return model, tokenizer, payload["metadata"]


def rng_state(generator, device):
    kind, keys, pos, has_gauss, cached = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": (kind, keys.tolist(), pos, has_gauss, cached),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if device == "cuda" else [],
        "sampler": generator.get_state(),
    }


def restore_rng(state, generator):
    random.setstate(state["python"])
    kind, keys, pos, has_gauss, cached = state["numpy"]
    np.random.set_state((kind, np.asarray(keys, dtype=np.uint32), pos, has_gauss, cached))
    torch.set_rng_state(state["torch"])
    if state["cuda"]:
        torch.cuda.set_rng_state_all(state["cuda"])
    generator.set_state(state["sampler"])


def save_training(path, identity, state):
    with atomic_file(path) as stream:
        torch.save({"format": "lmlab-training", "version": 1, "identity": identity, "state": state}, stream)


def load_training(path):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("format") != "lmlab-training" or payload.get("version") != 1:
        raise ValueError("Expected a supported training snapshot. Inference weights cannot resume training.")
    return payload
