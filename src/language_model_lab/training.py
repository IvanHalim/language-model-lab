"""Deterministic CPU training and full, target-weighted evaluation."""

from dataclasses import dataclass, asdict
import math
import random
import time
import numpy as np
import torch
from torch.nn import functional as F
from .ngram import metric_summary


@dataclass
class TrainConfig:
    steps: int = 400
    batch_size: int = 64
    learning_rate: float = 0.003
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    eval_every: int = 100
    seed: int = 42
    device: str = "cpu"
    threads: int = 1

    def __post_init__(self):
        for field in ["steps", "batch_size", "eval_every", "threads"]:
            if getattr(self, field) < 1:
                raise ValueError(f"{field} must be positive")
        for field in ["learning_rate", "grad_clip"]:
            if getattr(self, field) <= 0 or not math.isfinite(getattr(self, field)):
                raise ValueError(f"{field} must be finite and positive")
        if self.weight_decay < 0 or not math.isfinite(self.weight_decay):
            raise ValueError("weight_decay must be finite and nonnegative")
        if self.device not in {"cpu", "cuda"}:
            raise ValueError("v1 supports cpu and cuda devices")
        if self.device == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA requested but unavailable; use --device cpu")


def seed_everything(seed, threads=1):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    # CPU is the supported reproducibility reference. CUDA kernel determinism can vary.
    torch.use_deterministic_algorithms(True, warn_only=True)


@torch.no_grad()
def evaluate(model, dataset, batch_size=256):
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    was_training = model.training
    device = next(model.parameters()).device
    model.eval()
    total = 0.0
    try:
        for start in range(0, len(dataset), batch_size):
            x, y = dataset.batch(range(start, min(start + batch_size, len(dataset))))
            # Sum in float64 on CPU to reduce dependence on evaluation batch size.
            losses = F.cross_entropy(model(x.to(device)), y.to(device), reduction="none")
            total += losses.double().sum().item()
    finally:
        model.train(was_training)
    return metric_summary(total, len(dataset), dataset.byte_count, dataset.unknown_count)


def train(model, train_data, validation_data, config, callback=None):
    """Train using uniformly sampled next-token targets, with replacement.

    Both MLP and GPT optimize ONE final-position target per sampled window.
    This makes context experiments easy to compare, but is less efficient than
    conventional GPT training that supervises every position in a sequence.
    Model initialization must be seeded BEFORE calling build_model.
    """
    model.to(config.device)
    generator = torch.Generator().manual_seed(config.seed)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    history = []
    initial = evaluate(model, validation_data)
    history.append({"step": 0, "train_nll": None, "validation_nll": initial["nll"]})
    started = time.perf_counter()
    running_loss, running_count = 0.0, 0
    for step in range(1, config.steps + 1):
        model.train()
        indices = torch.randint(len(train_data), (config.batch_size,), generator=generator)
        x, y = train_data.batch(indices)
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(x.to(config.device)), y.to(config.device))
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite loss at step {step}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
        optimizer.step()
        running_loss += loss.item()
        running_count += 1
        if step % config.eval_every == 0 or step == config.steps:
            metrics = evaluate(model, validation_data)
            row = {"step": step, "train_nll": running_loss / running_count, "validation_nll": metrics["nll"]}
            history.append(row)
            if callback:
                callback(step, row, model)
            running_loss, running_count = 0.0, 0
    model.eval()
    return {
        "history": history,
        "elapsed_seconds": time.perf_counter() - started,
        "training_config": asdict(config),
    }
