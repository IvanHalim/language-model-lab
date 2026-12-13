"""Inspectable CPU training with token-weighted loss, work accounting and exact continuation."""

from dataclasses import dataclass, asdict
import math
import random
import time

import numpy as np
import torch
from torch.nn import functional as F

from .checkpoint import restore_rng, rng_state
from .data import IGNORE, SequenceDataset
from .models import MiniGPT
from .ngram import metric_summary
from .tokenizers import PAD

EVALUATION_PROTOCOL = "maximal-window-evaluation-v1"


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
    mode: str = "final"
    vary_context: bool = False
    sequence_layout: str = "fixed"
    max_targets: int | None = None
    max_update_seconds: float | None = None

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
            raise ValueError("Use a cpu or cuda device.")
        if self.device == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA requested but unavailable; use --device cpu")
        if self.mode not in {"sequence", "final"} or (self.vary_context and self.mode != "final"):
            raise ValueError("Use sequence or final mode. Varied context applies to final targets.")
        if self.sequence_layout not in {"fixed", "all_offsets"} or (
            self.mode == "final" and self.sequence_layout != "fixed"
        ):
            raise ValueError("all_offsets requires sequence mode.")
        if self.max_targets is not None and (not isinstance(self.max_targets, int) or self.max_targets < 1):
            raise ValueError("max_targets must be a positive integer")
        if self.max_update_seconds is not None and not (0 < self.max_update_seconds < math.inf):
            raise ValueError("max_update_seconds must be finite and positive")


def seed_everything(seed, threads=1):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True, warn_only=True)


@torch.no_grad()
def evaluate(model, dataset, batch_size=256):
    """Maximal sliding histories. Overlap reuses inputs, never the scored target."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    was_training = model.training
    device = next(model.parameters()).device
    model.eval()
    total = 0.0
    try:
        for start in range(0, len(dataset), batch_size):
            x, y = dataset.batch(range(start, min(start + batch_size, len(dataset))))
            losses = F.cross_entropy(model(x.to(device)), y.to(device), reduction="none")
            total += losses.double().sum().item()
    finally:
        model.train(was_training)
    return metric_summary(
        total, len(dataset), dataset.byte_count, dataset.unknown_count, dataset.character_count
    )


def draw_batch(data, sequences, config, generator, remaining=None):
    """Return inputs, labels, corpus target locations and visible length at each scored logit."""
    count = len(sequences) if sequences is not None else len(data)
    indices = torch.randint(count, (config.batch_size,), generator=generator)
    if sequences is not None:
        locations = sequences.target_locations(indices)
        x, y = sequences.shifted(locations)
        lengths = (x != PAD).long().cumsum(1)
    else:
        locations = data.positions[indices]
        x, y = data.batch(indices)
        if config.vary_context:
            limits = torch.randint(1, data.context_length + 1, (len(x), 1), generator=generator)
            x = x.masked_fill(data.offsets < -limits, PAD)
        lengths = (x != PAD).sum(1)
    if remaining is not None:
        # Only the last partial batch can be trimmed. Preserve the row-major prefix of real labels.
        rank = (y != IGNORE).flatten().long().cumsum(0).reshape_as(y)
        y = y.masked_fill(rank > remaining, IGNORE)
    scored = y != IGNORE
    return x, y, locations[scored], lengths[scored]


def _new_progress(model, data, validation):
    initial = evaluate(model, validation)
    return {
        "step": 0,
        "finished": False,
        "targets": 0,
        "bytes": 0,
        "interval_loss": 0.0,
        "interval_targets": 0,
        "elapsed_seconds": 0.0,
        "update_seconds": 0.0,
        "timing_curve": [],
        "history": [{"step": 0, "targets": 0, "train_nll": None, "validation_nll": initial["nll"]}],
        "best_row": None,
        "best_weights": None,
        "seen": torch.zeros(len(data.tokens), dtype=torch.bool),
        "contexts": torch.zeros(data.context_length + 1, dtype=torch.long),
        "target_ids": torch.zeros(model.config.vocab_size, dtype=torch.long),
    }


def train(model, train_data, validation_data, config, callback=None):
    """Train a fresh predictor. Seed before building the model. Use runner.resume_experiment for continuation."""
    return _train_loop(model, train_data, validation_data, config, callback)


def _train_loop(
    model, train_data, validation_data, config, callback=None, *, state=None, persist=None, stop_after=None
):
    """Shared update loop. The file runner verifies the complete run identity before passing saved state."""
    if config.mode == "sequence" and not isinstance(model, MiniGPT):
        raise ValueError("Sequence supervision requires a GPT.")
    if stop_after is not None and not 1 <= stop_after <= config.steps:
        raise ValueError("stop_after must be an absolute step inside the configured run.")
    sequences = SequenceDataset(train_data, config.sequence_layout) if config.mode == "sequence" else None
    model.to(config.device)
    generator = torch.Generator().manual_seed(config.seed)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )

    def snapshot(evaluated):
        persist(
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": None,
                "rng": rng_state(generator, config.device),
                "progress": progress,
            },
            evaluated,
        )

    if state is None:
        progress = _new_progress(model, train_data, validation_data)
        if persist:
            snapshot(False)
    else:
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        restore_rng(state["rng"], generator)
        progress = state["progress"]
        if stop_after is not None and stop_after <= progress["step"]:
            raise ValueError("stop_after must be later than the saved update.")
    prior_elapsed = progress["elapsed_seconds"]
    started = time.perf_counter()
    for step in range(progress["step"] + 1, config.steps + 1):
        if progress["finished"]:
            break
        tick = time.perf_counter()
        model.train()
        remaining = None if config.max_targets is None else config.max_targets - progress["targets"]
        x, y, locations, lengths = draw_batch(train_data, sequences, config, generator, remaining)
        optimizer.zero_grad(set_to_none=True)
        x_device = x.to(config.device)
        logits = model.sequence_logits(x_device) if sequences is not None else model(x_device)
        loss = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]), y.flatten().to(config.device), ignore_index=IGNORE
        )
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite loss at step {step}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
        optimizer.step()
        n = locations.numel()
        progress["interval_loss"] += loss.item() * n
        progress["interval_targets"] += n
        progress["step"] = step
        progress["targets"] += n
        progress["bytes"] += int(train_data.byte_lengths[locations].sum())
        progress["seen"][locations] = True
        progress["contexts"] += torch.bincount(lengths, minlength=len(progress["contexts"]))
        progress["target_ids"] += torch.bincount(
            train_data.tokens[locations], minlength=len(progress["target_ids"])
        )
        if config.device == "cuda":
            torch.cuda.synchronize()
        progress["update_seconds"] += time.perf_counter() - tick
        progress["finished"] = (
            step == config.steps
            or progress["targets"] == config.max_targets
            or (
                config.max_update_seconds is not None
                and progress["update_seconds"] >= config.max_update_seconds
            )
        )
        evaluated = step % config.eval_every == 0 or progress["finished"]
        if evaluated:
            val = evaluate(model, validation_data)
            row = {
                "step": step,
                "targets": progress["targets"],
                "train_nll": progress["interval_loss"] / progress["interval_targets"],
                "validation_nll": val["nll"],
            }
            progress["history"].append(row)
            progress["timing_curve"].append({"step": step, "update_seconds": progress["update_seconds"]})
            progress["interval_loss"], progress["interval_targets"] = 0.0, 0
            if progress["best_row"] is None or row["validation_nll"] < progress["best_row"]["validation_nll"]:
                progress["best_row"] = row
                if persist:
                    progress["best_weights"] = {
                        k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                    }
            if callback:
                callback(step, row, model)
        progress["elapsed_seconds"] = prior_elapsed + time.perf_counter() - started
        if persist and (evaluated or step == stop_after):
            snapshot(evaluated)
        if progress["finished"] or step == stop_after:
            break
    model.eval()
    return {
        "finished": progress["finished"],
        "step": progress["step"],
        "history": progress["history"],
        "best": progress["best_row"],
        "elapsed_seconds": progress["elapsed_seconds"],
        "update_seconds": progress["update_seconds"],
        "timing_curve": progress["timing_curve"],
        "training_config": asdict(config),
        "work": {
            "predicted_targets": progress["targets"],
            "target_bytes": progress["bytes"],
            "unique_targets": int(progress["seen"].sum()),
            "corpus_targets": len(train_data),
            "unique_target_bytes": int(train_data.byte_lengths[progress["seen"]].sum()),
            "corpus_bytes": train_data.byte_count,
            "context_length_histogram": progress["contexts"].tolist(),
            "target_id_histogram": progress["target_ids"].tolist(),
        },
    }
