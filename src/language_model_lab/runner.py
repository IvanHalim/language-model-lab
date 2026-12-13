"""Train in a new directory, or explicitly continue its saved optimization trajectory."""

from contextlib import contextmanager
from dataclasses import asdict
import json
import os
from pathlib import Path
import platform

import numpy as np
import torch

from .checkpoint import load_checkpoint, load_training, save_checkpoint, save_training
from .data import corpus_splits, fingerprint, WindowDataset
from .files import atomic_file
from .models import ModelConfig, build_model
from .sampling import generate
from .tokenizers import fit_tokenizer, tokenizer_from_dict
from .training import EVALUATION_PROTOCOL, TrainConfig, seed_everything, _train_loop, evaluate


def write_json(path, content):
    with atomic_file(path) as stream:
        stream.write((json.dumps(content, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode())


@contextmanager
def run_lock(output):
    """OS releases the advisory lock if a training process dies."""
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".training.lock").open("a+b") as lock:
        try:
            if os.name == "nt":
                import msvcrt

                if lock.tell() == 0:
                    lock.write(b"0")
                    lock.flush()
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise ValueError("Another trainer holds this run directory.") from error
        yield


def run_experiment(
    output,
    model_options=None,
    training_options=None,
    tokenizer_kind="char",
    num_merges=32,
    corpus=None,
    split_seed=42,
    verbose=True,
    evaluate_test=True,
    *,
    group_by=None,
    reporting_checkpoint="last",
    stop_after=None,
):
    output = Path(output)
    if output.is_dir() and any(output.iterdir()) and not (output / ".training.lock").exists():
        raise ValueError(f"Output directory is not empty: {output}. Choose a new run directory.")
    with run_lock(output):
        if any(p.name != ".training.lock" for p in output.iterdir()):
            raise ValueError(f"Output directory is not empty: {output}. Choose a new run or use resume.")
        splits, manifest = corpus_splits(corpus, split_seed, group_by)
        tokenizer = fit_tokenizer(tokenizer_kind, splits["train"], num_merges)
        model = ModelConfig(**{**(model_options or {}), "vocab_size": tokenizer.vocab_size})
        config = TrainConfig(**(training_options or {}))
        if reporting_checkpoint not in {"best", "last"}:
            raise ValueError("reporting_checkpoint must be best or last")
        identity = {
            "model": asdict(model),
            "training": asdict(config),
            "tokenizer": tokenizer.to_dict(),
            "num_merges": num_merges,
            "manifest": manifest,
            "corpus": (
                None
                if corpus is None
                else "@alice"
                if str(corpus) == "@alice"
                else str(Path(corpus).resolve())
            ),
            "evaluate_test": evaluate_test,
            "reporting_checkpoint": reporting_checkpoint,
            "software": _software(),
            "protocol": EVALUATION_PROTOCOL,
        }
        return _run(output, identity, splits, verbose, stop_after, None)


def _software():
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "torch": str(torch.__version__),
        "machine": platform.machine(),
        "system": platform.system(),
    }


def resume_experiment(output, *, corpus=None, expected=None, stop_after=None, verbose=True):
    output = Path(output)
    if not (output / "training.pt").is_file():
        raise ValueError("Resume needs a run containing training.pt.")
    with run_lock(output):
        payload = load_training(output / "training.pt")
        identity, state = payload["identity"], payload["state"]
        manifest = identity["manifest"]
        recipe = {
            "training": identity["training"],
            "model": identity["model"],
            "tokenizer": identity["tokenizer"]["kind"],
            "num_merges": identity["num_merges"],
            "split_seed": manifest["seed"],
            "group_by": manifest.get("group_by"),
            "reporting_checkpoint": identity["reporting_checkpoint"],
            "corpus": identity["corpus"],
        }
        for key, value in (expected or {}).items():
            original = recipe.get(key)
            if isinstance(value, dict) and isinstance(original, dict):
                matches = all(k in original and original[k] == v for k, v in value.items())
            else:
                matches = key in recipe and value == original
            if not matches:
                raise ValueError(
                    f"Incompatible resume configuration for {key}. Start a new run to change it."
                )
        if identity["protocol"] != EVALUATION_PROTOCOL:
            raise ValueError("Incompatible evaluation protocol in the training snapshot.")
        if identity["software"] != _software():
            raise ValueError(
                "Incompatible resume environment. Use the original software and CPU architecture."
            )
        splits, current = corpus_splits(
            corpus if corpus is not None else identity["corpus"], manifest["seed"], manifest.get("group_by")
        )
        if current != manifest:
            raise ValueError("Incompatible corpus or split fingerprint for resume.")
        if state["progress"]["finished"] and (output / "metrics.json").exists():
            raise ValueError("Training is already complete. Choose a new output directory for a new run.")
        return _run(output, identity, splits, verbose, stop_after, state)


def _run(output, identity, splits, verbose, stop_after, state):
    manifest = identity["manifest"]
    config = TrainConfig(**identity["training"])
    seed_everything(config.seed, config.threads)
    model = build_model(ModelConfig(**identity["model"]))
    tokenizer = tokenizer_from_dict(identity["tokenizer"])
    width = model.config.context_length
    train_data = WindowDataset(splits["train"], tokenizer, width)
    validation = WindowDataset(splits["validation"], tokenizer, width)
    write_json(output / "split_manifest.json", manifest)
    common = {
        "corpus_sha256": manifest["corpus_sha256"],
        "split_seed": manifest["seed"],
        "group_by": manifest.get("group_by"),
        "split_sha256": fingerprint(manifest),
        "training_mode": config.mode,
        "vary_context": config.vary_context,
        "sequence_layout": config.sequence_layout,
        "evaluation_protocol": identity["protocol"],
    }

    def export(row, name, weights):
        metadata = {**common, "step": row["step"], "validation_nll": row["validation_nll"]}
        save_checkpoint(output / name, model, tokenizer, metadata, weights=weights)

    def persist(current, evaluated):
        save_training(output / "training.pt", identity, current)
        if evaluated:
            progress = current["progress"]
            row = progress["history"][-1]
            export(row, "last", current["model"])
            export(progress["best_row"], "best", progress["best_weights"])
            if verbose:
                print(
                    f"step {row['step']:>5} | {row['targets']} targets | "
                    f"train {row['train_nll']:.4f} | validation {row['validation_nll']:.4f}",
                    flush=True,
                )

    # Repair derived exports if interruption occurred after the last snapshot commit.
    if state is not None and state["progress"]["finished"]:
        persist(state, True)
    result = _train_loop(
        model, train_data, validation, config, state=state, persist=persist, stop_after=stop_after
    )
    if not result["finished"]:
        return result
    which = identity["reporting_checkpoint"]
    if which == "best":
        model, _, _ = load_checkpoint(output / "best", config.device)
    result.update(
        {
            "model_config": identity["model"],
            "tokenizer": tokenizer.to_dict(),
            "split_seed": manifest["seed"],
            "corpus_sha256": manifest["corpus_sha256"],
            "split_sha256": common["split_sha256"],
            "parameters": sum(p.numel() for p in model.parameters()),
            "checkpoint_evaluated": which,
            "environment": {**identity["software"], "platform": platform.platform(), "device": config.device},
            "validation_mean_context_bytes": validation.mean_context_bytes(),
            "validation": evaluate(model, validation),
            "test": evaluate(model, WindowDataset(splits["test"], tokenizer, width))
            if identity["evaluate_test"]
            else None,
            "sample": generate(model, tokenizer, "The ", seed=config.seed),
        }
    )
    write_json(output / "metrics.json", result)
    return result
