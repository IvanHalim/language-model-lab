"""One experiment entry point shared by the CLI and notebooks."""

from dataclasses import asdict
import json
from pathlib import Path
import platform
import torch
from .checkpoint import save_checkpoint
from .data import load_documents, split_documents, WindowDataset
from .models import ModelConfig, build_model
from .sampling import generate
from .tokenizers import fit_tokenizer
from .training import TrainConfig, seed_everything, train, evaluate


def write_json(path, content):
    Path(path).write_text(
        json.dumps(content, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8"
    )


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
):
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"Output directory is not empty: {output}. Choose a new run directory.")
    config = TrainConfig(**(training_options or {}))
    documents = load_documents(corpus)
    splits, manifest = split_documents(documents, split_seed)
    tokenizer = fit_tokenizer(tokenizer_kind, splits["train"], num_merges)
    options = dict(model_options or {})
    options["vocab_size"] = tokenizer.vocab_size
    model_config = ModelConfig(**options)
    seed_everything(config.seed, config.threads)
    model = build_model(model_config)
    datasets = {
        name: WindowDataset(texts, tokenizer, model_config.context_length) for name, texts in splits.items()
    }
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "split_manifest.json", manifest)
    best = float("inf")

    def on_eval(step, row, current):
        nonlocal best
        metadata = {
            "step": step,
            "validation_nll": row["validation_nll"],
            "corpus_sha256": manifest["corpus_sha256"],
            "split_seed": split_seed,
        }
        save_checkpoint(output / "last", current, tokenizer, metadata)
        if row["validation_nll"] < best:
            best = row["validation_nll"]
            save_checkpoint(output / "best", current, tokenizer, metadata)
        if verbose:
            print(
                f"step {step:>5}: train NLL {row['train_nll']:.4f} | validation NLL {row['validation_nll']:.4f}",
                flush=True,
            )

    result = train(model, datasets["train"], datasets["validation"], config, on_eval)
    # Reporting and samples consistently use the FINAL checkpoint. 'best' is a separate convenience artifact.
    result.update(
        {
            "model_config": asdict(model_config),
            "tokenizer": tokenizer.to_dict(),
            "split_seed": split_seed,
            "corpus_sha256": manifest["corpus_sha256"],
            "parameters": sum(p.numel() for p in model.parameters()),
            "checkpoint_evaluated": "last",
            "environment": {
                "python": platform.python_version(),
                "torch": torch.__version__,
                "platform": platform.platform(),
                "device": config.device,
            },
            "validation": evaluate(model, datasets["validation"]),
            "test": evaluate(model, datasets["test"]) if evaluate_test else None,
            "sample": generate(model, tokenizer, "The ", seed=config.seed),
        }
    )
    write_json(output / "metrics.json", result)
    return result
