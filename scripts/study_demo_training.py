"""Train four GPTs with the original demo recipe and diagnose their validation targets."""

import argparse
import json
from pathlib import Path
import time

from language_model_lab.checkpoint import load_checkpoint
from language_model_lab.data import WindowDataset
from language_model_lab.diagnostics import block_evaluation, original_split, position_diagnostic
from language_model_lab.runner import run_experiment, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=2000)
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Use a new or empty output directory.")
    root = Path(__file__).resolve().parents[1]
    recipe = json.loads((root / "configs/tiny_gpt.json").read_text(encoding="utf-8"))
    start = time.perf_counter()
    rows = []
    for name, mode, varied in [
        ("final", "final", False),
        ("varied", "final", True),
        ("sequence", "sequence", False),
        ("sequence_offsets", "sequence", False),
    ]:
        path = args.output / name
        result = run_experiment(
            path,
            recipe["model"],
            dict(
                recipe["training"],
                steps=args.steps,
                mode=mode,
                vary_context=varied,
                sequence_layout="all_offsets" if name == "sequence_offsets" else "fixed",
            ),
            evaluate_test=False,
        )
        model, tokenizer, meta = load_checkpoint(path / "last")
        splits, _ = original_split(None, meta)
        val = WindowDataset(splits["validation"], tokenizer, model.config.context_length)
        rows.append(
            {
                k: result[k]
                for k in (
                    "model_config",
                    "training_config",
                    "environment",
                    "history",
                    "work",
                    "update_seconds",
                    "elapsed_seconds",
                    "parameters",
                    "sample",
                    "validation",
                    "split_sha256",
                )
            }
        )
        rows[-1].update(
            condition=name,
            positions=position_diagnostic(model, val, keep=16),
            block_evaluations=[block_evaluation(model, val, size) for size in (32, 16)],
        )
    write_json(
        args.output / "positions.json",
        {
            "split": "validation",
            "checkpoint": "last",
            "runs": rows,
            "wall_seconds": time.perf_counter() - start,
        },
    )


if __name__ == "__main__":
    main()
