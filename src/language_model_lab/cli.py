"""Command-line workflows. Run `python -m language_model_lab --help`."""

import argparse
import json
from pathlib import Path
from .checkpoint import load_checkpoint
from .data import corpus_splits, WindowDataset
from .diagnostics import original_split, external_evaluation, position_diagnostic
from .ngram import NGramLM
from .runner import run_experiment, resume_experiment, write_json
from .sampling import generate
from .tokenizers import fit_tokenizer
from .training import evaluate


def parser():
    root = argparse.ArgumentParser(description="Language Model Lab — from counts to a small GPT")
    commands = root.add_subparsers(dest="command", required=True)
    baseline = commands.add_parser("baseline", help="Evaluate an add-alpha n-gram on held-out documents")
    baseline.add_argument("--corpus", type=Path)
    baseline.add_argument("--group-by", help="JSONL field identifying related documents")
    baseline.add_argument("--order", type=int, default=3)
    baseline.add_argument("--tokenizer", choices=["char", "byte", "bpe"], default="char")
    baseline.add_argument("--alpha", type=float, default=0.1)
    baseline.add_argument("--split-seed", type=int, default=42)
    training = commands.add_parser("train", help="Train a neural model and save checkpoints and metrics")
    training.add_argument(
        "--config", type=Path, help="JSON with model, training, tokenizer, num_merges, split_seed"
    )
    training.add_argument("--output", type=Path, required=True)
    training.add_argument("--corpus", type=Path)
    training.add_argument("--model", choices=["mlp", "gpt"])
    training.add_argument("--tokenizer", choices=["char", "byte", "bpe"])
    for option in ["steps", "batch-size", "context-length", "seed"]:
        training.add_argument(f"--{option}", type=int)
    training.add_argument("--device", choices=["cpu", "cuda"])
    training.add_argument("--mode", choices=["sequence", "final"])
    training.add_argument("--sequence-layout", choices=["fixed", "all_offsets"])
    training.add_argument(
        "--vary-context",
        action="store_true",
        default=None,
        help="Crop final-target windows to random lengths",
    )
    training.add_argument("--max-targets", type=int)
    training.add_argument("--max-update-seconds", type=float)
    training.add_argument("--group-by")
    training.add_argument("--stop-after", type=int, help="Save after this absolute update and pause")
    resume = commands.add_parser("resume", help="Continue a versioned training snapshot in its run directory")
    resume.add_argument("run", type=Path)
    resume.add_argument("--corpus", type=Path, help="Relocated original data, checked against the manifest")
    resume.add_argument(
        "--config", type=Path, help="Optional consistency check against the original settings"
    )
    resume.add_argument("--stop-after", type=int)
    external = commands.add_parser(
        "evaluate-external", help="Score all supplied documents with a frozen tokenizer"
    )
    external.add_argument("checkpoint", type=Path)
    external.add_argument("--corpus", type=Path, required=True)
    diagnostic = commands.add_parser("positions", help="Paired full-history and positional-suffix diagnostic")
    diagnostic.add_argument("checkpoint", type=Path)
    diagnostic.add_argument("--corpus", type=Path)
    diagnostic.add_argument("--split", choices=["validation", "test"], default="validation")
    diagnostic.add_argument("--keep", type=int, required=True)
    diagnostic.add_argument("--output", type=Path)
    sampling = commands.add_parser("generate", help="Generate from a saved checkpoint")
    sampling.add_argument("checkpoint", type=Path)
    sampling.add_argument("--prompt", default="The ")
    sampling.add_argument("--tokens", type=int, default=120)
    sampling.add_argument("--temperature", type=float, default=0.8)
    sampling.add_argument("--top-k", type=int, default=0)
    sampling.add_argument("--top-p", type=float, default=1.0)
    sampling.add_argument("--seed", type=int, default=42)
    evaluation = commands.add_parser(
        "evaluate", help="Evaluate a checkpoint against its original corpus split"
    )
    evaluation.add_argument("checkpoint", type=Path)
    evaluation.add_argument("--corpus", type=Path)
    evaluation.add_argument("--split", choices=["validation", "test"], default="test")
    serving = commands.add_parser("serve", help="Open the local token, generation, and attention playground")
    serving.add_argument("checkpoint", type=Path)
    serving.add_argument("--port", type=int, default=8765)
    experiment = commands.add_parser("experiments", help="Run the controlled comparison suite")
    experiment.add_argument("--output", type=Path, required=True)
    experiment.add_argument("--steps", type=int, default=250)
    experiment.add_argument("--seeds", type=int, nargs="+", default=[7, 19])
    return root


def main(argv=None):
    root = parser()
    args = root.parse_args(argv)
    try:
        import torch

        torch.set_num_threads(1)
        if args.command == "train":
            settings = json.loads(args.config.read_text(encoding="utf-8")) if args.config else {}
            allowed = {
                "model",
                "training",
                "tokenizer",
                "num_merges",
                "split_seed",
                "group_by",
                "reporting_checkpoint",
                "corpus",
            }
            if set(settings) - allowed:
                raise ValueError(f"Unknown config keys: {set(settings) - allowed}")
            model = settings.get("model", {}).copy()
            training = settings.get("training", {}).copy()
            if args.model:
                model["kind"] = args.model
            if args.context_length is not None:
                model["context_length"] = args.context_length
            for key in [
                "steps",
                "batch_size",
                "seed",
                "device",
                "mode",
                "sequence_layout",
                "vary_context",
                "max_targets",
                "max_update_seconds",
            ]:
                if getattr(args, key) is not None:
                    training[key] = getattr(args, key)
            result = run_experiment(
                args.output,
                model,
                training,
                args.tokenizer or settings.get("tokenizer", "char"),
                settings.get("num_merges", 32),
                args.corpus or settings.get("corpus"),
                settings.get("split_seed", 42),
                group_by=args.group_by or settings.get("group_by"),
                reporting_checkpoint=settings.get("reporting_checkpoint", "last"),
                stop_after=args.stop_after,
            )
            print(
                json.dumps(
                    {
                        "output": str(args.output),
                        "finished": result["finished"],
                        "step": result["step"],
                        "test": result.get("test"),
                    },
                    indent=2,
                )
            )
        elif args.command == "resume":
            expected = json.loads(args.config.read_text(encoding="utf-8")) if args.config else None
            result = resume_experiment(
                args.run, corpus=args.corpus, expected=expected, stop_after=args.stop_after
            )
            print(
                json.dumps(
                    {"finished": result["finished"], "step": result["step"], "test": result.get("test")}
                )
            )
        elif args.command == "baseline":
            splits, _ = corpus_splits(args.corpus, args.split_seed, args.group_by)
            tokenizer = fit_tokenizer(args.tokenizer, splits["train"])
            model = NGramLM(tokenizer.vocab_size, args.order, args.alpha).fit(
                [tokenizer.encode(t) for t in splits["train"]]
            )
            print(
                json.dumps(
                    {name: model.evaluate(splits[name], tokenizer) for name in ["validation", "test"]},
                    indent=2,
                )
            )
        elif args.command == "generate":
            model, tokenizer, _ = load_checkpoint(args.checkpoint)
            print(
                generate(
                    model,
                    tokenizer,
                    args.prompt,
                    args.tokens,
                    args.temperature,
                    args.top_k,
                    args.top_p,
                    args.seed,
                )["text"]
            )
        elif args.command in {"evaluate", "positions", "evaluate-external"}:
            model, tokenizer, metadata = load_checkpoint(args.checkpoint)
            if args.command == "evaluate-external":
                result = external_evaluation(model, tokenizer, args.corpus, metadata)
            else:
                splits, manifest = original_split(args.corpus, metadata)
                data = WindowDataset(splits[args.split], tokenizer, model.config.context_length)
                if args.command == "positions":
                    result = position_diagnostic(model, data, args.keep)
                    result.update(
                        checkpoint=str(args.checkpoint),
                        split=args.split,
                        corpus_sha256=manifest["corpus_sha256"],
                    )
                    if args.output:
                        write_json(args.output, result)
                else:
                    result = evaluate(model, data)
            print(json.dumps(result, indent=2))
        elif args.command == "serve":
            from .server import serve

            serve(args.checkpoint, args.port)
        elif args.command == "experiments":
            from .experiments import run_suite

            run_suite(args.output, args.steps, args.seeds)
    except (ValueError, TypeError, KeyError, OSError) as error:
        root.error(str(error))


if __name__ == "__main__":
    main()
