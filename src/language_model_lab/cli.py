"""Command-line workflows. Run `python -m language_model_lab --help`."""

import argparse
import json
from pathlib import Path
from .checkpoint import load_checkpoint
from .data import load_documents, split_documents, WindowDataset, fingerprint
from .ngram import NGramLM
from .runner import run_experiment
from .sampling import generate
from .tokenizers import fit_tokenizer
from .training import evaluate


def parser():
    root = argparse.ArgumentParser(description="Language Model Lab — from counts to a small GPT")
    commands = root.add_subparsers(dest="command", required=True)
    baseline = commands.add_parser("baseline", help="Evaluate an add-alpha n-gram on held-out documents")
    baseline.add_argument("--corpus", type=Path)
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
        if args.command == "train":
            settings = json.loads(args.config.read_text(encoding="utf-8")) if args.config else {}
            allowed = {"model", "training", "tokenizer", "num_merges", "split_seed"}
            if set(settings) - allowed:
                raise ValueError(f"Unknown config keys: {set(settings) - allowed}")
            model = settings.get("model", {}).copy()
            training = settings.get("training", {}).copy()
            if args.model:
                model["kind"] = args.model
            if args.context_length is not None:
                model["context_length"] = args.context_length
            for key in ["steps", "batch_size", "seed", "device"]:
                if getattr(args, key) is not None:
                    training[key] = getattr(args, key)
            result = run_experiment(
                args.output,
                model,
                training,
                args.tokenizer or settings.get("tokenizer", "char"),
                settings.get("num_merges", 32),
                args.corpus,
                settings.get("split_seed", 42),
            )
            print(json.dumps({"output": str(args.output), "test": result["test"]}, indent=2))
        elif args.command == "baseline":
            splits, _ = split_documents(load_documents(args.corpus), args.split_seed)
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
        elif args.command == "evaluate":
            model, tokenizer, metadata = load_checkpoint(args.checkpoint)
            documents = load_documents(args.corpus)
            if metadata.get("corpus_sha256") != fingerprint(documents):
                raise ValueError("Corpus fingerprint differs from this checkpoint's training corpus.")
            splits, _ = split_documents(documents, metadata["split_seed"])
            print(
                json.dumps(
                    evaluate(
                        model, WindowDataset(splits[args.split], tokenizer, model.config.context_length)
                    ),
                    indent=2,
                )
            )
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
