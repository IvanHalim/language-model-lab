"""Paired CPU experiments. Select on validation only after every condition has finished."""

import argparse
import json
import math
from pathlib import Path
import statistics
import sys
import time

from language_model_lab.checkpoint import load_checkpoint
from language_model_lab.data import corpus_splits, fingerprint, WindowDataset
from language_model_lab.diagnostics import external_evaluation, position_diagnostic
from language_model_lab.ngram import NGramLM
from language_model_lab.runner import run_experiment, write_json
from language_model_lab.tokenizers import fit_tokenizer
from language_model_lab.training import evaluate, seed_everything
from make_corpus import make_documents

ROOT = Path(__file__).resolve().parents[1]


def conditions(profile):
    """The final-target run is also the reference for the exact-target comparison."""
    steps, batch = profile["steps"], profile["batch_size"]
    base = {"kind": "gpt", "context_length": 32, "embedding_dim": 32, "num_layers": 1, "num_heads": 4}
    settings = [
        ("notes", "final", "char", {}, {"mode": "final"}, 0),
        ("notes", "varied", "char", {}, {"mode": "final", "vary_context": True}, 0),
        ("notes", "sequence", "char", {}, {}, 0),
        ("notes", "sequence_offsets", "char", {}, {"sequence_layout": "all_offsets"}, 0),
        ("notes", "sequence_equal_targets", "char", {}, {"max_targets": steps * batch}, 0),
        ("notes", "sequence_c8", "char", {"context_length": 8}, {}, 0),
        ("notes", "sequence_w48", "char", {"embedding_dim": 48}, {}, 0),
        ("templates", "sequence", "char", {}, {}, 0),
        ("chapters", "sequence", "char", {}, {}, 0),
        ("chapters", "byte", "byte", {}, {}, 0),
        ("chapters", "bpe8", "bpe", {}, {}, 8),
        ("chapters", "bpe48", "bpe", {}, {}, 48),
    ]
    for mode in ("final", "sequence"):
        settings.append(
            (
                "notes",
                mode + "_timed",
                "char",
                {},
                {"mode": mode, "steps": 10000, "max_update_seconds": profile["update_seconds"]},
                0,
            )
        )
    for domain, name, tok, model, train, merges in settings:
        yield (
            domain,
            name,
            tok,
            base | model,
            {
                "mode": "sequence",
                "steps": steps,
                "batch_size": batch,
                "eval_every": max(1, steps // 5),
                "threads": 1,
                **train,
            },
            merges,
        )


def sample_sd(values):
    return statistics.stdev(values) if len(values) > 1 else None


def run_study(profile, output, *, validation_only=False):
    if not profile["seeds"] or len(set(profile["seeds"])) != len(profile["seeds"]):
        raise ValueError("Use at least one seed and list each seed once.")
    if output.exists() and any(output.iterdir()):
        raise ValueError("Use a new or empty study directory.")
    output.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    seed_everything(42)
    annotated = output / "field_notes_with_templates.jsonl"
    annotated.write_text(
        "".join(json.dumps(r) + "\n" for r in make_documents(include_templates=True)), encoding="utf-8"
    )
    domains = {"notes": (None, None), "templates": (annotated, "template"), "chapters": ("@alice", "chapter")}
    splits, manifests, baselines = {}, {}, {}
    for domain, (corpus, group) in domains.items():
        splits[domain], manifests[domain] = corpus_splits(corpus, 42, group)
        texts = splits[domain]["train"]
        tok = fit_tokenizer("char", texts)
        clock = time.perf_counter()
        model = NGramLM(tok.vocab_size, 3).fit([tok.encode(t) for t in texts])
        fit_time = time.perf_counter() - clock
        baselines[domain] = {
            "fit_seconds": fit_time,
            "vocab_size": tok.vocab_size,
            "observed_contexts": sum(map(len, model.counts)),
            "training_targets": sum(len(tok.encode(t)) + 1 for t in texts),
            "training_bytes": sum(len(t.encode()) for t in texts),
            "validation": model.evaluate(splits[domain]["validation"], tok),
        }
    rows, aggregates = [], []
    for domain, name, kind, model_options, train_options, merges in conditions(profile):
        members = []
        for seed in profile["seeds"]:
            print(f"{domain}/{name} seed {seed}", flush=True)
            directory = output / domain / f"{name}-{seed}"
            corpus, group = domains[domain]
            clock = time.perf_counter()
            run = run_experiment(
                directory,
                model_options,
                dict(train_options, seed=seed),
                kind,
                merges,
                corpus,
                group_by=group,
                verbose=False,
                evaluate_test=False,
            )
            wall = time.perf_counter() - clock
            row = {
                k: run[k]
                for k in (
                    "model_config",
                    "training_config",
                    "parameters",
                    "history",
                    "timing_curve",
                    "work",
                    "update_seconds",
                    "elapsed_seconds",
                    "validation_mean_context_bytes",
                    "sample",
                    "validation",
                    "best",
                    "environment",
                    "corpus_sha256",
                    "split_sha256",
                )
            }
            row.update(
                domain=domain,
                condition=name,
                seed=seed,
                tokenizer=kind,
                merges=merges,
                run_wall_seconds=wall,
                vocab_size=run["model_config"]["vocab_size"],
            )
            if domain == "notes" and name in {"final", "sequence", "varied", "sequence_offsets"}:
                model, tok, _ = load_checkpoint(directory / "last")
                data = WindowDataset(splits[domain]["validation"], tok, model.config.context_length)
                row["positions"] = position_diagnostic(model, data, keep=16)
            rows.append(row)
            members.append(row)
        values = [r["validation"]["nll"] for r in members]
        aggregates.append(
            {
                "domain": domain,
                "condition": name,
                "mean_last_nll": statistics.mean(values),
                "sample_sd_last_nll": sample_sd(values),
            }
        )
    # Predeclared candidate sets. All seeds contribute to selecting one condition per domain.
    # On the same raw chapter validation texts, lossless byte/BPE use bits per UTF-8 byte.
    policies = {
        "notes": ["final", "varied", "sequence", "sequence_offsets", "sequence_c8", "sequence_w48"],
        "templates": ["sequence"],
        "chapters": ["byte", "bpe8", "bpe48"],
    }
    selected = {}
    for domain, candidates in policies.items():
        scores = {}
        for name in candidates:
            members = [r for r in rows if r["domain"] == domain and r["condition"] == name]
            scores_by_seed = []
            for row in members:
                val, best = row["validation"], row["best"]["validation_nll"]
                scores_by_seed.append(
                    best
                    if domain != "chapters"
                    else best * val["token_count"] / (val["byte_count"] * math.log(2))
                )
            scores[name] = statistics.mean(scores_by_seed)
        winner = min(candidates, key=scores.get)
        tests = []
        for seed in [] if validation_only else profile["seeds"]:
            model, tok, meta = load_checkpoint(output / domain / f"{winner}-{seed}" / "best")
            tests.append(
                {
                    "seed": seed,
                    "step": meta["step"],
                    **evaluate(
                        model, WindowDataset(splits[domain]["test"], tok, model.config.context_length)
                    ),
                }
            )
        selected[domain] = {
            "condition": winner,
            "validation_scores": scores,
            "unit": "bits/byte" if domain == "chapters" else "nats/target",
            "tests": None if validation_only else tests,
        }
    demo, tok, meta = load_checkpoint(ROOT / "examples/demo_checkpoint")
    external = external_evaluation(demo, tok, "@alice", meta)
    result = {
        "profile": profile,
        "split_hashes": {k: fingerprint(v) for k, v in manifests.items()},
        "groups": {k: m.get("groups") for k, m in manifests.items()},
        "baselines": baselines,
        "runs": rows,
        "aggregates": aggregates,
        "selected": selected,
        "external_demo_on_alice": external,
        "suite_wall_seconds": time.perf_counter() - start,
    }
    if sys.platform != "win32":
        import resource

        unit = 1 if sys.platform == "darwin" else 1024
        result["process_peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * unit
    write_json(output / "study.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--validation-only", action="store_true", help="Leave every original test split unscored"
    )
    args = parser.parse_args()
    run_study(
        json.loads(args.config.read_text(encoding="utf-8")), args.output, validation_only=args.validation_only
    )
