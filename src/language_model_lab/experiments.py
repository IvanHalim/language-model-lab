"""Fixed training-budget comparisons. Validation is for exploration; test stays reserved."""

from pathlib import Path
import statistics
from .checkpoint import load_checkpoint
from .data import load_documents, split_documents
from .ngram import NGramLM
from .runner import run_experiment, write_json
from .sampling import generate
from .tokenizers import fit_tokenizer


CONDITIONS = [
    ("mlp_char_c16", "mlp", "char", 16),
    ("gpt_char_c16", "gpt", "char", 16),
    ("gpt_char_c32", "gpt", "char", 32),
    ("gpt_byte_c32", "gpt", "byte", 32),
    ("gpt_bpe_c32", "gpt", "bpe", 32),
]


def run_suite(output, steps=250, seeds=(7, 19)):
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise ValueError("Experiment output directory must be new or empty.")
    if steps < 1 or not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Use positive steps and at least one distinct seed.")
    output.mkdir(parents=True, exist_ok=True)
    splits, manifest = split_documents(load_documents())
    tokenizer = fit_tokenizer("char", splits["train"])
    rows, histories, baselines = [], {}, []
    for order in [1, 2, 3]:
        model = NGramLM(tokenizer.vocab_size, order).fit([tokenizer.encode(t) for t in splits["train"]])
        baselines.append(
            {"condition": f"ngram_{order}_char", **model.evaluate(splits["validation"], tokenizer)}
        )
    for name, kind, tokenization, context in CONDITIONS:
        for seed in seeds:
            print(f"Running {name}, seed={seed}", flush=True)
            run = output / f"{name}_seed{seed}"
            result = run_experiment(
                run,
                {
                    "kind": kind,
                    "context_length": context,
                    "embedding_dim": 32,
                    "num_layers": 1,
                    "num_heads": 4,
                    "hidden_dim": 96,
                },
                {"steps": steps, "seed": seed, "eval_every": max(1, steps // 5)},
                tokenization,
                num_merges=32,
                verbose=False,
                evaluate_test=False,
            )
            rows.append(
                {
                    "condition": name,
                    "seed": seed,
                    "parameters": result["parameters"],
                    "vocab_size": result["model_config"]["vocab_size"],
                    "elapsed_seconds": result["elapsed_seconds"],
                    "predicted_targets": result["work"]["predicted_targets"],
                    "target_bytes": result["work"]["target_bytes"],
                    "unique_target_bytes": result["work"]["unique_target_bytes"],
                    "mean_context_bytes": result["validation_mean_context_bytes"],
                    **result["validation"],
                }
            )
            histories[f"{name}_seed{seed}"] = result["history"]
            write_json(output / "partial_results.json", rows)
    aggregates = []
    for name, *_ in CONDITIONS:
        selected = [r for r in rows if r["condition"] == name]
        item = {"condition": name, "seeds": len(seeds)}
        for metric in ["nll", "bits_per_byte", "perplexity"]:
            values = [r[metric] for r in selected]
            item[metric + "_mean"] = statistics.mean(values)
            item[metric + "_std"] = statistics.stdev(values) if len(values) > 1 else None
        aggregates.append(item)
    model, tokenizer, _ = load_checkpoint(output / f"gpt_char_c32_seed{seeds[0]}" / "last")
    samples = []
    for temperature, top_k, top_p in [
        (0, 0, 1.0),
        (0.6, 0, 1.0),
        (1.2, 0, 1.0),
        (0.8, 10, 1.0),
        (0.8, 0, 0.9),
    ]:
        samples.append(
            {
                "temperature": temperature,
                "top_k": top_k,
                "top_p": top_p,
                **generate(model, tokenizer, "The ", 150, temperature, top_k, top_p, seed=42),
            }
        )
    result = {
        "protocol": "Fixed optimizer steps and batch size, not equal FLOPs or equal raw bytes.",
        "split": "validation",
        "steps": steps,
        "seeds": list(seeds),
        "corpus_sha256": manifest["corpus_sha256"],
        "baselines": baselines,
        "runs": rows,
        "aggregates": aggregates,
        "histories": histories,
        "samples": samples,
    }
    write_json(output / "comparison.json", result)
    lines = [
        "# Controlled comparison",
        "",
        f"{steps} updates per neural run; seeds {list(seeds)}; validation split.",
        "",
        "Fixed update budget, not equal compute. Perplexity is comparable only within a tokenizer.",
        "Bits/byte uses natural-text UTF-8 bytes and includes EOS cost. Synthetic corpus; no general-language claim.",
        "",
        "| Condition | Validation NLL | Bits/byte | Parameters |",
        "|---|---:|---:|---:|",
    ]
    for row in aggregates:
        params = next(r["parameters"] for r in rows if r["condition"] == row["condition"])
        lines.append(
            f"| {row['condition']} | {row['nll_mean']:.4f} | {row['bits_per_byte_mean']:.4f} | {params:,} |"
        )
    (output / "COMPARISON.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return result
