"""Reproduce the comparison suite and the longer demonstration run in a new directory."""

import argparse
import json
from pathlib import Path
import torch
from language_model_lab.experiments import run_suite
from language_model_lab.runner import run_experiment, write_json


def matches_reference(actual, reference):
    """Compare every historical value other than elapsed time and environment.

    New reports add measurement fields. List lengths, order, all recorded scalar
    values and the presence of every historical key are still checked exactly.
    """
    if isinstance(reference, dict):
        return isinstance(actual, dict) and all(
            key in actual and matches_reference(actual[key], value)
            for key, value in reference.items()
            if key not in {"elapsed_seconds", "update_seconds", "environment"}
        )
    if isinstance(reference, list):
        return (
            isinstance(actual, list)
            and len(actual) == len(reference)
            and all(matches_reference(a, b) for a, b in zip(actual, reference))
        )
    return actual == reference


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--comparison-only", action="store_true")
    parser.add_argument(
        "--check-bundled",
        action="store_true",
        help="Check exact same-environment numbers; versions/hardware can change rounding",
    )
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Output directory must be empty or new")
    comparison = run_suite(args.output / "comparison")
    report = {"comparison_reproduced": True}
    if args.check_bundled:
        expected = json.loads((root / "examples/reference/comparison.json").read_text(encoding="utf-8"))
        report["comparison_exact_match"] = matches_reference(comparison, expected)
    if not args.comparison_only:
        settings = json.loads((root / "configs/tiny_gpt.json").read_text(encoding="utf-8"))
        settings["training"]["steps"] = 2000
        demo = run_experiment(args.output / "demo", settings["model"], settings["training"])
        if args.check_bundled:
            expected = json.loads((root / "examples/demo_metrics.json").read_text(encoding="utf-8"))
            report["demo_exact_match"] = matches_reference(demo, expected)
            actual_weights = torch.load(args.output / "demo/last/weights.pt", weights_only=True)
            reference_weights = torch.load(root / "examples/demo_checkpoint/weights.pt", weights_only=True)
            report["demo_weights_exact_match"] = actual_weights.keys() == reference_weights.keys() and all(
                torch.equal(value, reference_weights[key]) for key, value in actual_weights.items()
            )
    write_json(args.output / "reproduction.json", report)
    print(json.dumps(report, indent=2))
    if any(v is False for v in report.values()):
        raise SystemExit(
            "Numerical results differ; inspect versions, hardware, and metrics before interpreting."
        )


if __name__ == "__main__":
    main()
