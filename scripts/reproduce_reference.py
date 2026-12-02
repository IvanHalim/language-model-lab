"""Reproduce the comparison suite and the longer demonstration run in a new directory."""

import argparse
import json
from pathlib import Path
from language_model_lab.experiments import run_suite
from language_model_lab.runner import run_experiment, write_json


def comparable(value):
    """Exclude timing/environment metadata when checking numerical reproducibility."""
    if isinstance(value, dict):
        return {k: comparable(v) for k, v in value.items() if k not in {"elapsed_seconds", "environment"}}
    if isinstance(value, list):
        return [comparable(v) for v in value]
    return value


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
        report["comparison_exact_match"] = comparable(comparison) == comparable(expected)
    if not args.comparison_only:
        settings = json.loads((root / "configs/tiny_gpt.json").read_text(encoding="utf-8"))
        settings["training"]["steps"] = 2000
        demo = run_experiment(args.output / "demo", settings["model"], settings["training"])
        if args.check_bundled:
            expected = json.loads((root / "examples/demo_metrics.json").read_text(encoding="utf-8"))
            report["demo_exact_match"] = comparable(demo) == comparable(expected)
    write_json(args.output / "reproduction.json", report)
    print(json.dumps(report, indent=2))
    if any(v is False for v in report.values()):
        raise SystemExit(
            "Numerical results differ; inspect versions, hardware, and metrics before interpreting."
        )


if __name__ == "__main__":
    main()
