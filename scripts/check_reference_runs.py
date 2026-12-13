"""Check every legacy field and every last/best tensor in two completed reference runs."""

import argparse
import json
from pathlib import Path

import torch
from language_model_lab.runner import write_json
from reproduce_reference import matches_reference


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def compare(baseline, candidate):
    expected = read(baseline / "comparison/comparison.json")
    result = {
        "comparison": matches_reference(read(candidate / "comparison/comparison.json"), expected),
        "runs": {},
    }
    names = ["demo"] + [f"comparison/{r['condition']}_seed{r['seed']}" for r in expected["runs"]]
    for run in names:
        a, b = baseline / run, candidate / run
        row = {"metrics": matches_reference(read(b / "metrics.json"), read(a / "metrics.json"))}
        for export in ("best", "last"):
            reference = torch.load(a / export / "weights.pt", weights_only=True)
            current = torch.load(b / export / "weights.pt", weights_only=True)
            row[export + "_weights"] = reference.keys() == current.keys() and all(
                torch.equal(value, current[key]) for key, value in reference.items()
            )
        result["runs"][run] = row
    result["passed"] = result["comparison"] and all(all(row.values()) for row in result["runs"].values())
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = compare(args.baseline, args.candidate)
    write_json(args.output, report)
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report["passed"] else 1)
