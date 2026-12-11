"""Deterministic analysis of matched V22 field-branch experiments."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np


def load(path: Path):
    return json.loads(path.read_text())


def paired(values_a, values_b, seed=20261211, samples=10000):
    a = np.asarray(values_a, dtype=np.float64)
    b = np.asarray(values_b, dtype=np.float64)
    delta = b - a
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(delta), size=(samples, len(delta)))
    means = delta[indices].mean(axis=1)
    return {
        "mean_b_minus_a": float(delta.mean()),
        "median_b_minus_a": float(np.median(delta)),
        "wins_b": int((delta < 0).sum()),
        "ties": int((delta == 0).sum()),
        "losses_b": int((delta > 0).sum()),
        "ci95": [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiments", nargs="+", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    records = {}
    for raw in args.experiments:
        root = Path(raw).resolve()
        baseline = load(root / "BASELINE.json")
        final = load(root / "VALIDATION_004000.json")
        records[root.name] = {
            "root": str(root),
            "baseline_summary": baseline["summary"],
            "final_summary": final["summary"],
            "baseline_rows": baseline["rows"],
            "final_rows": final["rows"],
        }

    result = {"experiments": records, "paired": {}}
    names = sorted(records)
    metrics = ("kernel_l1", "operator_relative", "regularizer")
    for name in names:
        item = records[name]
        result["paired"][f"{name}:final_vs_parent"] = {
            metric: paired(
                [row[metric] for row in item["baseline_rows"]],
                [row[metric] for row in item["final_rows"]],
            )
            for metric in metrics
        }
    if "formal_free_4000_s20261211" in records:
        reference = records["formal_free_4000_s20261211"]["final_rows"]
        for name in names:
            if name == "formal_free_4000_s20261211":
                continue
            target = records[name]["final_rows"]
            result["paired"][f"{name}:final_vs_free"] = {
                metric: paired(
                    [row[metric] for row in reference],
                    [row[metric] for row in target],
                )
                for metric in metrics
            }

    output = Path(args.out).resolve()
    output.mkdir(parents=True, exist_ok=True)
    (output / "SUMMARY.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )

    lines = [
        "# V22 field-proxy matched summary",
        "",
        "Lower is better for every reported metric.",
        "",
        "| Experiment | Parent complex L1 | Final complex L1 | Parent all L1 | Final all L1 | Parent complex operator | Final complex operator | Complex moment |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in names:
        item = records[name]
        b = item["baseline_summary"]
        f = item["final_summary"]
        lines.append(
            f"| {name} | {b['complex']['kernel_l1']:.6f} | "
            f"{f['complex']['kernel_l1']:.6f} | {b['all']['kernel_l1']:.6f} | "
            f"{f['all']['kernel_l1']:.6f} | "
            f"{b['complex']['operator_relative']:.6f} | "
            f"{f['complex']['operator_relative']:.6f} | "
            f"{f['complex']['regularizer']:.6f} |"
        )
    lines.extend(["", "## Paired final-minus-parent intervals", ""])
    for key, values in result["paired"].items():
        lines.append(f"### {key}")
        lines.append("")
        for metric, value in values.items():
            ci = value["ci95"]
            lines.append(
                f"- {metric}: {value['mean_b_minus_a']:.6f}, "
                f"95% [{ci[0]:.6f}, {ci[1]:.6f}], "
                f"wins/ties/losses={value['wins_b']}/{value['ties']}/{value['losses_b']}"
            )
        lines.append("")
    (output / "SUMMARY.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()

