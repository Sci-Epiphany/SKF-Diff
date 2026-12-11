"""Aggregate clean-space measurement residuals from matched sampler traces."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def read_rows(summary: Path, variant: str):
    payload = json.loads(summary.read_text())
    selected = payload["variants"].get(variant)
    if selected is None:
        raise KeyError(f"variant {variant!r} not found")
    return selected["rows"]


def trace_means(rows):
    levels = {}
    for row in rows:
        metrics = json.loads((Path(row["output"]) / "metrics.json").read_text())
        trace = metrics.get("trace")
        if trace is None:
            continue
        for item in trace:
            levels.setdefault(int(item["level"]), []).append(
                float(item["measurement_mse"])
            )
    return {
        str(level): {
            "n": len(values),
            "mean_measurement_mse": math.fsum(values) / len(values),
        }
        for level, values in sorted(levels.items())
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    result = {
        variant: trace_means(read_rows(args.summary, variant))
        for variant in ("PCA free", "PCA moment 0.05")
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "SUMMARY.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    lines = [
        "# PCA-DAPS outer-level measurement residual",
        "",
        "Mean clean-space measurement MSE over the same nine matched cases.",
        "",
        "| Variant | Level 0 | Level 1 | Level 2 | Level 3 | Level 4 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for variant, levels in result.items():
        values = [
            levels.get(str(level), {}).get("mean_measurement_mse", float("nan"))
            for level in range(5)
        ]
        lines.append(
            f"| {variant} | " + " | ".join(f"{value:.6f}" for value in values) + " |"
        )
    lines.extend(
        [
            "",
            "The residual is reported as a diagnostic of the clean-space correction; "
            "it is not a theoretical bound on posterior approximation error.",
        ]
    )
    (args.out / "SUMMARY.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
