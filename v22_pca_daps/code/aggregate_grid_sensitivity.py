"""Aggregate matched grid-specific retraining runs and paired intervals."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np


def load_row(path: Path):
    return json.loads(path.read_text())


def bootstrap(reference, candidate, samples=10000, seed=20261211):
    keys = sorted(set(reference) & set(candidate))
    delta = np.asarray(
        [candidate[key] - reference[key] for key in keys],
        dtype=np.float64,
    )
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(delta), (samples, len(delta)))
    means = delta[draws].mean(axis=1)
    return {
        "n": len(delta),
        "mean": float(delta.mean()),
        "ci95": [
            float(np.quantile(means, 0.025)),
            float(np.quantile(means, 0.975)),
        ],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    runs = {}
    for raw in args.runs:
        root = Path(raw).resolve()
        complete = load_row(root / "COMPLETE.json")
        grid = int(complete["grid_size"])
        baseline = load_row(root / "BASELINE.json")
        final = load_row(
            root / f"VALIDATION_{int(complete['steps']):06d}.json"
        )
        key = f"g{grid}_s{complete['seed']}"
        runs[key] = {
            "root": str(root),
            "grid_size": grid,
            "seed": complete["seed"],
            "elapsed_seconds": complete["elapsed_seconds"],
            "peak_gpu_bytes": complete["peak_gpu_bytes"],
            "baseline_summary": baseline["summary"],
            "final_summary": final["summary"],
            "baseline_rows": baseline["rows"],
            "final_rows": final["rows"],
        }

    by_grid = {}
    for grid in sorted({run["grid_size"] for run in runs.values()}):
        selected = [run for run in runs.values() if run["grid_size"] == grid]
        by_grid[str(grid)] = {
            "n_runs": len(selected),
            "complex_kernel_l1_mean": math.fsum(
                run["final_summary"]["complex"]["kernel_l1"]
                for run in selected
            ) / len(selected),
            "complex_operator_mean": math.fsum(
                run["final_summary"]["complex"]["operator_relative"]
                for run in selected
            ) / len(selected),
            "all_kernel_l1_mean": math.fsum(
                run["final_summary"]["all"]["kernel_l1"]
                for run in selected
            ) / len(selected),
            "all_operator_mean": math.fsum(
                run["final_summary"]["all"]["operator_relative"]
                for run in selected
            ) / len(selected),
            "elapsed_seconds_mean": math.fsum(
                run["elapsed_seconds"] for run in selected
            ) / len(selected),
            "peak_gpu_bytes_max": max(
                run["peak_gpu_bytes"] for run in selected
            ),
        }

    paired = {}
    reference_runs = {
        run["seed"]: run
        for run in runs.values()
        if run["grid_size"] == 8
    }
    for grid in sorted({run["grid_size"] for run in runs.values()} - {8}):
        candidates = [
            run for run in runs.values() if run["grid_size"] == grid
        ]
        for candidate in candidates:
            reference = reference_runs.get(candidate["seed"])
            if reference is None:
                continue
            ref_rows = {
                (row["family"], index): row
                for index, row in enumerate(reference["final_rows"])
            }
            can_rows = {
                (row["family"], index): row
                for index, row in enumerate(candidate["final_rows"])
            }
            for metric in ("kernel_l1", "operator_relative"):
                ref = {
                    key: value[metric] for key, value in ref_rows.items()
                }
                can = {
                    key: value[metric] for key, value in can_rows.items()
                }
                paired[f"g{grid}_minus_g8_seed{candidate['seed']}_{metric}"] = (
                    bootstrap(ref, can)
                )

    result = {"runs": runs, "by_grid": by_grid, "paired": paired}
    output = Path(args.out).resolve()
    output.mkdir(parents=True, exist_ok=True)
    (output / "SUMMARY.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    lines = [
        "# Grid-specific PCA residual-head sensitivity",
        "",
        "Lower is better. Each run uses 1,000 optimizer steps, batch 1, "
        "50 fixed calibration cases, and one residual node head trained from "
        "zero on the frozen observation pyramid.",
        "",
        "| Grid | Runs | Complex PSF L1 | Complex operator | All PSF L1 | All operator | Seconds/run | Peak MiB |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for grid, value in by_grid.items():
        lines.append(
            f"| {grid}x{grid} | {value['n_runs']} | "
            f"{value['complex_kernel_l1_mean']:.6f} | "
            f"{value['complex_operator_mean']:.6f} | "
            f"{value['all_kernel_l1_mean']:.6f} | "
            f"{value['all_operator_mean']:.6f} | "
            f"{value['elapsed_seconds_mean']:.1f} | "
            f"{value['peak_gpu_bytes_max'] / 2**20:.1f} |"
        )
    lines.extend(["", "## Paired results versus 8x8 at the same seed", ""])
    for name, value in paired.items():
        lines.append(
            f"- {name}: {value['mean']:.6f}, 95% "
            f"[{value['ci95'][0]:.6f}, {value['ci95'][1]:.6f}], n={value['n']}"
        )
    (output / "SUMMARY.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
