"""Evaluate PCA-DAPS field/operator behavior under grid and boundary mismatch."""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REVISION = HERE.parents[1]
for path in (
    HERE,
    REVISION / "diagnostics_v61",
    REVISION / "diagnostics_v64",
):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from model import PCAResidualField, kernel_moments, moment_regularizer
from run_grid_sensitivity import (
    draw_grid_family,
    forward_blur_grid,
    observe,
    relative_operator_error,
    resample_kernels,
)


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n",
        encoding="utf8",
    )
    os.replace(temporary, path)


def kernel_l1(predicted: torch.Tensor, target: torch.Tensor) -> float:
    return float((predicted - target).abs().sum((-2, -1)).mean())


def boundary_moment_jump(kernels: torch.Tensor, boundary: int) -> float:
    moments = kernel_moments(kernels)
    values = []
    for key in ("cx", "cy", "xx", "yy", "xy"):
        values.append(
            (moments[key][:, :, boundary] - moments[key][:, :, boundary - 1])
            .abs()
            .mean()
        )
    return float(torch.stack(values).mean())


def bootstrap_delta(reference, candidate, samples=10000, seed=20261211):
    delta = np.asarray(candidate, dtype=np.float64) - np.asarray(
        reference, dtype=np.float64
    )
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(delta), (samples, len(delta)))
    means = delta[draws].mean(axis=1)
    return {
        "n": len(delta),
        "mean_candidate_minus_reference": float(delta.mean()),
        "ci95": [
            float(np.quantile(means, 0.025)),
            float(np.quantile(means, 0.975)),
        ],
    }


def summarize(records):
    groups = {}
    for family in (
        "motion",
        "aberration",
        "compound",
        "rotation",
        "gaussian",
        "complex",
        "all",
    ):
        selected = [row for row in records if row["family"] == family]
        if family == "complex":
            selected = [
                row
                for row in records
                if row["family"] in ("motion", "aberration", "compound")
            ]
        elif family == "all":
            selected = records
        if not selected:
            continue
        keys = sorted(
            key
            for key in selected[0]
            if isinstance(selected[0][key], (int, float))
        )
        groups[family] = {
            key: math.fsum(row[key] for row in selected) / len(selected)
            for key in keys
        }
        groups[family]["n"] = len(selected)
    return groups


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20261211)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    output = Path(args.out).resolve()
    output.mkdir(parents=True, exist_ok=False)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    device = torch.device("cuda:0")

    from v61_data import SceneDataset
    from v61_physics import FlexiblePhysicalRenderer

    manifest = (
        REVISION
        / "diagnostics_v88/local_inverse_risk_preparation_v1/LOCAL_TRAIN_CAL_MANIFEST.json"
    )
    renderer = FlexiblePhysicalRenderer(optics_chunk=128).to(device)
    predictor = PCAResidualField("free").to(device).eval()
    dataset = SceneDataset(str(manifest), "calibration", seed=args.seed)
    family_cycle = (
        ("motion", "aberration", "compound") * 3
        + ("rotation",) * 4
        + ("gaussian",) * 2
    )

    records = []
    with torch.no_grad():
        for index in range(args.cases):
            family = family_cycle[index % len(family_cycle)]
            sharp = dataset[(index, 0)]["image"].unsqueeze(0).to(device)
            target_8 = draw_grid_family(
                family,
                args.seed + 500000 + index,
                1,
                renderer,
                8,
                device,
            )
            clean_8, observation_8 = observe(
                sharp,
                target_8,
                args.seed + 600000 + index,
            )
            predicted_8 = predictor(observation_8)["kernel"].float()

            row = {
                "family": family,
                "case": index,
                "matched_g8_kernel_l1": kernel_l1(predicted_8, target_8),
                "matched_g8_operator": float(
                    relative_operator_error(sharp, predicted_8, clean_8)
                ),
            }

            for grid_size in (4, 16):
                mismatch = resample_kernels(predicted_8, grid_size)
                row[f"operator_g{grid_size}_on_g8"] = float(
                    relative_operator_error(sharp, mismatch, clean_8)
                )

                target_grid = resample_kernels(target_8, grid_size)
                clean_grid, observation_grid = observe(
                    sharp,
                    target_grid,
                    args.seed + 700000 + index + grid_size,
                )
                prediction_cross = predictor(observation_grid)["kernel"].float()
                prediction_grid = resample_kernels(prediction_cross, grid_size)
                row[f"cross_g8model_on_g{grid_size}_kernel_l1"] = kernel_l1(
                    prediction_grid, target_grid
                )
                row[f"cross_g8model_on_g{grid_size}_operator"] = float(
                    relative_operator_error(sharp, prediction_grid, clean_grid)
                )

            second = draw_grid_family(
                family,
                args.seed + 800000 + index,
                1,
                renderer,
                8,
                device,
            )
            mask = torch.arange(8, device=device)[None, None, :, None, None] >= 4
            target_discontinuous = torch.where(mask, second, target_8)
            clean_discontinuous, observation_discontinuous = observe(
                sharp,
                target_discontinuous,
                args.seed + 900000 + index,
            )
            predicted_discontinuous = predictor(observation_discontinuous)[
                "kernel"
            ].float()
            row.update(
                {
                    "discontinuous_kernel_l1": kernel_l1(
                        predicted_discontinuous, target_discontinuous
                    ),
                    "discontinuous_operator": float(
                        relative_operator_error(
                            sharp,
                            predicted_discontinuous,
                            clean_discontinuous,
                        )
                    ),
                    "discontinuous_truth_boundary_jump": boundary_moment_jump(
                        target_discontinuous, 4
                    ),
                    "discontinuous_pred_boundary_jump": boundary_moment_jump(
                        predicted_discontinuous, 4
                    ),
                    "discontinuous_truth_regularizer": float(
                        moment_regularizer(target_discontinuous)
                    ),
                    "discontinuous_pred_regularizer": float(
                        moment_regularizer(predicted_discontinuous)
                    ),
                }
            )
            records.append(row)

    summary = summarize(records)
    comparison_metrics = (
        "operator_g4_on_g8",
        "operator_g16_on_g8",
        "cross_g8model_on_g4_kernel_l1",
        "cross_g8model_on_g4_operator",
        "cross_g8model_on_g16_kernel_l1",
        "cross_g8model_on_g16_operator",
        "discontinuous_kernel_l1",
        "discontinuous_operator",
        "discontinuous_truth_boundary_jump",
        "discontinuous_pred_boundary_jump",
        "discontinuous_truth_regularizer",
        "discontinuous_pred_regularizer",
    )
    paired = {}
    for metric in comparison_metrics:
        if metric == "discontinuous_pred_boundary_jump":
            reference = [row["discontinuous_truth_boundary_jump"] for row in records]
        elif metric == "discontinuous_pred_regularizer":
            reference = [row["discontinuous_truth_regularizer"] for row in records]
        elif metric in (
            "discontinuous_truth_boundary_jump",
            "discontinuous_truth_regularizer",
        ):
            continue
        else:
            reference = [row["matched_g8_operator"] for row in records]
        paired[metric] = bootstrap_delta(
            reference,
            [row[metric] for row in records],
        )

    payload = {
        "scope": (
            "100 calibration cases; the production 8x8 PCA predictor is frozen; "
            "grid mismatch changes the rendered observation and operator grid, "
            "and discontinuous fields replace the right half of the node grid"
        ),
        "cases": args.cases,
        "summary": summary,
        "paired": paired,
        "records": records,
    }
    write_json(output / "SUMMARY.json", payload)

    all_value = summary["all"]
    lines = [
        "# PCA-DAPS grid and boundary-mismatch study",
        "",
        f"Cases: {args.cases}. Lower is better for errors and operator residuals.",
        "",
        "| Evaluation | Kernel L1 | Relative operator error |",
        "|---|---:|---:|",
        f"| Matched 8x8 | {all_value['matched_g8_kernel_l1']:.6f} | {all_value['matched_g8_operator']:.6f} |",
        f"| 4x4 operator on 8x8 observation | - | {all_value['operator_g4_on_g8']:.6f} |",
        f"| 16x16 operator on 8x8 observation | - | {all_value['operator_g16_on_g8']:.6f} |",
        f"| 8x8 predictor on 4x4 observation | {all_value['cross_g8model_on_g4_kernel_l1']:.6f} | {all_value['cross_g8model_on_g4_operator']:.6f} |",
        f"| 8x8 predictor on 16x16 observation | {all_value['cross_g8model_on_g16_kernel_l1']:.6f} | {all_value['cross_g8model_on_g16_operator']:.6f} |",
        f"| Discontinuous reference | {all_value['discontinuous_kernel_l1']:.6f} | {all_value['discontinuous_operator']:.6f} |",
        "",
        "## Discontinuity boundary diagnostics",
        "",
        f"- Truth boundary moment jump: {all_value['discontinuous_truth_boundary_jump']:.6f}",
        f"- Predicted boundary moment jump: {all_value['discontinuous_pred_boundary_jump']:.6f}",
        f"- Truth moment regularizer: {all_value['discontinuous_truth_regularizer']:.6f}",
        f"- Predicted moment regularizer: {all_value['discontinuous_pred_regularizer']:.6f}",
        "",
        "## Paired intervals",
        "",
    ]
    for metric, value in paired.items():
        lines.append(
            f"- {metric}: {value['mean_candidate_minus_reference']:.6f}, "
            f"95% [{value['ci95'][0]:.6f}, {value['ci95'][1]:.6f}]"
        )
    (output / "SUMMARY.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
