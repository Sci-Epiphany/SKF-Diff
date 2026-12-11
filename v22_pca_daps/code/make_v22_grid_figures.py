"""Create the compact grid and discontinuity diagnostic figure for V22."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


plt.rcParams.update(
    {
        "font.size": 12,
        "axes.titlesize": 12.5,
        "axes.labelsize": 12,
        "xtick.labelsize": 11,
        "ytick.labelsize": 11,
        "legend.fontsize": 10,
    }
)


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
GRID = ROOT / "metrics/grid_sensitivity_v1/SUMMARY.json"
MISMATCH = ROOT / "experiments/mismatch_study_v2/SUMMARY.json"
OUTPUT = ROOT / "manuscript/figures/pca_grid_mismatch_v22.pdf"


def main():
    grid = json.loads(GRID.read_text())
    mismatch = json.loads(MISMATCH.read_text())
    figure, axes = plt.subplots(1, 3, figsize=(9.5, 3.65))

    grids = [4, 8, 16]
    colors = ["#4c78a8", "#f58518", "#54a24b"]
    for grid_size, color in zip(grids, colors):
        rows = [
            run
            for run in grid["runs"].values()
            if run["grid_size"] == grid_size
        ]
        complex_values = [
            row["final_summary"]["complex"]["kernel_l1"] for row in rows
        ]
        all_values = [
            row["final_summary"]["all"]["kernel_l1"] for row in rows
        ]
        axes[0].scatter(
            np.full(len(complex_values), grid_size) + np.linspace(-0.7, 0.7, len(complex_values)),
            complex_values,
            color=color,
            s=28,
            label="complex" if grid_size == 4 else None,
        )
        axes[0].scatter(
            np.full(len(all_values), grid_size) + np.linspace(-0.7, 0.7, len(all_values)),
            all_values,
            color=color,
            s=20,
            marker="s",
            alpha=0.55,
            label="all families" if grid_size == 4 else None,
        )
    axes[0].set_xticks(grids, [f"{value}x{value}" for value in grids])
    axes[0].set_ylabel("PSF L1 (lower is better)")
    axes[0].set_title("(a) Grid-specific retraining")
    axes[0].legend(frameon=False, fontsize=10, loc="upper left")
    axes[0].grid(axis="y", alpha=0.2)

    labels = ["4-8", "16-8"]
    kernel_deltas = []
    operator_deltas = []
    for candidate, reference in ((4, 8), (16, 8)):
        for seed in (20261211, 20261212):
            can = grid["runs"][f"g{candidate}_s{seed}"]["final_summary"]["complex"]
            ref = grid["runs"][f"g{reference}_s{seed}"]["final_summary"]["complex"]
            kernel_deltas.append([candidate, can["kernel_l1"] - ref["kernel_l1"]])
            operator_deltas.append([candidate, can["operator_relative"] - ref["operator_relative"]])
    for index, grid_size in enumerate((4, 16)):
        kernel = [row[1] for row in kernel_deltas if row[0] == grid_size]
        operator = [row[1] for row in operator_deltas if row[0] == grid_size]
        positions = np.array([index * 2, index * 2 + 0.6])
        axes[1].bar(
            positions,
            [np.mean(kernel), np.mean(operator)],
            width=0.48,
            color=["#4c78a8", "#b279a2"],
            alpha=0.9,
        )
        axes[1].scatter(
            positions[0] + np.linspace(-0.08, 0.08, len(kernel)),
            kernel,
            color="black",
            s=8,
            zorder=3,
        )
        axes[1].scatter(
            positions[1] + np.linspace(-0.08, 0.08, len(operator)),
            operator,
            color="black",
            s=8,
            zorder=3,
        )
    axes[1].axhline(0, color="black", linewidth=0.8)
    axes[1].set_xticks(
        [0.3, 2.3],
        ["4x4 - 8x8", "16x16 - 8x8"],
    )
    axes[1].set_ylabel("Paired change (lower is better)")
    axes[1].set_title("(b) Complex-field paired deltas")
    axes[1].legend(
        [
            matplotlib.patches.Patch(color="#4c78a8", alpha=0.9),
            matplotlib.patches.Patch(color="#b279a2", alpha=0.9),
        ],
        ["PSF L1", "operator"],
        frameon=False,
        fontsize=10,
    )
    axes[1].grid(axis="y", alpha=0.2)

    all_value = mismatch["summary"]["all"]
    values = [
        all_value["discontinuous_truth_boundary_jump"],
        all_value["discontinuous_pred_boundary_jump"],
    ]
    axes[2].bar(
        [0, 1],
        values,
        color=["#4c78a8", "#e45756"],
        width=0.55,
    )
    axes[2].set_xticks([0, 1], ["Reference", "Prediction"])
    axes[2].set_ylabel("Boundary moment jump")
    axes[2].set_title("(c) Discontinuous reference")
    axes[2].grid(axis="y", alpha=0.2)

    for axis in axes:
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
    figure.tight_layout()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUTPUT, bbox_inches="tight")
    plt.close(figure)


if __name__ == "__main__":
    main()
