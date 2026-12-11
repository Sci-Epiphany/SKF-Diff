"""Create compact V22 PCA field and sampler figures from frozen JSON results."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
EXP = ROOT / "experiments"
FIG = ROOT / "manuscript" / "figures"


def read_cross_validation():
    configs = (
        ("PCA only", "formal_free_reset_4000_s20261211", "parent"),
        ("Free residual", "formal_free_reset_4000_s20261211", "final"),
        ("Orthogonal", "formal_orth_reset_blend05_4000_s20261211", "final"),
        ("Orthogonal local", "formal_orth_local_reset_blend05_4000_s20261211", "final"),
        ("Free + moment 0.05", "formal_free_reset_m005_4000_s20261211", "final"),
        ("Free + moment 0.10", "formal_free_reset_m010_4000_s20261211", "final"),
    )
    rows = []
    for label, run, which in configs:
        path = EXP / run / ("BASELINE.json" if which == "parent" else "VALIDATION_004000.json")
        summary = json.loads(path.read_text())["summary"]["complex"]
        rows.append((label, summary["kernel_l1"], summary["regularizer"]))
    return rows


def field_figure():
    rows = read_cross_validation()
    labels = [row[0] for row in rows]
    l1 = np.asarray([row[1] for row in rows])
    moment = np.asarray([row[2] for row in rows])
    index = np.arange(len(rows))
    figure, axes = plt.subplots(1, 2, figsize=(8.2, 3.7))
    colors = ["#666666", "#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd", "#8c564b"]
    axes[0].barh(index, l1, color=colors)
    axes[0].set_yticks(index, labels)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Complex-group PSF L1")
    axes[0].set_title("(a) Kernel error")
    axes[0].grid(axis="x", alpha=0.25)
    axes[1].barh(index, moment, color=colors)
    axes[1].set_yticks(index, ["" for _ in index])
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Moment discontinuity")
    axes[1].set_title("(b) Physical-moment error")
    axes[1].grid(axis="x", alpha=0.25)
    figure.tight_layout()
    figure.savefig(FIG / "pca_field_ablation_v22.pdf")
    figure.savefig(FIG / "pca_field_ablation_v22.png", dpi=220)
    plt.close(figure)


def sampler_figure():
    paths = (
        ("DB-DAPS", ROOT / "experiments/full_dbdaps_defocus_i0_inner200/metrics.json"),
        ("PCA-DAPS", ROOT / "experiments/full_pca_free_defocus_i0_inner200/metrics.json"),
        ("PCA fixed", ROOT / "experiments/full_pca_fixed_defocus_i0_inner200/metrics.json"),
        ("PCA blockwise", ROOT / "experiments/full_pca_blockwise_defocus_i0_inner200/metrics.json"),
    )
    rows = []
    for label, path in paths:
        if path.is_file():
            payload = json.loads(path.read_text())
            rows.append((label, payload))
    if not rows:
        return
    labels = [row[0] for row in rows]
    image = [row[1]["image_psnr"] for row in rows]
    reblur = [row[1]["reblur_psnr"] for row in rows]
    index = np.arange(len(rows))
    figure, axes = plt.subplots(1, 2, figsize=(8.0, 3.4))
    axes[0].bar(index, image, color="#4c78a8")
    axes[0].set_xticks(index, labels, rotation=20, ha="right")
    axes[0].set_ylabel("PSNR (dB)")
    axes[0].set_title("(a) Restored image")
    axes[1].bar(index, reblur, color="#f58518")
    axes[1].set_xticks(index, labels, rotation=20, ha="right")
    axes[1].set_ylabel("PSNR (dB)")
    axes[1].set_title("(b) Reblur consistency")
    for axis in axes:
        axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    figure.savefig(FIG / "pca_sampler_single_case_v22.pdf")
    figure.savefig(FIG / "pca_sampler_single_case_v22.png", dpi=220)
    plt.close(figure)


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    field_figure()
    sampler_figure()

