"""Evaluate controlled PSF perturbations with the frozen PCA field predictor."""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
REVISION = HERE.parents[1]
sys.path.insert(0, str(HERE))
for path in (
    REVISION / "diagnostics_v61",
    REVISION / "diagnostics_v64",
    REVISION / "overnight_accuracy_20261104",
):
    sys.path.insert(0, str(path))

from model import PCAResidualField


def normalize(kernel):
    return kernel.clamp_min(0) / kernel.sum((-2, -1), keepdim=True).clamp_min(1e-12)


def support_crop(kernel, keep):
    pad = (kernel.shape[-1] - keep) // 2
    value = F.pad(kernel[..., pad:pad + keep, pad:pad + keep],
                  (pad, pad, pad, pad))
    return normalize(value)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--per-family", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20261211)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    from v61_training import OnlineScenes
    from v61_data import SceneDataset
    from v61_physics import FlexiblePhysicalRenderer, forward_blur
    from v64_train import draw_family

    device = torch.device("cuda:0")
    manifest = REVISION / "diagnostics_v88/local_inverse_risk_preparation_v1/LOCAL_TRAIN_CAL_MANIFEST.json"
    calibration = SceneDataset(str(manifest), "calibration", seed=args.seed)
    renderer = FlexiblePhysicalRenderer(optics_chunk=64).to(device)
    predictor = PCAResidualField("free").to(device).eval()
    for parameter in predictor.parameters():
        parameter.requires_grad_(False)

    families = ("motion", "aberration", "compound", "rotation", "gaussian")
    records = []
    for family_index, family in enumerate(families):
        for local_index in range(args.per_family):
            index = family_index * args.per_family + local_index
            sharp = calibration[(index, 0)]["image"].unsqueeze(0).to(device)
            kernel, _ = draw_family(
                family, args.seed + 1000 + index, 1, renderer, device
            )
            clean = forward_blur(sharp, kernel)
            generator = torch.Generator(device=device).manual_seed(args.seed + 2000 + index)
            sigma = torch.randint(0, 3, clean.shape[:1] + (1, 1, 1), device=device,
                                  generator=generator) / 255.0
            observation = ((clean + sigma * torch.randn(
                clean.shape, device=device, generator=generator
            )).clamp(0, 1) * 255).round() / 255.0
            with torch.no_grad():
                output = predictor(observation)
            predicted = output["kernel"].float()
            perturbations = {
                "predicted": predicted,
                "mix_gt_0.25": normalize((0.75 * predicted + 0.25 * kernel)),
                "mix_gt_0.50": normalize((0.50 * predicted + 0.50 * kernel)),
                "mix_gt_0.75": normalize((0.25 * predicted + 0.75 * kernel)),
                "centroid_shift_1": normalize(torch.roll(predicted, shifts=1, dims=-1)),
                "support_29": support_crop(predicted, 29),
                "support_25": support_crop(predicted, 25),
            }
            coefficient_noise = torch.randn(
                output["coords"].shape, device=device, generator=generator
            )
            perturbed_coords = (
                output["coords"] + 0.05 * coefficient_noise
            )
            perturbations["coordinate_noise_0.05"] = normalize(
                predictor.backbone.base.codec(perturbed_coords)
            )
            for name, value in perturbations.items():
                kernel_l1 = (value - kernel).abs().sum((-2, -1)).mean()
                response = forward_blur(sharp, value)
                relative = (
                    (response - clean).square().mean()
                    / (sharp - clean).square().mean().clamp_min(1e-4)
                )
                records.append({
                    "family": family,
                    "case": index,
                    "perturbation": name,
                    "kernel_l1": float(kernel_l1),
                    "operator_relative": float(relative),
                })
        print(f"{family}: {args.per_family} cases", flush=True)

    summary = {}
    for name in sorted({row["perturbation"] for row in records}):
        selected = [row for row in records if row["perturbation"] == name]
        summary[name] = {
            "n": len(selected),
            **{
                metric: math.fsum(row[metric] for row in selected) / len(selected)
                for metric in ("kernel_l1", "operator_relative")
            },
        }
    (args.out / "SUMMARY.json").write_text(
        json.dumps({"summary": summary, "records": records}, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()

