"""Finite matched field-branch experiment for the V22 PCA residual module."""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
REVISION = HERE.parents[1]
sys.path.insert(0, str(HERE))

from model import PCAResidualField, moment_diagnostics, moment_regularizer


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    os.replace(temporary, path)


def save_torch(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def load_runtime():
    for path in (
        REVISION / "diagnostics_v61",
        REVISION / "diagnostics_v64",
        REVISION / "overnight_accuracy_20261104",
    ):
        sys.path.insert(0, str(path))
    from v61_training import OnlineScenes
    from v61_data import SceneDataset
    from v61_physics import FlexiblePhysicalRenderer, forward_blur
    from v64_train import draw_family
    return OnlineScenes, SceneDataset, FlexiblePhysicalRenderer, forward_blur, draw_family


def observe(images, kernels, forward_blur, seed):
    clean = forward_blur(images.float(), kernels.float())
    generator = torch.Generator(device=images.device).manual_seed(seed)
    sigma = torch.randint(
        0, 3, (len(images), 1, 1, 1), device=images.device, generator=generator
    ) / 255.0
    noise = torch.randn(clean.shape, device=images.device, generator=generator)
    y = ((clean + sigma * noise).clamp(0, 1) * 255).round() / 255.0
    return y.float(), clean.float()


def relative_operator_error(forward_blur, images, predicted, clean):
    response = forward_blur(images.float(), predicted.float())
    numerator = (response - clean).square().mean(dim=(1, 2, 3))
    denominator = (images - clean).square().mean(dim=(1, 2, 3)).clamp_min(1e-4)
    return (numerator / denominator).mean()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", required=True, choices=PCAResidualField.MODES)
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=20261211)
    parser.add_argument("--moment-weight", type=float, default=0.02)
    parser.add_argument("--operator-weight", type=float, default=1.0)
    parser.add_argument("--orthogonal-blend", type=float, default=1.0)
    parser.add_argument("--local-blend", type=float, default=1.0)
    parser.add_argument("--reset-head", action="store_true")
    parser.add_argument("--validate-every", type=int, default=1000)
    parser.add_argument("--val-cases", type=int, default=50)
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

    OnlineScenes, SceneDataset, Renderer, forward_blur, draw_family = load_runtime()
    manifest = REVISION / "diagnostics_v88/local_inverse_risk_preparation_v1/LOCAL_TRAIN_CAL_MANIFEST.json"
    device = torch.device("cuda:0")
    renderer = Renderer(optics_chunk=128).to(device)
    model = PCAResidualField(
        args.mode,
        orthogonal_blend=args.orthogonal_blend,
        local_blend=args.local_blend,
    ).to(device)
    if args.reset_head:
        with torch.no_grad():
            model.backbone.node_head[-1].weight.zero_()
            model.backbone.node_head[-1].bias.zero_()
    model.freeze_backbone()
    model.enable_residual_head()
    if not model.trainable_parameters():
        raise RuntimeError("selected mode has no trainable residual head")

    family_cycle = (
        ("motion", "aberration", "compound") * 3
        + ("rotation",) * 4
        + ("gaussian",) * 2
    )
    max_examples = args.steps * args.batch
    dataset = OnlineScenes(str(manifest), max_examples, args.seed)
    loader = iter(
        DataLoader(
            dataset,
            batch_size=args.batch,
            sampler=range(max_examples),
            num_workers=args.workers,
            pin_memory=True,
            drop_last=True,
            persistent_workers=args.workers > 0,
        )
    )
    optimizer = torch.optim.AdamW(
        model.trainable_parameters(), lr=args.lr, betas=(0.9, 0.999),
        eps=1e-8, weight_decay=1e-4,
    )
    ema = {
        name: parameter.detach().clone()
        for name, parameter in model.backbone.node_head.named_parameters()
    }

    calibration = SceneDataset(str(manifest), "calibration", seed=args.seed)
    validation_rows = []
    for index in range(args.val_cases):
        sharp = calibration[(index, 0)]["image"]
        family = family_cycle[index % len(family_cycle)]
        kernel, _ = draw_family(
            family, args.seed + 100000 + index, 1, renderer, device
        )
        y, clean = observe(
            sharp.unsqueeze(0).to(device), kernel,
            forward_blur, args.seed + 200000 + index,
        )
        validation_rows.append((family, sharp, kernel, y, clean))

    def assign_ema_to_model():
        backup = {
            name: parameter.detach().clone()
            for name, parameter in model.backbone.node_head.named_parameters()
        }
        with torch.no_grad():
            for name, parameter in model.backbone.node_head.named_parameters():
                parameter.copy_(ema[name])
        return backup

    def evaluate():
        model.eval()
        rows = []
        with torch.no_grad():
            for family, sharp, kernel, y, clean in validation_rows:
                kernel_pred = model(y)["kernel"].float()
                rows.append(
                    {
                        "family": family,
                        "kernel_l1": float(
                            (kernel_pred - kernel).abs().sum((-2, -1)).mean()
                        ),
                        "operator_relative": float(
                            relative_operator_error(
                                forward_blur, sharp.unsqueeze(0).to(device),
                                kernel_pred, clean,
                            )
                        ),
                        **moment_diagnostics(kernel_pred),
                    }
                )
        model.train()
        summary = {}
        for group in list(family_cycle[:3]) + ["complex", "all"]:
            selected = rows
            if group == "complex":
                selected = [row for row in rows if row["family"] in family_cycle[:3]]
            elif group != "all":
                selected = [row for row in rows if row["family"] == group]
            if not selected:
                continue
            summary[group] = {
                key: math.fsum(row[key] for row in selected) / len(selected)
                for key in ("kernel_l1", "operator_relative", "regularizer")
            }
            summary[group]["n"] = len(selected)
        return summary, rows

    history = []
    started = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    baseline_summary, baseline_rows = evaluate()
    write_json(output / "BASELINE.json", {"summary": baseline_summary, "rows": baseline_rows})

    model.train()
    for step in range(1, args.steps + 1):
        batch = next(loader)
        sharp = batch[0].to(device, non_blocking=True)
        family = family_cycle[(step - 1) % len(family_cycle)]
        kernel, _ = draw_family(
            family, args.seed + 300000 + step, len(sharp), renderer, device
        )
        y, clean = observe(
            sharp, kernel, forward_blur, args.seed + 400000 + step
        )
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            prediction = model(y)
        predicted = prediction["kernel"].float()
        kernel_loss = (predicted - kernel).abs().sum((-2, -1)).mean()
        operator_loss = relative_operator_error(forward_blur, sharp, predicted, clean)
        moment_loss = moment_regularizer(predicted)
        loss = (
            kernel_loss
            + args.operator_weight * operator_loss
            + args.moment_weight * moment_loss
        )
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError("nonfinite loss")
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.trainable_parameters(), 1.0, error_if_nonfinite=True
        )
        optimizer.step()
        with torch.no_grad():
            for name, parameter in model.backbone.node_head.named_parameters():
                ema[name].lerp_(parameter, 0.001)
        row = {
            "step": step,
            "family": family,
            "loss": float(loss),
            "kernel_l1": float(kernel_loss),
            "operator_relative": float(operator_loss),
            "moment": float(moment_loss),
            "grad_norm": float(grad_norm),
            "elapsed_seconds": time.monotonic() - started,
        }
        history.append(row)
        if step == 1 or step % 20 == 0:
            write_json(
                output / "PROGRESS.json",
                {
                    **row,
                    "peak_gpu_bytes": torch.cuda.max_memory_allocated(),
                    "mode": args.mode,
                },
            )
        if step % args.validate_every == 0 or step == args.steps:
            backup = assign_ema_to_model()
            summary, rows = evaluate()
            write_json(
                output / f"VALIDATION_{step:06d}.json",
                {"summary": summary, "rows": rows},
            )
            save_torch(
                output / f"EMA_{step:06d}.pt",
                {
                    "mode": args.mode,
                    "step": step,
                    "state_dict": {key: value.cpu() for key, value in ema.items()},
                },
            )
            with torch.no_grad():
                for name, parameter in model.backbone.node_head.named_parameters():
                    parameter.copy_(backup[name])

    write_json(
        output / "COMPLETE.json",
        {
            "mode": args.mode,
            "steps": args.steps,
            "batch": args.batch,
            "seed": args.seed,
            "moment_weight": args.moment_weight,
            "operator_weight": args.operator_weight,
            "elapsed_seconds": time.monotonic() - started,
            "peak_gpu_bytes": torch.cuda.max_memory_allocated(),
            "baseline_summary": baseline_summary,
            "history": history,
        },
    )


if __name__ == "__main__":
    main()

