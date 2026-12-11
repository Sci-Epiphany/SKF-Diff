"""Matched grid-specific PCA residual-head sensitivity and mismatch study.

The native predictor emits an 8x8 field.  This experiment builds a reduced
grid-specific adapter from the same frozen observation encoder, samples the
physical blur families directly on 4x4, 8x8, or 16x16 nodes, and retrains only
the residual node head under an equal optimizer-step budget.  It is intended
to isolate spatial-grid capacity; it is not a retraining of every component of
the production predictor.
"""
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
import torch.nn.functional as F
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
REVISION = HERE.parents[1]
for path in (
    HERE,
    REVISION / "diagnostics_v61",
    REVISION / "diagnostics_v64",
):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from model import PCAResidualField, moment_diagnostics, moment_regularizer


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n",
        encoding="utf8",
    )
    os.replace(temporary, path)


def save_torch(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def resample_kernels(kernels: torch.Tensor, grid_size: int) -> torch.Tensor:
    """Resample normalized node kernels from 8x8 to the requested node grid."""
    if kernels.ndim != 5 or kernels.shape[1:3] != (8, 8):
        raise ValueError("expected kernels [B,8,8,K,K]")
    if kernels.shape[1] == grid_size and kernels.shape[2] == grid_size:
        return kernels
    batch, _, _, support_h, support_w = kernels.shape
    flat = kernels.reshape(batch * support_h * support_w, 8, 8)[:, None]
    flat = F.interpolate(
        flat,
        size=(grid_size, grid_size),
        mode="bilinear",
        align_corners=True,
    )
    result = flat[:, 0].reshape(batch, support_h, support_w, grid_size, grid_size)
    result = result.permute(0, 3, 4, 1, 2).clamp_min(0)
    return result / result.sum((-2, -1), keepdim=True).clamp_min(1e-12)


def resample_root(root: torch.Tensor, grid_size: int) -> torch.Tensor:
    """Bilinearly resample a raw PCA root without imposing kernel positivity."""
    if root.ndim != 5 or root.shape[1:3] != (8, 8):
        raise ValueError("expected root [B,8,8,K,K]")
    if root.shape[1] == grid_size and root.shape[2] == grid_size:
        return root
    batch, _, _, support_h, support_w = root.shape
    flat = root.reshape(batch * support_h * support_w, 8, 8)[:, None]
    flat = F.interpolate(
        flat,
        size=(grid_size, grid_size),
        mode="bilinear",
        align_corners=True,
    )
    result = flat[:, 0].reshape(batch, support_h, support_w, grid_size, grid_size)
    return result.permute(0, 3, 4, 1, 2)


def render_grid(
    theta: torch.Tensor,
    family,
    renderer,
    grid_size: int,
    optics_chunk: int = 128,
) -> torch.Tensor:
    """Render the inherited physical families at an arbitrary node grid."""
    from v61_physics import FAMILIES

    if isinstance(family, str):
        family = FAMILIES.index(family)
    family_id = int(family)
    t = renderer.time.to(device=theta.device, dtype=theta.dtype)
    axis = torch.linspace(-112.0, 112.0, grid_size, device=theta.device, dtype=theta.dtype)
    row, col = torch.meshgrid(axis, axis, indexing="ij")
    rx, ry = col.reshape(-1), row.reshape(-1)
    row_norm = torch.linspace(-0.5, 0.5, grid_size, device=theta.device, dtype=theta.dtype)
    row_norm, col_norm = torch.meshgrid(row_norm, row_norm, indexing="ij")
    row_norm, col_norm = row_norm.reshape(-1), col_norm.reshape(-1)
    nodes = grid_size * grid_size

    def motion_value(value: torch.Tensor) -> torch.Tensor:
        phase, scale, rotation, direction = (value[:, i : i + 1] for i in range(4))
        time = t[None]
        tx = scale * (time + 0.35 * torch.sin(2 * math.pi * time + phase))
        ty = scale * (
            0.65 * torch.sin(math.pi * time + phase) + 0.2 * time
        )
        tx = tx - tx.mean(-1, keepdim=True)
        ty = ty - ty.mean(-1, keepdim=True)
        cs, sn = torch.cos(direction), torch.sin(direction)
        tx, ty = cs * tx - sn * ty, sn * tx + cs * ty
        angle = rotation * time
        xs = 15 + tx[:, None] - ry[None, :, None] * angle[:, None]
        ys = 15 + ty[:, None] + rx[None, :, None] * angle[:, None]
        x0, y0 = xs.floor().long(), ys.floor().long()
        result = value.new_zeros((value.shape[0], nodes, 31 * 31))
        for a, b in ((0, 0), (0, 1), (1, 0), (1, 1)):
            xi, yi = x0 + a, y0 + b
            weight = (1 - (xs - xi).abs()) * (1 - (ys - yi).abs())
            valid = (xi >= 0) & (xi < 31) & (yi >= 0) & (yi < 31)
            index = (yi * 31 + xi).clamp(0, 31 * 31 - 1)
            result = result.scatter_add(-1, index, weight * valid.to(value.dtype))
        result = result.reshape(-1, grid_size, grid_size, 31, 31)
        return result / result.sum((-2, -1), keepdim=True).clamp_min(1e-12)

    def optics_value(value: torch.Tensor) -> torch.Tensor:
        coef = (
            value[:, None, 4:10]
            + value[:, None, 10:16] * row_norm[None, :, None]
            + value[:, None, 16:22] * col_norm[None, :, None]
        )
        flat = coef.reshape(-1, 6)
        modes = renderer.modes.to(device=value.device, dtype=value.dtype)
        mask = renderer.pupil_mask.to(device=value.device, dtype=value.dtype)
        x0 = renderer.sample_x0.to(value.device)
        y0 = renderer.sample_y0.to(value.device)
        wx = renderer.sample_wx.to(device=value.device, dtype=value.dtype)
        wy = renderer.sample_wy.to(device=value.device, dtype=value.dtype)
        chunks = []
        for chunk in flat.split(optics_chunk):
            phase = torch.einsum("nm,mhw->nhw", chunk, modes)
            pupil = mask * torch.exp(1j * phase)
            intensity = torch.fft.fftshift(
                torch.fft.fft2(pupil, s=(256, 256)), dim=(-2, -1)
            ).abs().square()
            sample = (
                (1 - wy) * (1 - wx) * intensity[:, y0, x0]
                + (1 - wy) * wx * intensity[:, y0, x0 + 1]
                + wy * (1 - wx) * intensity[:, y0 + 1, x0]
                + wy * wx * intensity[:, y0 + 1, x0 + 1]
            )
            chunks.append(sample)
        result = torch.cat(chunks).reshape(
            -1, grid_size, grid_size, 31, 31
        ).clamp_min(0)
        return result / result.sum((-2, -1), keepdim=True).clamp_min(1e-12)

    def compound_value(value: torch.Tensor) -> torch.Tensor:
        motion = motion_value(value)
        optics = optics_value(value)
        full = torch.fft.irfft2(
            torch.fft.rfft2(motion, s=(64, 64))
            * torch.fft.rfft2(optics, s=(64, 64)),
            s=(64, 64),
        )
        result = full[..., 15:46, 15:46].clamp_min(0)
        return result / result.sum((-2, -1), keepdim=True).clamp_min(1e-12)

    renderer_fn = (motion_value, optics_value, compound_value)[family_id]
    return renderer_fn(theta)


def draw_grid_family(
    family: str,
    seed: int,
    count: int,
    renderer,
    grid_size: int,
    device: torch.device,
) -> torch.Tensor:
    """Sample a target field directly at the requested grid where defined."""
    from v61_training import draw_theta
    from v64_train import gaussian_kernels, rotation_kernels

    if family in ("motion", "aberration", "compound"):
        family_id = ("motion", "aberration", "compound").index(family)
        theta, _ = draw_theta(seed, count, family_id)
        return render_grid(
            theta.to(device=device),
            family_id,
            renderer,
            grid_size,
        )
    rng = np.random.default_rng(seed)
    if family == "rotation":
        kernels = rotation_kernels(rng.uniform(0.6, 3.1, size=count))
    elif family == "gaussian":
        values = np.array(
            [
                [
                    rng.uniform(0.2, 2),
                    rng.uniform(1.5, 5),
                    rng.uniform(4, 10),
                ]
                for _ in range(count)
            ]
        )
        kernels = gaussian_kernels(values)
    else:
        raise ValueError(f"unknown family: {family}")
    return resample_kernels(kernels.to(device), grid_size)


def forward_blur_grid(images: torch.Tensor, kernels: torch.Tensor) -> torch.Tensor:
    """Whole-image bilinear node interpolation for 4x4, 8x8, or 16x16 fields."""
    if images.ndim != 4 or images.shape[-2:] != (256, 256):
        raise ValueError("images must be [B,C,256,256]")
    if kernels.ndim != 5 or kernels.shape[-2:] != (31, 31):
        raise ValueError("kernels must be [B,g,g,31,31]")
    grid_size = kernels.shape[1]
    if kernels.shape[2] != grid_size or 256 % grid_size:
        raise ValueError("kernel grid must be square and divide 256")
    if images.shape[0] != kernels.shape[0]:
        raise ValueError("batch mismatch")
    stride = 256 // grid_size
    patch_size = 2 * stride - 2
    batch, channels = images.shape[:2]
    patches = F.unfold(
        F.pad(images, (stride // 2 - 1,) * 4),
        kernel_size=patch_size,
        stride=stride,
    )
    patches = patches.reshape(
        batch, channels, patch_size, patch_size, grid_size, grid_size
    ).permute(0, 1, 4, 5, 2, 3)
    image_fft = torch.fft.rfft2(patches, s=(2 * stride, 2 * stride))
    u = (
        torch.arange(256, device=images.device, dtype=images.dtype) % stride
    ) / stride
    result = torch.zeros_like(images)
    node_index = torch.arange(grid_size, device=kernels.device)
    for dy, dx in ((0, 0), (0, 1), (1, 0), (1, 1)):
        shifted = (
            kernels.index_select(1, (node_index + dy).clamp_max(grid_size - 1))
            .index_select(2, (node_index + dx).clamp_max(grid_size - 1))
        )
        kernel_fft = torch.fft.rfft2(shifted[:, None], s=(2 * stride, 2 * stride))
        conv = torch.fft.irfft2(
            image_fft * kernel_fft, s=(2 * stride, 2 * stride)
        )
        conv = conv[..., stride - 2 : 2 * stride - 2, stride - 2 : 2 * stride - 2]
        conv = conv.permute(0, 1, 2, 4, 3, 5).reshape(
            batch, channels, 256, 256
        )
        weight = (
            (u if dy else 1 - u)[:, None] * (u if dx else 1 - u)[None, :]
        )[None, None]
        result = result + weight * conv
    return result


class GridPCAResidualField(torch.nn.Module):
    """Frozen observation pyramid with a grid-specific trainable node head."""

    def __init__(self, grid_size: int):
        super().__init__()
        if grid_size not in (4, 8, 16):
            raise ValueError("grid_size must be 4, 8, or 16")
        source = PCAResidualField("free")
        self.backbone = source.backbone
        self.base = self.backbone.base
        self.node_blocks = self.backbone.node_blocks
        self.node_head = self.backbone.node_head
        self.grid_size = int(grid_size)
        self.parent_path = source.parent_path
        self.codec_path = source.codec_path
        for parameter in self.parameters():
            parameter.requires_grad_(False)
        for parameter in self.node_head.parameters():
            parameter.requires_grad_(True)
        with torch.no_grad():
            self.node_head[-1].weight.zero_()
            self.node_head[-1].bias.zero_()

    def forward(self, observation: torch.Tensor) -> dict[str, torch.Tensor]:
        evidence = self.base.encoder(observation)
        with torch.autocast(device_type=observation.device.type, enabled=False):
            coords = self.base.coord_head(
                self.base.decision(evidence["pooled"].float())
            )
            base_root_8 = self.base.codec.roots(coords)
            fused = self.base.encoder.fusion(
                torch.cat(
                    [
                        lateral(
                            F.adaptive_avg_pool2d(
                                feature, (self.grid_size, self.grid_size)
                            )
                        )
                        for lateral, feature in zip(
                            self.base.encoder.laterals, evidence["pyramid"]
                        )
                    ],
                    dim=1,
                )
            )
            tokens = fused.flatten(2).transpose(1, 2).float()
            residual = self.node_head(self.node_blocks(tokens)).reshape(
                observation.shape[0],
                self.grid_size,
                self.grid_size,
                31,
                31,
            )
            base_root = resample_root(base_root_8, self.grid_size)
            root = base_root + residual
            positive = root.clamp_min(0).square()
            kernel = positive / positive.sum(
                (-2, -1), keepdim=True
            ).clamp_min(1e-12)
        return {
            "kernel": kernel,
            "root": root,
            "base_root": base_root,
            "residual_root": residual,
            "coords": coords,
        }


def observe(images, kernels, seed):
    clean = forward_blur_grid(images.float(), kernels.float())
    generator = torch.Generator(device=images.device).manual_seed(seed)
    sigma = torch.randint(
        0,
        3,
        (len(images), 1, 1, 1),
        device=images.device,
        generator=generator,
    ) / 255.0
    noise = torch.randn(clean.shape, device=images.device, generator=generator)
    y = ((clean + sigma * noise).clamp(0, 1) * 255).round() / 255.0
    return y.float(), clean.float()


def relative_operator_error(images, predicted, clean):
    response = forward_blur_grid(images.float(), predicted.float())
    numerator = (response - clean).square().mean(dim=(1, 2, 3))
    denominator = (images - clean).square().mean(dim=(1, 2, 3)).clamp_min(1e-4)
    return (numerator / denominator).mean()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--grid-size", type=int, choices=(4, 8, 16), required=True)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=20261211)
    parser.add_argument("--moment-weight", type=float, default=0.02)
    parser.add_argument("--operator-weight", type=float, default=1.0)
    parser.add_argument("--val-cases", type=int, default=50)
    parser.add_argument("--validate-every", type=int, default=250)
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
    from v61_training import OnlineScenes

    manifest = (
        REVISION
        / "diagnostics_v88/local_inverse_risk_preparation_v1/LOCAL_TRAIN_CAL_MANIFEST.json"
    )
    renderer = FlexiblePhysicalRenderer(optics_chunk=128).to(device)
    model = GridPCAResidualField(args.grid_size).to(device)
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
        model.node_head.parameters(),
        lr=args.lr,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=1e-4,
    )
    ema = {
        name: parameter.detach().clone()
        for name, parameter in model.node_head.named_parameters()
    }

    calibration = SceneDataset(str(manifest), "calibration", seed=args.seed)
    validation_rows = []
    for index in range(args.val_cases):
        sharp = calibration[(index, 0)]["image"]
        family = family_cycle[index % len(family_cycle)]
        kernel = draw_grid_family(
            family,
            args.seed + 100000 + index,
            1,
            renderer,
            args.grid_size,
            device,
        )
        y, clean = observe(
            sharp.unsqueeze(0).to(device),
            kernel,
            args.seed + 200000 + index,
        )
        validation_rows.append((family, sharp, kernel, y, clean))

    def assign_ema():
        backup = {
            name: parameter.detach().clone()
            for name, parameter in model.node_head.named_parameters()
        }
        with torch.no_grad():
            for name, parameter in model.node_head.named_parameters():
                parameter.copy_(ema[name])
        return backup

    def restore(backup):
        with torch.no_grad():
            for name, parameter in model.node_head.named_parameters():
                parameter.copy_(backup[name])

    def evaluate():
        model.eval()
        rows = []
        with torch.no_grad():
            for family, sharp, kernel, y, clean in validation_rows:
                prediction = model(y)["kernel"].float()
                rows.append(
                    {
                        "family": family,
                        "kernel_l1": float(
                            (prediction - kernel).abs().sum((-2, -1)).mean()
                        ),
                        "operator_relative": float(
                            relative_operator_error(
                                sharp.unsqueeze(0).to(device),
                                prediction,
                                clean,
                            )
                        ),
                        **moment_diagnostics(
                            prediction,
                            grid_size=args.grid_size,
                        ),
                    }
                )
        model.train()
        summary = {}
        for group in ("motion", "aberration", "compound", "rotation", "gaussian", "complex", "all"):
            selected = [row for row in rows if row["family"] == group]
            if group == "complex":
                selected = [
                    row
                    for row in rows
                    if row["family"] in ("motion", "aberration", "compound")
                ]
            elif group == "all":
                selected = rows
            if not selected:
                continue
            summary[group] = {
                key: math.fsum(row[key] for row in selected) / len(selected)
                for key in ("kernel_l1", "operator_relative", "regularizer")
            }
            summary[group]["n"] = len(selected)
        return summary, rows

    started = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    model.eval()
    baseline_summary, baseline_rows = evaluate()
    write_json(
        output / "BASELINE.json",
        {"summary": baseline_summary, "rows": baseline_rows},
    )
    model.train()
    history = []
    for step in range(1, args.steps + 1):
        batch = next(loader)
        sharp = batch[0].to(device, non_blocking=True)
        family = family_cycle[(step - 1) % len(family_cycle)]
        kernel = draw_grid_family(
            family,
            args.seed + 300000 + step,
            len(sharp),
            renderer,
            args.grid_size,
            device,
        )
        y, clean = observe(sharp, kernel, args.seed + 400000 + step)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            prediction = model(y)
        predicted = prediction["kernel"].float()
        kernel_loss = (predicted - kernel).abs().sum((-2, -1)).mean()
        operator_loss = relative_operator_error(sharp, predicted, clean)
        moment_loss = moment_regularizer(
            predicted,
            grid_size=args.grid_size,
        )
        loss = (
            kernel_loss
            + args.operator_weight * operator_loss
            + args.moment_weight * moment_loss
        )
        if not torch.isfinite(loss):
            raise FloatingPointError("nonfinite loss")
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.node_head.parameters(), 1.0, error_if_nonfinite=True
        )
        optimizer.step()
        with torch.no_grad():
            for name, parameter in model.node_head.named_parameters():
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
                    "grid_size": args.grid_size,
                    "peak_gpu_bytes": torch.cuda.max_memory_allocated(),
                },
            )
        if step % args.validate_every == 0 or step == args.steps:
            backup = assign_ema()
            summary, rows = evaluate()
            write_json(
                output / f"VALIDATION_{step:06d}.json",
                {"summary": summary, "rows": rows},
            )
            save_torch(
                output / f"EMA_{step:06d}.pt",
                {
                    "grid_size": args.grid_size,
                    "step": step,
                    "state_dict": {
                        key: value.cpu() for key, value in ema.items()
                    },
                },
            )
            restore(backup)

    write_json(
        output / "COMPLETE.json",
        {
            "grid_size": args.grid_size,
            "steps": args.steps,
            "batch": args.batch,
            "seed": args.seed,
            "moment_weight": args.moment_weight,
            "operator_weight": args.operator_weight,
            "elapsed_seconds": time.monotonic() - started,
            "peak_gpu_bytes": torch.cuda.max_memory_allocated(),
            "baseline_summary": baseline_summary,
            "history": history,
            "scope": (
                "grid-specific residual-head retraining on a frozen observation "
                "pyramid; target physical fields are sampled directly at the "
                "evaluated node grid for complex families"
            ),
        },
    )


if __name__ == "__main__":
    main()
