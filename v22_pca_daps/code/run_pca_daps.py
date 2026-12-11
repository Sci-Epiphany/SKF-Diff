"""Run a matched DB-DAPS / PCA-DAPS case under one audited protocol."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import pickle
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from skimage.metrics import structural_similarity


HERE = Path(__file__).resolve().parent
REVISION = HERE.parents[1]
PIPELINE = Path("/media/gsn/DATA/neurocom_local/pipeline")
for path in (HERE, REVISION / "diagnostics_v1", PIPELINE):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from core import kernel_metrics, psnr
from guided_diffusion.gaussian_diffusion import create_sampler
from guided_diffusion.measurements import get_operator
from model import PCAResidualField
from models import load_model
from pca_daps_sampler import (
    PCABlindDAPS,
    PCAMomentGaussSeidel,
    pca_field_to_diffusion,
)


def _jsonable(value):
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    return value


def write_json(path: Path, payload: dict) -> None:
    temporary = Path(path).with_suffix(Path(path).suffix + ".tmp")
    temporary.write_text(
        json.dumps(_jsonable(payload), indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def digest(path: Path) -> str:
    hasher = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def json_ready(value):
    """Convert NumPy scalar metrics to strict-JSON Python scalars."""
    if isinstance(value, dict):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def to01(image: torch.Tensor) -> np.ndarray:
    value = ((image.detach().cpu().float().squeeze(0) + 1.0) * 0.5)
    return value.clamp(0, 1).permute(1, 2, 0).numpy()


def normalize_storage(kernel: torch.Tensor) -> torch.Tensor:
    value = ((kernel + 1.0) * 0.5).clamp_min(0)
    batch, channels, _, _ = value.shape
    tiled = value.reshape(batch, channels, 8, 32, 8, 32).permute(0, 1, 2, 4, 3, 5)
    tiled = tiled / tiled.sum((-2, -1), keepdim=True).clamp_min(1e-12)
    return tiled.permute(0, 1, 2, 4, 3, 5).reshape(batch, channels, 256, 256)


def build_image_model(path: Path, device: str):
    model, info = load_model("image_unet", path, device)
    return model, info


def build_kernel_model(path: Path, device: str):
    model, info = load_model("kernel_unet", path, device)
    return model, info


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--variant",
        required=True,
        choices=(
            "dbdaps",
            "pca_daps",
            "pca_daps_moment",
            "pca_fixed",
            "pca_daps_blockwise",
        ),
    )
    parser.add_argument("--pickle", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--respacing", type=int, default=5)
    parser.add_argument("--kernel-t0", type=int, default=200)
    parser.add_argument("--inner-steps", type=int, default=200)
    parser.add_argument("--lr-img", type=float, default=5e-5)
    parser.add_argument("--lr-kernel", type=float, default=4e-9)
    parser.add_argument("--tau", type=float, default=0.02)
    parser.add_argument("--sigma-floor", type=float, default=1e-2)
    parser.add_argument("--moment-weight", type=float, default=0.01)
    parser.add_argument(
        "--pca-mode",
        choices=("free", "pca_only", "residual_only", "orthogonal", "orthogonal_local"),
        default="free",
    )
    parser.add_argument("--pca-checkpoint", type=Path)
    parser.add_argument(
        "--models", type=Path, default=Path("/media/gsn/DATA/neurocom_local/models")
    )
    parser.add_argument(
        "--image-checkpoint",
        type=Path,
        default=Path("/media/gsn/DATA/neurocom_local/models/lsun_bedroom.pt"),
    )
    parser.add_argument(
        "--kernel-checkpoint",
        type=Path,
        default=Path(
            "/media/gsn/DATA/neurocom_local/models/ema_0.9999_1050000.pt"
        ),
    )
    args = parser.parse_args()

    if args.respacing < 2:
        raise ValueError("respacing must be at least 2")
    if args.inner_steps < 1:
        raise ValueError("inner correction must be active")
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=False)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")

    started = time.monotonic()
    write_json(
        args.out / "STARTED.json",
        {
            "pid": __import__("os").getpid(),
            "variant": args.variant,
            "pickle": str(args.pickle.resolve()),
            "pickle_sha256": digest(args.pickle),
            "started_unix": time.time(),
        },
    )

    with args.pickle.open("rb") as handle:
        data = pickle.load(handle)
    observation = data["L"].float().to(args.device)
    sharp = data["H"].float().to(args.device)
    truth_raw = data["kernel"].float().to(args.device)
    sigma = float(data["sigma"])

    image_model, image_info = build_image_model(args.image_checkpoint, args.device)
    predictor = None
    prediction = None
    kernel_info = None
    if args.variant == "dbdaps":
        kernel_model, kernel_info = build_kernel_model(
            args.kernel_checkpoint, args.device
        )
        models = {"img": image_model, "kernel": kernel_model}
    else:
        predictor = PCAResidualField(args.pca_mode).to(args.device).eval()
        if args.pca_checkpoint is not None:
            checkpoint = torch.load(
                args.pca_checkpoint, map_location="cpu", weights_only=False
            )
            state = checkpoint.get("state_dict", checkpoint)
            predictor.backbone.node_head.load_state_dict(state, strict=True)
        for parameter in predictor.parameters():
            parameter.requires_grad_(False)
        blind_input = observation.clamp(0, 1)
        with torch.no_grad():
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                prediction = predictor(blind_input)["kernel"].float()
        prediction = pca_field_to_diffusion(prediction)
        models = {"img": image_model, "kernel": image_model}

    operator_name = (
        "sv_blind_blur"
        if args.variant == "pca_daps_blockwise"
        else "sv_blur_overlap"
    )
    operator = get_operator(
        device=args.device,
        name=operator_name,
        stride=16,
        support=64,
    )
    moment_weight = (
        args.moment_weight if args.variant == "pca_daps_moment" else 0.0
    )
    conditioning = PCAMomentGaussSeidel(
        operator=operator,
        noiser=None,
        num_steps=args.inner_steps,
        lr=args.lr_img,
        lr_kernel=args.lr_kernel,
        tau=args.tau,
        lr_min_ratio=1e-3,
        sigma_floor=args.sigma_floor,
        moment_weight=moment_weight,
    )

    sampler = create_sampler(
        sampler="blind_daps",
        steps=1000,
        noise_schedule="linear",
        model_mean_type="annealing_epsilon",
        model_var_type="learned_range",
        dynamic_threshold=False,
        clip_denoised=True,
        rescale_timesteps=False,
        timestep_respacing=1000,
    )
    if not isinstance(sampler, PCABlindDAPS):
        # The registered BlindDAPS is the method under study; use its exact
        # inherited transition code and attach the PCA override at runtime.
        sampler.__class__ = PCABlindDAPS

    from guided_diffusion.samplers_blinddaps import default_outer_timesteps

    image_times = default_outer_timesteps(args.respacing)
    if args.variant == "dbdaps":
        kernel_times = [
            value for value in (600, 400, 200, 100, 0) if value >= args.kernel_t0
        ]
        if kernel_times[-1] != 0:
            kernel_times.append(0)
    else:
        # PCA provides a clean-field center at every outer level. Align its
        # diffusion-time schedule with the image branch so no level is
        # repeated after the image branch already reaches t=0.
        kernel_times = [
            int(round(value * args.kernel_t0 / max(image_times[0], 1)))
            for value in image_times
        ]
        kernel_times[-1] = 0
    outer_times = {"img": image_times, "kernel": kernel_times}

    beta = np.linspace(1e-4, 0.02, 1000)
    alpha_cumprod = np.cumprod(1.0 - beta)
    first_kernel_t = kernel_times[0]
    kernel_generator = torch.Generator(device=args.device).manual_seed(
        args.seed + 100000
    )
    if prediction is None:
        kernel_start = (
            math.sqrt(alpha_cumprod[first_kernel_t]) * -0.998
            + math.sqrt(1.0 - alpha_cumprod[first_kernel_t])
            * torch.randn(truth_raw.shape, device=args.device, generator=kernel_generator)
        )
    else:
        kernel_start = (
            math.sqrt(alpha_cumprod[first_kernel_t]) * prediction
            + math.sqrt(1.0 - alpha_cumprod[first_kernel_t])
            * torch.randn(prediction.shape, device=args.device, generator=kernel_generator)
        )
    image_generator = torch.Generator(device=args.device).manual_seed(args.seed)
    x_start = {
        "img": torch.randn(
            observation.shape, device=args.device, generator=image_generator
        ),
        "kernel": kernel_start,
    }

    torch.cuda.reset_peak_memory_stats()
    inference_start = time.monotonic()
    output = sampler.p_sample_loop(
        model=models,
        x_start=x_start,
        measurement=observation * 2.0 - 1.0,
        measurement_cond_fn=conditioning.conditioning,
        record=False,
        save_root=str(args.out / "progress"),
        outer_timesteps=outer_times,
        pca_prediction=prediction,
        fix_predicted_kernel=args.variant == "pca_fixed",
    )
    if args.variant == "dbdaps":
        result, trace = output, None
    else:
        result, trace = output
    inference_seconds = time.monotonic() - inference_start

    image = result["img"]
    kernel_raw = result["kernel"]
    image01 = to01(image)
    sharp01 = to01(sharp * 2.0 - 1.0)
    # Both tensors are legacy [B,3,256,256] PSF-field images. The sampler
    # already enforces the per-tile simplex, so keep the field geometry for
    # the shared kernel metric instead of treating it as an 8x8 node tensor.
    kernel_normalized = ((kernel_raw + 1.0) * 0.5).clamp(0.0, 1.0)
    truth_normalized = truth_raw.clamp(0.0, 1.0)
    reblur = operator.forward(
        sharp,
        kernel_raw,
    )
    metrics = {
        "variant": args.variant,
        "input_psnr": psnr(observation, sharp),
        "image_psnr": psnr((image + 1.0) * 0.5, sharp),
        "image_ssim": float(
            structural_similarity(
                image01, sharp01, data_range=1.0, channel_axis=-1
            )
        ),
        # The EFF operator is linear and is evaluated in [0,1] image space here.
        "reblur_psnr": psnr(reblur, observation),
        "reblur_ssim": float(
            structural_similarity(
                to01(reblur * 2.0 - 1.0),
                to01(observation * 2.0 - 1.0),
                data_range=1.0,
                channel_axis=-1,
            )
        ),
        "kernel": kernel_metrics(kernel_normalized, truth_normalized),
        "inference_seconds": inference_seconds,
        "peak_gpu_bytes": torch.cuda.max_memory_allocated(),
        "trace": trace,
    }
    np.savez_compressed(
        args.out / "tensors.npz",
        image=image.detach().cpu().numpy(),
        kernel_raw=kernel_raw.detach().cpu().numpy(),
        kernel=kernel_normalized.detach().cpu().numpy(),
        observation=observation.detach().cpu().numpy(),
        sharp=sharp.detach().cpu().numpy(),
        truth_kernel=truth_normalized.detach().cpu().numpy(),
        pca_prediction=(
            None if prediction is None else prediction.detach().cpu().numpy()
        ),
    )
    write_json(args.out / "metrics.json", json_ready(metrics))
    write_json(
        args.out / "manifest.json",
        json_ready({
            "arguments": {
                key: str(value) if isinstance(value, Path) else value
                for key, value in vars(args).items()
            },
            "variant": args.variant,
            "measurement_seconds": inference_seconds,
            "image_model": image_info,
            "kernel_model": kernel_info,
            "pca_predictor": (
                None
                if predictor is None
                else {
                    "mode": args.pca_mode,
                    "checkpoint": (
                        str(args.pca_checkpoint.resolve())
                        if args.pca_checkpoint is not None
                        else None
                    ),
                    "parent": str(Path(predictor.parent_path).resolve()),
                    "parent_sha256": digest(Path(predictor.parent_path)),
                    "codec": str(Path(predictor.codec_path).resolve()),
                    "codec_sha256": digest(Path(predictor.codec_path)),
                    "parameters": sum(p.numel() for p in predictor.parameters()),
                }
            ),
            "operator": operator_name,
            "outer_timesteps": outer_times,
            "gt_use": "evaluation only; never passed to predictor or sampler",
            "source_sha256": {
                str(path.resolve()): digest(path)
                for path in (
                    Path(__file__),
                    HERE / "pca_daps_sampler.py",
                    HERE / "model.py",
                )
            },
            "elapsed_seconds": time.monotonic() - started,
        }),
    )
    write_json(
        args.out / "COMPLETE.json",
        {
            "completed": True,
            "variant": args.variant,
            "metrics_sha256": digest(args.out / "metrics.json"),
            "tensors_sha256": digest(args.out / "tensors.npz"),
        },
    )
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
