"""PCA-guided kernel branch for the existing DB-DAPS sampler.

The adapter replaces the time-conditioned full-field kernel denoiser with the
selected observation-only root-PCA/residual field predictor.  Annealing, EFF,
the image branch, and the coupled Langevin correction remain outside this
module.  The predictor is evaluated once per observation and supplies the
clean kernel-field center used at every outer level.
"""
from __future__ import annotations

import importlib.util
import math
import os
from pathlib import Path

import torch
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parents[2]
PCA_MODEL_SOURCE = ROOT / "diagnostics_v86/superkernel_training_v1/superkernel_model.py"
PCA_V61_MODELS = ROOT / "diagnostics_v86/superkernel_training_v1/vendor/v61_models.py"
PCA_CHECKPOINT = ROOT / "diagnostics_v86/selected_asset_v1/ema_step_016000.pt"
PCA_CODEC = ROOT / "diagnostics_v59/codec.npz"


def kernel_field_31_to_db_daps(kernel: torch.Tensor) -> torch.Tensor:
    """Convert normalized [B,8,8,31,31] PCA output to the DB-DAPS field.

    The native 31x31 crop removes the first row and column from a 32x32 tile.
    Padding top/left therefore restores the DB-DAPS geometry.  The resulting
    [B,3,256,256] field is normalized independently in every 32x32 tile, just
    as the original EFF operator expects.
    """
    if kernel.ndim != 5 or tuple(kernel.shape[1:]) != (8, 8, 31, 31):
        raise ValueError("PCA kernel must have shape [B,8,8,31,31]")
    if not torch.is_floating_point(kernel) or not torch.isfinite(kernel).all():
        raise ValueError("PCA kernel must be finite floating point")
    if (kernel < 0).any():
        raise ValueError("PCA kernel must be nonnegative")
    tiled = F.pad(kernel[:, None], (1, 0, 1, 0))  # [B,1,8,8,32,32]
    tiled = tiled / tiled.sum((-2, -1), keepdim=True).clamp_min(1e-12)
    field = tiled.permute(0, 1, 2, 4, 3, 5).reshape(
        kernel.shape[0], 1, 8 * 32, 8 * 32
    )
    return field.expand(-1, 3, -1, -1)


def _load_pca_class():
    os.environ["V86_V61_MODELS_PATH"] = str(PCA_V61_MODELS)
    spec = importlib.util.spec_from_file_location("_v22_selected_superkernel", PCA_MODEL_SOURCE)
    if spec is None or spec.loader is None:
        raise ImportError("Unable to load selected PCA model source")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.SuperKernelPredictor


def load_selected_pca_predictor(device: torch.device):
    """Strictly load the selected v86 EMA16000 predictor."""
    cls = _load_pca_class()
    model = cls(codec_path=PCA_CODEC)
    checkpoint = torch.load(PCA_CHECKPOINT, map_location="cpu", weights_only=False)
    if checkpoint.get("step") != 16000:
        raise ValueError("Expected selected v86 EMA step 16000")
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    return model.eval().requires_grad_(False).to(device)


class PCAGuidedKernelModel:
    """Epsilon-emitting adapter compatible with ``BlindDAPS.p_sample_x_start``.

    The sampler calls a branch model as ``model(x_t, t)`` and interprets the
    returned epsilon as a denoising direction.  We instead know the selected
    clean-field center ``x0``.  The inverse VP relation

        eps = (x_t - sqrt(alpha_bar_t) x0) / sqrt(1-alpha_bar_t)

    makes the existing sampler return exactly ``x0`` before its EFF correction.
    No sampler code is changed or monkey-patched.
    """

    def __init__(self, predictor, *, guide_strength: float = 1.0):
        if not 0.0 < guide_strength <= 1.0:
            raise ValueError("guide_strength must be in (0,1]")
        self.predictor = predictor
        self.guide_strength = float(guide_strength)
        betas = torch.linspace(1e-4, 0.02, 1000, dtype=torch.float64)
        self._alpha_bar = torch.cumprod(1.0 - betas, dim=0)
        self._center = None
        self.calls = 0

    @torch.no_grad()
    def reset(self, observation: torch.Tensor) -> torch.Tensor:
        if observation.ndim != 4 or tuple(observation.shape[1:]) != (3, 256, 256):
            raise ValueError("Observation must have shape [B,3,256,256]")
        if not torch.isfinite(observation).all():
            raise ValueError("Observation must be finite")
        prediction = self.predictor(observation.float())["kernel"].float()
        field01 = kernel_field_31_to_db_daps(prediction)
        self._center = (field01 * 2.0 - 1.0).detach()
        self.calls = 0
        return prediction

    def __call__(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        if self._center is None or self._center.shape != x.shape:
            raise RuntimeError("Call reset(observation) before sampling")
        if t.ndim != 1 or t.shape[0] != x.shape[0]:
            raise ValueError("Timestep must have shape [B]")
        if not torch.isfinite(x).all():
            raise ValueError("Noisy kernel state must be finite")
        index = t.detach().long().cpu().clamp(0, 999)
        alpha = self._alpha_bar[index].to(device=x.device, dtype=x.dtype)
        alpha = alpha.reshape(-1, 1, 1, 1)
        sqrt_alpha = alpha.sqrt()
        sqrt_one_minus = (1.0 - alpha).clamp_min(1e-20).sqrt()
        x0 = self.guide_strength * self._center + (1.0 - self.guide_strength) * x
        epsilon = (x - sqrt_alpha * x0) / sqrt_one_minus
        if not torch.isfinite(epsilon).all():
            raise FloatingPointError("Nonfinite PCA-guided epsilon")
        self.calls += 1
        return epsilon

    def metadata(self) -> dict:
        return {
            "role": "PCA/root-residual clean-field center inside DB-DAPS annealing",
            "guide_strength": self.guide_strength,
            "predictor": "v86_selected_EMA16000",
            "predictor_checkpoint": str(PCA_CHECKPOINT),
            "codec": str(PCA_CODEC),
            "field_conversion": "pad_top_left_31_to_32;tile;perpixel_simplex",
            "learned_time_conditioned_kernel_score": False,
        }
