"""PCA-guided field module for the V22 DB-DAPS revision.

The module wraps the frozen v86 root-PCA predictor.  It keeps the global
root-PCA component and exposes several residual parameterizations for matched
ablations.  This file constructs no experiment by itself and opens no data.
"""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F


HERE = Path(__file__).resolve().parent
REVISION = HERE.parents[1]
V86 = REVISION / "diagnostics_v86/superkernel_training_v1"
CODEC = REVISION / "diagnostics_v59/codec.npz"
PARENT = REVISION / "diagnostics_v86/selected_asset_v1/ema_step_016000.pt"


def _load_v86():
    os.environ["V86_V61_MODELS_PATH"] = str(V86 / "vendor/v61_models.py")
    spec = importlib.util.spec_from_file_location(
        "v22_v86_superkernel_model", V86 / "superkernel_model.py"
    )
    if spec is None or spec.loader is None:
        raise ImportError("cannot load v86 SuperKernelPredictor")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _orthogonalize(residual: torch.Tensor, basis: torch.Tensor) -> torch.Tensor:
    """Remove the frozen PCA subspace from a root-space residual."""
    flat = residual.flatten(1)
    pca_part = (flat @ basis.T) @ basis
    return (flat - pca_part).reshape_as(residual)


def _node_highpass(residual: torch.Tensor) -> torch.Tensor:
    """Keep local node-to-node departures, suppressing smooth field structure."""
    batch, grid_h, grid_w, support_h, support_w = residual.shape
    if (grid_h, grid_w) != (8, 8):
        raise ValueError("expected an 8x8 node grid")
    nodes = residual.permute(0, 3, 4, 1, 2).reshape(
        batch * support_h * support_w, 1, grid_h, grid_w
    )
    padded = F.pad(nodes, (1, 1, 1, 1), mode="replicate")
    local_mean = F.avg_pool2d(padded, kernel_size=3, stride=1)
    high = nodes - local_mean
    return high.reshape(batch, support_h, support_w, grid_h, grid_w).permute(
        0, 3, 4, 1, 2
    )


def _normalize_root(root: torch.Tensor) -> torch.Tensor:
    positive = root.clamp_min(0).square()
    mass = positive.sum(dim=(-2, -1), keepdim=True)
    uniform = torch.full_like(positive, 1.0 / (root.shape[-1] * root.shape[-2]))
    return torch.where(
        mass > 1e-12, positive / mass.clamp_min(1e-12), uniform
    )


class PCAResidualField(nn.Module):
    """Matched field variants while retaining the v86 PCA predictor."""

    MODES = ("free", "pca_only", "residual_only", "orthogonal", "orthogonal_local")

    def __init__(
        self,
        mode: str = "orthogonal_local",
        parent=PARENT,
        codec=CODEC,
        orthogonal_blend: float = 1.0,
        local_blend: float = 1.0,
    ):
        super().__init__()
        if mode not in self.MODES:
            raise ValueError(f"unknown mode: {mode}")
        v86 = _load_v86()
        self.backbone = v86.SuperKernelPredictor(codec_path=str(codec))
        checkpoint = torch.load(parent, map_location="cpu", weights_only=False)
        state = checkpoint.get("state_dict", checkpoint)
        self.backbone.load_state_dict(state, strict=True)
        self.mode = mode
        self.orthogonal_blend = float(orthogonal_blend)
        self.local_blend = float(local_blend)
        if not 0.0 <= self.orthogonal_blend <= 1.0:
            raise ValueError("orthogonal_blend must be in [0,1]")
        if not 0.0 <= self.local_blend <= 1.0:
            raise ValueError("local_blend must be in [0,1]")
        self.parent_path = str(parent)
        self.codec_path = str(codec)

    @property
    def basis(self) -> torch.Tensor:
        return self.backbone.base.codec.basis.float()

    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]

    def freeze_backbone(self) -> None:
        for parameter in self.backbone.parameters():
            parameter.requires_grad_(False)

    def enable_residual_head(self) -> None:
        for parameter in self.backbone.node_head.parameters():
            parameter.requires_grad_(True)

    def _residual(self, raw: torch.Tensor) -> torch.Tensor:
        original = raw
        if self.mode in ("orthogonal", "orthogonal_local"):
            basis = self.basis.to(device=raw.device, dtype=raw.dtype)
            projected = _orthogonalize(raw, basis)
            raw = raw + self.orthogonal_blend * (projected - raw)
        if self.mode == "orthogonal_local":
            local = _node_highpass(raw)
            raw = raw + self.local_blend * (local - raw)
        return raw

    def forward(self, observation: torch.Tensor) -> dict[str, torch.Tensor]:
        # Run the original encoder/spectral branches without duplicating model
        # code, while recomputing the root composition for the selected mode.
        evidence = self.backbone.base.encoder(observation)
        with torch.autocast(device_type=observation.device.type, enabled=False):
            coords = self.backbone.base.coord_head(
                self.backbone.base.decision(evidence["pooled"].float())
            )
            base_root = self.backbone.base.codec.roots(coords)
            spectral_tokens = self.backbone.spectral(
                self.backbone.spectral_features(observation)
            )
            tokens = self.backbone.fusion(
                torch.cat((evidence["spatial_tokens"].float(), spectral_tokens), dim=-1)
            )
            raw_residual = self.backbone.node_head(
                self.backbone.node_blocks(tokens)
            ).reshape(observation.shape[0], 8, 8, 31, 31)

        residual = self._residual(raw_residual)
        if self.mode == "pca_only":
            root = base_root
        elif self.mode == "residual_only":
            root = residual
        else:
            root = base_root + residual
        kernel = _normalize_root(root)
        return {
            "kernel": kernel,
            "root": root,
            "coords": coords,
            "base_root": base_root,
            "residual_root": residual,
            "raw_residual": raw_residual,
        }


def kernel_moments(kernels: torch.Tensor) -> dict[str, torch.Tensor]:
    """Physical first and second moments for [B,8,8,K,K] kernels."""
    if (
        kernels.ndim != 5
        or kernels.shape[1] != kernels.shape[2]
        or kernels.shape[1] not in (4, 8, 16)
    ):
        raise ValueError("expected kernels [B,g,g,K,K] for g in {4,8,16}")
    device, dtype = kernels.device, kernels.dtype
    axis = torch.arange(kernels.shape[-1], device=device, dtype=dtype)
    axis = axis - (kernels.shape[-1] - 1) / 2
    mass = kernels.sum(dim=(-2, -1), keepdim=True).clamp_min(1e-12)
    cx = (kernels * axis[None, None, None, None, :]).sum(
        dim=(-2, -1), keepdim=True
    ) / mass
    cy = (kernels * axis[None, None, None, :, None]).sum(
        dim=(-2, -1), keepdim=True
    ) / mass
    dx = axis[None, None, None, None, :] - cx
    dy = axis[None, None, None, :, None] - cy
    xx = (kernels * dx.square()).sum(dim=(-2, -1), keepdim=True) / mass
    yy = (kernels * dy.square()).sum(dim=(-2, -1), keepdim=True) / mass
    xy = (kernels * dx * dy).sum(dim=(-2, -1), keepdim=True) / mass
    return {
        "cx": cx.squeeze(-1).squeeze(-1),
        "cy": cy.squeeze(-1).squeeze(-1),
        "xx": xx.squeeze(-1).squeeze(-1),
        "yy": yy.squeeze(-1).squeeze(-1),
        "xy": xy.squeeze(-1).squeeze(-1),
    }


def moment_regularizer(
    kernels: torch.Tensor,
    eps: float = 1e-6,
    grid_size: int | None = None,
) -> torch.Tensor:
    """Robust adjacent-node centroid/extent continuity."""
    if grid_size is not None and kernels.shape[1:3] != (grid_size, grid_size):
        raise ValueError("kernel grid does not match grid_size")
    moments = kernel_moments(kernels)
    terms = []
    for key in ("cx", "cy", "xx", "yy", "xy"):
        value = moments[key]
        terms.append(torch.sqrt((value[:, 1:, :] - value[:, :-1, :]).square() + eps).mean())
        terms.append(torch.sqrt((value[:, :, 1:] - value[:, :, :-1]).square() + eps).mean())
    return torch.stack(terms).mean()


def moment_diagnostics(
    kernels: torch.Tensor,
    grid_size: int | None = None,
) -> dict[str, float]:
    if grid_size is not None and kernels.shape[1:3] != (grid_size, grid_size):
        raise ValueError("kernel grid does not match grid_size")
    with torch.no_grad():
        moments = kernel_moments(kernels.detach().float())
        register = {}
        for key, value in moments.items():
            dx = (value[:, 1:, :] - value[:, :-1, :]).abs().mean()
            dy = (value[:, :, 1:] - value[:, :, :-1]).abs().mean()
            register[f"{key}_adjacent_mean_abs"] = float(0.5 * (dx + dy))
        register["regularizer"] = float(
            moment_regularizer(
                kernels.detach().float(),
                grid_size=grid_size,
            )
        )
        return register

