"""DB-DAPS sampler with an optional PCA-guided PSF branch.

The original image diffusion branch, outer annealing schedule, EFF likelihood,
and Gauss-Seidel correction remain unchanged.  The PCA predictor replaces the
learned full-field kernel denoiser in the PSF branch and supplies a
measurement-dependent clean-field estimate at each outer level.  The final PSF
is still the result of the coupled sampler.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F


PIPELINE = Path("/media/gsn/DATA/neurocom_local/pipeline")
if str(PIPELINE) not in sys.path:
    sys.path.insert(0, str(PIPELINE))

from guided_diffusion.samplers_blinddaps import BlindDAPS, default_outer_timesteps
from model import moment_regularizer


def pca_field_to_diffusion(field: torch.Tensor) -> torch.Tensor:
    """Map [B,8,8,31,31] effective kernels to the legacy [B,3,256,256] field.

    Legacy storage discards the first row and column before applying the
    31x31 effective support, so the inverse mapping pads them with zeros.
    """
    if field.ndim != 5 or tuple(field.shape[1:]) != (8, 8, 31, 31):
        raise ValueError("PCA field must have shape [B,8,8,31,31]")
    field = field.float().clamp_min(0)
    field = field / field.sum((-2, -1), keepdim=True).clamp_min(1e-12)
    field = F.pad(field, (1, 0, 1, 0))
    batch = field.shape[0]
    field = field.unsqueeze(1).permute(0, 1, 2, 4, 3, 5)
    field = field.reshape(batch, 1, 256, 256)
    return (field.repeat(1, 3, 1, 1) * 2.0 - 1.0).contiguous()


def diffusion_to_effective_kernel(field: torch.Tensor) -> torch.Tensor:
    """Convert a raw legacy field into normalized effective 31x31 kernels."""
    if field.ndim != 4 or field.shape[1:] != (3, 256, 256):
        raise ValueError("legacy kernel field must be [B,3,256,256]")
    value = ((field[:, :1] + 1.0) * 0.5).clamp_min(0)
    value = value.reshape(value.shape[0], 1, 8, 32, 8, 32)
    value = value.permute(0, 1, 2, 4, 3, 5).squeeze(1)
    value = value[..., 1:, 1:]
    return value / value.sum((-2, -1), keepdim=True).clamp_min(1e-12)


class PCAMomentGaussSeidel(torch.nn.Module):
    """Original GS correction plus a weak robust moment-consistency term."""

    def __init__(
        self,
        operator,
        noiser=None,
        num_steps: int = 200,
        lr: float = 5e-5,
        lr_kernel: float = 4e-9,
        tau: float = 0.02,
        lr_min_ratio: float = 1e-3,
        sigma_floor: float = 1e-2,
        sigma_ceil: float = 1e2,
        moment_weight: float = 0.0,
        no_kpull: bool = False,
        **_,
    ):
        super().__init__()
        self.operator = operator
        self.noiser = noiser
        self.num_steps = int(num_steps)
        self.lr = float(lr)
        self.lr_kernel = float(lr_kernel)
        self.tau = float(tau)
        self.lr_min_ratio = float(lr_min_ratio)
        self.sigma_floor = float(sigma_floor)
        self.sigma_ceil = float(sigma_ceil)
        self.no_kpull = bool(no_kpull)
        if moment_weight < 0:
            raise ValueError("moment_weight must be nonnegative")
        self.moment_weight = float(moment_weight)

    def get_lr(self, ratio, base):
        return (1.0 + ratio * (self.lr_min_ratio - 1.0)) * base

    def conditioning(self, x_prev, x_0_hat, measurement, scale, ratio, r, **kwargs):
        keys = sorted(x_prev.keys())
        assert keys == ["img", "kernel"], keys
        if not math.isfinite(r) or r <= 0:
            sigma = self.sigma_floor
        else:
            sigma = min(
                max(
                    math.sqrt(max(1 - r**2, 0.0)) / max(r, 1e-8),
                    self.sigma_floor,
                ),
                self.sigma_ceil,
            )

        x0hat = {k: x_0_hat[k].detach().clone() for k in keys}
        x_img = x0hat["img"].clone().requires_grad_(True)
        x_ker = x0hat["kernel"].clone().requires_grad_(True)
        lr_img = self.get_lr(ratio, self.lr)
        lr_ker = self.get_lr(ratio, self.lr_kernel)
        opt_img = torch.optim.Adam([x_img], lr=lr_img)
        opt_ker = torch.optim.Adam([x_ker], lr=lr_ker)
        tau2 = self.tau**2
        sig2 = sigma**2
        loss = None

        for _ in range(self.num_steps):
            opt_img.zero_grad(set_to_none=True)
            y_pred = self.operator.forward(x_img, x_ker.detach())
            loss = torch.sum((measurement - y_pred) ** 2) / tau2
            loss = loss + torch.sum((x_img - x0hat["img"]) ** 2) / sig2
            loss.backward()
            torch.nn.utils.clip_grad_norm_([x_img], 10.0)
            opt_img.step()

            opt_ker.zero_grad(set_to_none=True)
            y_pred = self.operator.forward(x_img.detach(), x_ker)
            loss = torch.sum((measurement - y_pred) ** 2) / tau2
            if not self.no_kpull:
                loss = loss + torch.sum((x_ker - x0hat["kernel"]) ** 2) / sig2
            if self.moment_weight:
                moments = moment_regularizer(diffusion_to_effective_kernel(x_ker))
                # Geometry is most useful in the early outer levels. Keep the
                # weak physical term active throughout but anneal its strength.
                loss = loss + self.moment_weight * (1.0 - 0.5 * ratio) * moments
            loss.backward()
            torch.nn.utils.clip_grad_norm_([x_ker], 10.0)
            opt_ker.step()

            if not torch.isfinite(x_img).all() or not torch.isfinite(x_ker).all():
                return {k: x0hat[k] for k in keys}, loss

        return {"img": x_img.detach(), "kernel": x_ker.detach()}, loss


class PCABlindDAPS(BlindDAPS):
    """DB-DAPS loop whose kernel denoiser is a PCA field predictor."""

    def p_sample_loop(
        self,
        model,
        x_start,
        measurement,
        measurement_cond_fn,
        record,
        save_root,
        outer_timesteps=None,
        fixed_kernel=None,
        pca_prediction=None,
        fix_predicted_kernel=False,
    ):
        if pca_prediction is None:
            return super().p_sample_loop(
                model,
                x_start,
                measurement,
                measurement_cond_fn,
                record,
                save_root,
                outer_timesteps=outer_timesteps,
                fixed_kernel=fixed_kernel,
            )

        if outer_timesteps is None:
            outer_timesteps = {
                name: default_outer_timesteps(5) for name in x_start
            }
        elif isinstance(outer_timesteps, (list, tuple)):
            outer_timesteps = {
                name: list(outer_timesteps) for name in x_start
            }

        n_levels = max(len(value) for value in outer_timesteps.values())
        x_prev = x_start
        device = measurement.device
        batch_size = measurement.shape[0]
        alphas_cumprod = torch.from_numpy(self.alphas_cumprod).to(device)
        trace = []

        for level in range(n_levels):
            x_prev = {
                name: value.requires_grad_() for name, value in x_prev.items()
            }
            output = {}
            eps_pred = {}

            image_times = outer_timesteps["img"]
            image_t = image_times[min(level, len(image_times) - 1)]
            time = torch.full(
                (batch_size,), image_t, device=device, dtype=torch.long
            )
            image_out = self.p_sample_x_start(model["img"], x_prev["img"], time)
            output["img"] = {
                "sample": x_prev["img"],
                "pred_xstart": image_out["pred_xstart"],
            }
            eps_pred["img"] = image_out["model_output"].detach()

            kernel_times = outer_timesteps["kernel"]
            kernel_t = kernel_times[min(level, len(kernel_times) - 1)]
            alpha_t = alphas_cumprod[kernel_t]
            predicted = pca_prediction.detach()
            output["kernel"] = {
                "sample": x_prev["kernel"],
                "pred_xstart": predicted,
            }
            denominator = torch.sqrt(1.0 - alpha_t).clamp_min(1e-8)
            eps_pred["kernel"] = (
                x_prev["kernel"] - torch.sqrt(alpha_t) * predicted
            ).div(denominator).detach()

            alpha_bar = alphas_cumprod[image_t]
            alpha_bar_prev = alphas_cumprod[max(int(image_t) - 1, 0)]
            beta_prod_t = 1.0 - alpha_bar
            beta_prod_t_prev = 1.0 - alpha_bar_prev
            v = (beta_prod_t_prev / beta_prod_t) * (
                1.0 - alpha_bar / alpha_bar_prev
            )
            r = math.sqrt(v / (v + 1.0))
            x_0_hat = {
                name: value["pred_xstart"] for name, value in output.items()
            }
            x_0_update, norm = measurement_cond_fn(
                measurement=measurement,
                noisy_measurement=None,
                x_prev=x_prev,
                x_0_hat=x_0_hat,
                scale=1.0,
                ratio=level / max(n_levels - 1, 1),
                r=r,
            )
            x_0_update = {
                name: value.detach() for name, value in x_0_update.items()
            }
            if fix_predicted_kernel:
                x_0_update["kernel"] = predicted
            elif fixed_kernel is not None:
                x_0_update["kernel"] = fixed_kernel

            transition = {}
            for name in x_0_update:
                times = outer_timesteps[name]
                if fix_predicted_kernel and name == "kernel":
                    x_prev[name] = predicted
                    transition[name] = 0.0
                elif level < len(times) - 1:
                    next_t = times[level + 1]
                    a_next = torch.sqrt(alphas_cumprod[next_t])
                    s_next = torch.sqrt(1.0 - alphas_cumprod[next_t])
                    next_value = a_next * x_0_update[name] + s_next * eps_pred[name]
                    x_prev[name] = next_value.detach()
                    transition[name] = float(
                        (next_value - x_0_update[name]).abs().mean()
                    )
                else:
                    x_prev[name] = x_0_update[name]
                    transition[name] = 0.0

            with torch.no_grad():
                predicted_eff = diffusion_to_effective_kernel(x_0_update["kernel"])
                prior_eff = diffusion_to_effective_kernel(predicted)
                conditioning_owner = getattr(measurement_cond_fn, "__self__", None)
                if conditioning_owner is None or not hasattr(conditioning_owner, "operator"):
                    raise ValueError("PCA-DAPS needs an operator-owning conditioning method")
                response = conditioning_owner.operator.forward(
                    x_0_update["img"], x_0_update["kernel"]
                )
                trace.append(
                    {
                        "level": level,
                        "image_t": int(image_t),
                        "kernel_t": int(kernel_t),
                        "correction_loss": float(norm),
                        "image_transition_magnitude": transition.get("img"),
                        "kernel_transition_magnitude": transition.get("kernel"),
                        "kernel_prior_l1": float(
                            (predicted_eff - prior_eff).abs().sum((-2, -1)).mean()
                        ),
                        "measurement_mse": float(
                            (response - measurement).square().mean()
                        ),
                    }
                )

        return x_prev, trace

