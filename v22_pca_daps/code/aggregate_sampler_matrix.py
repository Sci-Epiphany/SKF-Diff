"""Aggregate completed PCA-DAPS sampler matrices into matched reports."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np


METRICS = (
    "image_psnr",
    "image_ssim",
    "reblur_psnr",
    "reblur_ssim",
    "inference_seconds",
)
KERNEL_METRICS = (
    "l1_per_kernel",
    "rmse_coefficient",
    "centroid_pixels",
    "negative_fraction",
)


def read_jobs(root: Path):
    state = json.loads((root / "MATRIX_STATE.json").read_text())
    rows = []
    for job in state["completed"]:
        output = Path(job.get("output", job["out"]))
        metric_path = output / "metrics.json"
        if not metric_path.is_file():
            continue
        payload = json.loads(metric_path.read_text())
        row = {
            "variant": payload["variant"],
            "family": job["family"],
            "case": Path(job["pickle"]).stem,
            "output": str(output),
        }
        row.update({name: payload[name] for name in METRICS})
        row.update({name: payload["kernel"][name] for name in KERNEL_METRICS})
        rows.append(row)
    return state, rows


def summarize(rows):
    result = {}
    groups = sorted({row["family"] for row in rows}) + ["all"]
    for group in groups:
        selected = rows if group == "all" else [
            row for row in rows if row["family"] == group
        ]
        if not selected:
            continue
        result[group] = {
            "n": len(selected),
            **{
                name: math.fsum(row[name] for row in selected) / len(selected)
                for name in METRICS + KERNEL_METRICS
            },
        }
    return result


def paired(reference, candidate, metric, samples=10000, seed=20261211):
    ref = {(row["family"], row["case"]): row[metric] for row in reference}
    can = {(row["family"], row["case"]): row[metric] for row in candidate}
    keys = sorted(set(ref) & set(can))
    if not keys:
        return None
    delta = np.asarray([can[key] - ref[key] for key in keys], dtype=np.float64)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(delta), (samples, len(delta)))
    means = delta[draws].mean(axis=1)
    lower_is_better = metric in {
        "inference_seconds", "l1_per_kernel", "rmse_coefficient",
        "centroid_pixels", "negative_fraction",
    }
    return {
        "n": len(delta),
        "mean_candidate_minus_reference": float(delta.mean()),
        "ci95": [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))],
        "wins_candidate": int((delta < 0).sum()) if lower_is_better else int((delta > 0).sum()),
        "ties": int((delta == 0).sum()),
        "losses_candidate": int((delta > 0).sum()) if lower_is_better else int((delta < 0).sum()),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dbdaps", type=Path, required=True)
    parser.add_argument("--variants", nargs="+", type=Path, required=True)
    parser.add_argument("--labels", nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.labels is not None and len(args.labels) != len(args.variants):
        raise ValueError("--labels must match --variants")

    db_state, db_rows = read_jobs(args.dbdaps)
    variants = {}
    for index, raw in enumerate(args.variants):
        state, rows = read_jobs(raw)
        name = args.labels[index] if args.labels is not None else (
            rows[0]["variant"] if rows else state["arguments"]["variants"][0]
        )
        variants[name] = {
            "root": str(raw.resolve()),
            "summary": summarize(rows),
            "rows": rows,
        }
    result = {
        "dbdaps": {
            "root": str(args.dbdaps.resolve()),
            "summary": summarize(db_rows),
            "rows": db_rows,
        },
        "variants": variants,
        "paired_vs_dbdaps": {
            name: {
                metric: paired(db_rows, payload["rows"], metric)
                for metric in METRICS + KERNEL_METRICS
            }
            for name, payload in variants.items()
        },
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "SUMMARY.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )

    lines = [
        "# Matched sampler summary",
        "",
        "| Variant | n | Image PSNR | Image SSIM | Reblur PSNR | Reblur SSIM | PSF L1 | Centroid | Seconds |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    db_value = result["dbdaps"]["summary"]["all"]
    lines.append(
        f"| dbdaps | {db_value['n']} | {db_value['image_psnr']:.4f} | "
        f"{db_value['image_ssim']:.4f} | {db_value['reblur_psnr']:.4f} | "
        f"{db_value['reblur_ssim']:.4f} | {db_value['l1_per_kernel']:.4f} | "
        f"{db_value['centroid_pixels']:.4f} | {db_value['inference_seconds']:.2f} |"
    )
    for name, payload in result["variants"].items():
        value = payload["summary"]["all"]
        lines.append(
            f"| {name} | {value['n']} | {value['image_psnr']:.4f} | "
            f"{value['image_ssim']:.4f} | {value['reblur_psnr']:.4f} | "
            f"{value['reblur_ssim']:.4f} | {value['l1_per_kernel']:.4f} | "
            f"{value['centroid_pixels']:.4f} | {value['inference_seconds']:.2f} |"
        )
    lines.extend(["", "## Paired variants minus DB-DAPS", ""])
    for name, values in result["paired_vs_dbdaps"].items():
        lines.append(f"### {name}")
        lines.append("")
        for metric, value in values.items():
            if value is None:
                continue
            ci = value["ci95"]
            lines.append(
                f"- {metric}: {value['mean_candidate_minus_reference']:.6f}, "
                f"95% [{ci[0]:.6f}, {ci[1]:.6f}]"
            )
        lines.append("")
    (args.out / "SUMMARY.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()

