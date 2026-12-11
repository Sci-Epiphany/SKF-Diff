"""Summarize completed PCA-DAPS matrix runs without changing raw evidence."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--matrix", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for path in sorted(args.matrix.glob("*/*/*/metrics.json")):
        payload = json.loads(path.read_text())
        rows.append(
            {
                "variant": path.parents[2].name,
                "family": path.parents[1].name,
                "case": path.parent.name,
                "image_psnr": payload["image_psnr"],
                "image_ssim": payload["image_ssim"],
                "reblur_psnr": payload["reblur_psnr"],
                "kernel_l1": payload["kernel"]["l1_per_kernel"],
                "kernel_rmse": payload["kernel"]["rmse_coefficient"],
                "centroid_pixels": payload["kernel"]["centroid_pixels"],
                "seconds": payload["inference_seconds"],
            }
        )
    groups = {}
    for row in rows:
        for key in ("all", row["family"]):
            groups.setdefault((row["variant"], key), []).append(row)
    summary = {}
    for (variant, group), items in sorted(groups.items()):
        summary.setdefault(variant, {})[group] = {
            "n": len(items),
            **{
                metric: math.fsum(item[metric] for item in items) / len(items)
                for metric in (
                    "image_psnr",
                    "image_ssim",
                    "reblur_psnr",
                    "kernel_l1",
                    "kernel_rmse",
                    "seconds",
                )
            },
        }
    output = {"rows": rows, "summary": summary}
    (args.matrix / "SUMMARY.json").write_text(
        json.dumps(output, indent=2, allow_nan=False) + "\n"
    )
    for variant in sorted(summary):
        all_group = summary[variant].get("all")
        if all_group:
            print(
                variant,
                "PSNR",
                round(all_group["image_psnr"], 4),
                "SSIM",
                round(all_group["image_ssim"], 4),
                "PSF-L1",
                round(all_group["kernel_l1"], 6),
                "seconds",
                round(all_group["seconds"], 2),
            )


if __name__ == "__main__":
    main()
