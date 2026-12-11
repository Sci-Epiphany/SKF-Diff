"""Sequential, resumable PCA-DAPS experiment matrix."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = Path("/media/gsn/DATA/neurocom_local/data")
VARIANTS = (
    "dbdaps",
    "pca_daps",
    "pca_daps_moment",
    "pca_fixed",
    "pca_daps_blockwise",
)


def write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    os.replace(temporary, path)


def select_cases(families, cases_per_family):
    cases = []
    for family in families:
        files = sorted((DATA / family).glob("*.pickle"))
        if not files:
            raise FileNotFoundError(f"no pickle cases for {family}")
        cases.extend((family, path) for path in files[:cases_per_family])
    return cases


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", required=True)
    parser.add_argument("--families", nargs="+", default=["defocus", "shake", "rotation"])
    parser.add_argument("--cases-per-family", type=int, default=1)
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=VARIANTS)
    parser.add_argument("--respacing", type=int, default=5)
    parser.add_argument("--inner-steps", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--pca-mode",
        choices=("free", "pca_only", "residual_only", "orthogonal", "orthogonal_local"),
        default="free",
    )
    parser.add_argument("--pca-checkpoint", type=Path)
    parser.add_argument("--moment-weight", type=float, default=0.05)
    args = parser.parse_args()
    if args.cases_per_family < 1:
        raise ValueError("cases_per_family must be positive")

    matrix_root = ROOT / "experiments" / "sampler_matrix" / args.stage
    matrix_root.mkdir(parents=True, exist_ok=True)
    state_path = matrix_root / "MATRIX_STATE.json"
    cases = select_cases(args.families, args.cases_per_family)
    jobs = [
        {
            "variant": variant,
            "family": family,
            "pickle": str(pickle.resolve()),
            "out": str(matrix_root / variant / family / pickle.stem),
        }
        for variant in args.variants
        for family, pickle in cases
    ]
    state = {
        "stage": args.stage,
        "started_unix": time.time(),
        "arguments": vars(args),
        "jobs": jobs,
        "status": "running",
        "current": None,
        "completed": [],
        "failed": [],
    }
    write(state_path, state)

    for index, job in enumerate(jobs):
        output = Path(job["out"])
        if (output / "COMPLETE.json").is_file():
            state["completed"].append(job)
            continue
        if output.exists():
            failure = output / "FAILURE.json"
            if failure.exists():
                raise RuntimeError(f"preserved failed output requires review: {output}")
            # An interrupted directory is kept for diagnosis; this runner uses a
            # deterministic retry suffix rather than replacing evidence.
            retry = output.with_name(output.name + "_retry")
            suffix = 2
            while retry.exists():
                retry = output.with_name(output.name + f"_retry{suffix}")
                suffix += 1
            output = retry
        output.parent.mkdir(parents=True, exist_ok=True)
        command = [
            sys.executable,
            "-u",
            str(HERE / "run_pca_daps.py"),
            "--variant",
            job["variant"],
            "--pickle",
            job["pickle"],
            "--out",
            str(output),
            "--respacing",
            str(args.respacing),
            "--inner-steps",
            str(args.inner_steps),
            "--seed",
            str(args.seed),
            "--device",
            args.device,
            "--pca-mode",
            args.pca_mode,
            "--moment-weight",
            str(args.moment_weight),
        ]
        if args.pca_checkpoint is not None:
            command.extend(["--pca-checkpoint", str(args.pca_checkpoint.resolve())])
        state["current"] = {
            "index": index,
            "total": len(jobs),
            "variant": job["variant"],
            "family": job["family"],
            "pickle": job["pickle"],
            "output": str(output),
            "started_unix": time.time(),
            "command": command,
        }
        write(state_path, state)
        log_path = output.parent / (output.name + ".log")
        with log_path.open("x", encoding="utf8") as log:
            result = subprocess.run(
                command,
                stdout=log,
                stderr=subprocess.STDOUT,
                env=dict(os.environ, CUDA_VISIBLE_DEVICES=args.device.split(":")[-1]),
            )
        if result.returncode:
            failed = dict(job)
            failed.update(returncode=result.returncode, output=str(output), log=str(log_path))
            state["failed"].append(failed)
            state["current"] = None
            state["status"] = "failed"
            state["finished_unix"] = time.time()
            write(state_path, state)
            return result.returncode
        completed = dict(job)
        completed.update(output=str(output), log=str(log_path))
        state["completed"].append(completed)
        state["current"] = None
        write(state_path, state)

    state["status"] = "complete"
    state["finished_unix"] = time.time()
    write(state_path, state)


if __name__ == "__main__":
    raise SystemExit(main())
