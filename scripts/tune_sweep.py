"""Validation-only tuning sweep (GSVS17 is never read: every run uses `train.py --tune`).

    python scripts/tune_sweep.py --stage A [--workers 2] [--dry-run]

Each job = extra CLI arguments for scripts/train.py. Results append to outputs/tune/results.parquet;
compare runs by `val_gain` = 1 - val_misfit / val_misfit(T=0 baseline) within the SAME block size.
"""
import argparse
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COMMON = ["--mode", "pinn", "--n-terrestrial", "0", "--seed", "0", "--steps", "3000", "--lr", "3e-4",
          "--w-l", "1000", "--block-deg", "1.5", "--tune"]

STAGES = {
    # A: baseline on the honest 1.5 deg blocks, then airborne weight, Fourier scale, output scale, plain MLP
    "A": [("base", ["--arch", "C", "--sigma", "2"]),
          ("wd4", ["--arch", "C", "--sigma", "2", "--w-d", "4"]),
          ("wd10", ["--arch", "C", "--sigma", "2", "--w-d", "10"]),
          ("sig1", ["--arch", "C", "--sigma", "1"]),
          ("sig4", ["--arch", "C", "--sigma", "4"]),
          ("so1", ["--arch", "C", "--sigma", "2", "--sigma-out", "1"]),
          ("archA", ["--arch", "A"])],
    # B: stage A showed the smooth plain MLP (A) and low Fourier scale win on validation -> longer runs,
    # Laplace weight, airborne weight, lower sigma. Later arguments override COMMON (argparse: last wins).
    "B": [("A_long", ["--arch", "A", "--steps", "6000"]),
          ("A_wl100", ["--arch", "A", "--steps", "6000", "--w-l", "100"]),
          ("A_wl10000", ["--arch", "A", "--steps", "6000", "--w-l", "10000"]),
          ("A_wd4", ["--arch", "A", "--steps", "6000", "--w-d", "4"]),
          ("A_lr1e3", ["--arch", "A", "--steps", "6000", "--lr", "1e-3"]),
          ("C_sig05", ["--arch", "C", "--sigma", "0.5", "--steps", "6000"]),
          ("C_sig025", ["--arch", "C", "--sigma", "0.25", "--steps", "6000"])],
    # C: stage B best (A, lr 1e-3) was still improving at step 6000 -> longer / higher lr; DDN for honesty
    "C": [("A_lr1e3_12k", ["--arch", "A", "--steps", "12000", "--lr", "1e-3"]),
          ("A_lr3e3_6k", ["--arch", "A", "--steps", "6000", "--lr", "3e-3"]),
          ("A_lr3e3_12k", ["--arch", "A", "--steps", "12000", "--lr", "3e-3"]),
          ("A_lr1e3_wl1", ["--arch", "A", "--steps", "6000", "--lr", "1e-3", "--w-l", "1"])],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=sorted(STAGES))
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    env = {**os.environ, "OMP_NUM_THREADS": str(max(1, 6 // a.workers)), "PYTHONIOENCODING": "utf-8"}

    def run(job):
        tag, extra = job
        cmd = [sys.executable, str(ROOT / "scripts" / "train.py"), *COMMON, *extra, "--tag", tag]
        print(" ".join(cmd), flush=True)
        if a.dry_run:
            return
        out = subprocess.run(cmd, env=env, capture_output=True, text=True)
        line = [l for l in out.stdout.splitlines() if "[tune" in l or "FAILED" in l or "skipping" in l]
        print(f"[{tag}] " + (line[-1] if line else f"no result line; stderr tail: {out.stderr[-300:]}"), flush=True)

    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(run, STAGES[a.stage]))


if __name__ == "__main__":
    main()
