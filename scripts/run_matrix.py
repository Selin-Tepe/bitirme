"""Run the experiment matrix sequentially (one GPU). Finished runs are skipped by train.py.

    python scripts/run_matrix.py --family arch      # PINN/DDN, architectures A and C, all data, seed 0
    python scripts/run_matrix.py --family sparse   # 500/1000/2000/4000 x 3 seeds x PINN/DDN
    python scripts/run_matrix.py --family sparse --dry-run
"""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def jobs(family, arch, sigma):
    if family == "arch":
        for a, s in (("A", None), ("C", sigma)):
            for mode in ("pinn", "ddn"):
                yield dict(mode=mode, arch=a, n=0, seed=0, sigma=s)
    elif family == "sparse":
        for n in (500, 1000, 2000, 4000):
            for seed in (0, 1, 2):
                for mode in ("pinn", "ddn"):
                    yield dict(mode=mode, arch=arch, n=n, seed=seed, sigma=sigma)
    else:
        raise ValueError(family)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", choices=["arch", "sparse"], required=True)
    ap.add_argument("--arch", choices=["A", "C"], default="C")
    ap.add_argument("--sigma", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=3e-4, help="chosen on validation misfit, not GSVS17")
    ap.add_argument("--w-l", type=float, default=1000.0, help="PINN Laplace weight, chosen on validation misfit")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    todo = list(jobs(a.family, a.arch, a.sigma))
    print(f"{len(todo)} runs")
    for j in todo:
        cmd = [sys.executable, str(ROOT / "scripts" / "train.py"), "--mode", j["mode"], "--arch", j["arch"],
               "--n-terrestrial", str(j["n"]), "--seed", str(j["seed"])]
        if j["sigma"] is not None and j["arch"] == "C":
            cmd += ["--sigma", str(j["sigma"])]
        cmd += ["--lr", str(a.lr)]
        if j["mode"] == "pinn":
            cmd += ["--w-l", str(a.w_l)]
        if a.steps:
            cmd += ["--steps", str(a.steps)]
        print(" ".join(cmd))
        if not a.dry_run:
            subprocess.run(cmd, check=False)      # a failed run is recorded; the queue continues


if __name__ == "__main__":
    main()
