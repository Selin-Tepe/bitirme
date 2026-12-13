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

# D: fair DDN-vs-PINN grid at n=1000. Same options for both modes; selection on validation only.
_D = ["--n-terrestrial", "1000", "--steps", "6000", "--lr", "1e-3", "--val-every", "20",
      "--min-steps", "2000", "--patience", "50"]
STAGES["D"] = [(f"{m}_{arch}_{tag}", [*_D, "--mode", m, "--arch", arch, *extra])
               for m in ("ddn", "pinn") for arch in ("A", "C")
               for tag, extra in (("plain", []), ("wT1", ["--w-t", "1"]), ("wd1", ["--weight-decay", "1"]),
                                  ("wd10", ["--weight-decay", "10"]), ("small", ["--hidden", "32", "--layers", "3"]),
                                  ("lr1e4", ["--lr", "1e-4"]))]

# E: sparse-data comparison, best config per mode from stage D (validation), seeds 0-2.
STAGES["E"] = [(f"E_{m}_n{n}_s{s}", [*_D, "--mode", m, "--arch", "A", *extra, "--n-terrestrial", str(n), "--seed", str(s)])
               for n in (500, 1000, 2000, 4000) for s in (0, 1, 2)
               for m, extra in (("ddn", ["--w-t", "1"]), ("pinn", []))]

# F: stage E again with the T prior on the PINN too. G: w_T sweep for both modes. H: all terrestrial data.
def _job(prefix, m, n, s, wt):
    return (f"{prefix}_{m}_n{n}_s{s}_wt{wt}", [*_D, "--mode", m, "--arch", "A", "--w-t", str(wt),
                                             "--n-terrestrial", str(n), "--seed", str(s)])


STAGES["F"] = [_job("F", "pinn", n, s, 1) for n in (500, 1000, 2000, 4000) for s in (0, 1, 2)]
STAGES["G"] = [_job("G", m, 1000, 0, wt) for wt in (0.1, 0.3, 3) for m in ("ddn", "pinn")]
STAGES["H"] = [_job("H", m, 0, s, 1) for s in (0, 1, 2) for m in ("ddn", "pinn")]

# I: plateau-breaking trials at n=1000, seed 0 (validation only). Base = best per mode from stage E.
_I = {"ddn": ["--w-t", "1"], "pinn": []}
STAGES["I"] = [(f"I_{m}_{tag}", [*_D, "--mode", m, "--arch", "A", *_I[m], *extra])
               for m in ("ddn", "pinn")
               for tag, extra in (("lbfgs200", ["--lbfgs-iters", "200"]),
                                  ("adapt", ["--adaptive", "1", "--w-t", "1"]),
                                  ("adapt_lbfgs", ["--adaptive", "1", "--w-t", "1", "--lbfgs-iters", "200"]),
                                  ("wide256", ["--hidden", "256", "--layers", "4"]))]

# J: 5-seed ensemble at n=1000 (weights are saved by --tune, used by scripts/ensemble_val.py)
STAGES["J"] = [(f"J_{m}_n1000_s{s}", [*_D, "--mode", m, "--arch", "A", *_I[m], "--n-terrestrial", "1000", "--seed", str(s)])
               for m in ("ddn", "pinn") for s in range(5)]

# K: local feature inputs (1 terrain, 2 local gravity mean, 3 both), n=1000 and all terrestrial data, seeds 0-2
STAGES["K"] = [(f"K_{m}_n{n}_lf{lf}_s{s}", [*_D, "--mode", m, "--arch", "A", *_I[m], "--n-terrestrial", str(n),
                                          "--seed", str(s), "--local-feat", str(lf)])
               for n in (1000, 0) for lf in (1, 2, 3) for m in ("ddn", "pinn") for s in range(3)]

# K1: reduced K (CPU-friendly): n=1000, terrain (1) and both (3)
STAGES["K1"] = [j for j in STAGES["K"] if "_n1000_" in j[0] and ("_lf1_" in j[0] or "_lf3_" in j[0])]

# FINAL: the one-time GSVS17 evaluation (no --tune). Configs fixed beforehand from VALIDATION only:
# terrain features (lf1), DDN with w_T=1, PINN without prior, all terrestrial data, seeds 0-2.
STAGES["FINAL"] = [(f"FINAL_{m}_lf1_s{s}", [*_D, "--mode", m, "--arch", "A", *_I[m], "--n-terrestrial", "0",
                                          "--seed", str(s), "--local-feat", "1"])
                   for m in ("ddn", "pinn") for s in range(3)]

# FINAL_PRIOR: post-hoc (decided AFTER the FINAL GSVS17 scores were seen): FINAL PINN with the same T prior as the DDN.
STAGES["FINAL_PRIOR"] = [(f"FINALprior_pinn_lf1_s{s}", [*_D, "--mode", "pinn", "--arch", "A", "--w-t", "1",
                          "--n-terrestrial", "0", "--seed", str(s), "--local-feat", "1"]) for s in range(3)]


# L: corrected data (v3 = station-local RTM correction, rho 2200), with/without fitted terrestrial bias and terrain
# features; PINN and DDN get the same T prior. Validation only.
_V3 = ["--processed", str(ROOT / "data" / "processed" / "v3")]
_L = [*_D, "--arch", "A", "--w-t", "1", "--n-terrestrial", "0", *_V3]
STAGES["L"] = [(f"L_{m}_lf{lf}_b{b}_s0", [*_L, "--mode", m, "--seed", "0", "--local-feat", str(lf), "--fit-bias", str(b)])
               for m in ("ddn", "pinn") for lf in (0, 1) for b in (0, 1)]


# FINAL_V3: scored on GSVS17. Setting chosen from stage L (validation): terrain features + fitted bias, both modes.
STAGES["FINAL_V3"] = [(f"FINALv3_{m}_s{s}", [*_L, "--mode", m, "--seed", str(s), "--local-feat", "1", "--fit-bias", "1"])
                      for m in ("ddn", "pinn") for s in range(3)]


# N: reference only to degree 1080, so the gravity data carry real signal. Validation only, 0.5 deg blocks.
_N = [*_L, "--processed", str(ROOT / "data" / "processed" / "n1080"), "--block-deg", "0.5",
      "--local-feat", "1", "--fit-bias", "1", "--seed", "0"]
STAGES["N"] = [(f"N_{m}_{tag}", [*_N, "--mode", m, *extra])
               for m in ("ddn", "pinn")
               for tag, extra in (("A", ["--arch", "A"]), ("C05", ["--arch", "C", "--sigma", "0.5"]),
                                  ("C1", ["--arch", "C", "--sigma", "1"]), ("C2", ["--arch", "C", "--sigma", "2"]))]


# FINAL_N: scored on GSVS17. Stage N validation picked the plain MLP (A) for both modes.
STAGES["FINAL_N"] = [(f"FINALn1080_{m}_s{s}", [*_N, "--mode", m, "--arch", "A", "--seed", str(s)])
                     for m in ("ddn", "pinn") for s in range(3)]


# FINAL_V4 / FINAL_N2: same settings as FINAL_V3 / FINAL_N (chosen on validation), data with the corrected
# terrestrial station height.
STAGES["FINAL_V4"] = [(n.replace("v3", "v4"), [*a, "--processed", str(ROOT / "data" / "processed" / "v4")])
                      for n, a in STAGES["FINAL_V3"]]
STAGES["FINAL_N2"] = [(n.replace("n1080", "n1080v2"), [*a, "--processed", str(ROOT / "data" / "processed" / "n1080v2")])
                      for n, a in STAGES["FINAL_N"]]


# FINAL_P: degree-1080 data, setting chosen on the pseudo-truth of scripts/tune_pseudo.py (set 3/4): Fourier scale 4,
# airborne weight 10, weak T prior, fixed 3000 steps. PINN and DDN differ ONLY in the Laplace weight.
_P = ["--arch", "C", "--sigma", "4", "--w-d", "10", "--w-t", "0.01", "--fit-bias", "1", "--local-feat", "0",
      "--block-deg", "0.5", "--n-terrestrial", "0", "--steps", "3000", "--lr", "1e-3", "--val-every", "3000",
      "--min-steps", "3000", "--w-l", "100", "--processed", str(ROOT / "data" / "processed" / "n1080v2")]
STAGES["FINAL_P"] = [(f"FINALp_{m}_s{s}", [*_P, "--mode", m, "--seed", str(s)])
                     for m in ("pinn", "ddn") for s in range(3)]


# FINAL_S: one terrestrial offset per large gravity survey (fit_bias=2). 1080: setting of tune_pseudo set 5 (PINN C4, w_L=10,
# best pseudo-truth and validation); DDN identical with w_L=0. 2190: the FINAL_V4 setting with fit_bias=2.
_S = [*_P[:_P.index("--w-l")], "--w-l", "10", "--processed", str(ROOT / "data" / "processed" / "n1080v2")]
_S[_S.index("--fit-bias") + 1] = "2"
STAGES["FINAL_S1080"] = [(f"FINALs1080_{m}_s{s}", [*_S, "--mode", m, "--seed", str(s)]) for m in ("pinn", "ddn") for s in range(3)]
STAGES["FINAL_S2190"] = [(n.replace("FINALv4", "FINALs2190"), [*[("2" if (i > 0 and a[i - 1] == "--fit-bias") else v) for i, v in enumerate(a)]])
                         for n, a in STAGES["FINAL_V4"]]


# FINAL_A: FINAL_S1080 refit on ALL gravity data (no hold-out blocks), same fixed settings. Deviation from the block hold-out
# rule, documented: the harmonic solution it is compared with also uses all data after its settings were chosen by CV.
STAGES["FINAL_A1080"] = [(n.replace("FINALs1080", "FINALa1080"), [*a, "--all-data"]) for n, a in STAGES["FINAL_S1080"]]

# FINAL_E: FINAL_S2190 settings unchanged, reference model EIGEN-6C4 (data/processed/e6c4) instead of xGEOID17RefB
STAGES["FINAL_E"] = [(n.replace("FINALs2190", "FINALe6c4"), [str(v).replace(str(Path("v4")), "e6c4") if str(v).endswith(str(Path("processed") / "v4")) else v for v in a])
                     for n, a in STAGES["FINAL_S2190"]]

# FINAL_E1080 / FINAL_EA1080: the 1080 settings (FINAL_S1080, FINAL_A1080) unchanged, EIGEN-6C4 to degree 1080 (data/processed/e1080)
for _src, _dst in (("FINAL_S1080", "FINAL_E1080"), ("FINAL_A1080", "FINAL_EA1080")):
    STAGES[_dst] = [(n.replace("FINALs1080", "FINALe1080").replace("FINALa1080", "FINALea1080"),
                     [str(v).replace("n1080v2", "e1080") if str(v).endswith("n1080v2") else v for v in a]) for n, a in STAGES[_src]]

# FINAL_EA: FINAL_E refit on ALL gravity data (no hold-out blocks, fixed steps = the early-stopping steps' order of magnitude)
STAGES["FINAL_EA"] = [(n.replace("FINALe6c4", "FINALea6c4"), [*a, "--all-data", "--val-every", "3000", "--min-steps", "3000", "--steps", "3000"])
                      for n, a in STAGES["FINAL_E"]]


# ---- Bitirme 2 final matrix (run on Kaggle; docs/kaggle_rehberi.md) ------------------------------------------------
# Settings are FINAL_E's (fixed beforehand, validation-only, EIGEN-6C4). Nothing below is tuned on GSVS17; every run
# is a GSVS17 look and must be added to docs/gsvs17_bakis_kaydi.md. Later arguments override earlier ones (argparse).
_FE = {m: dict(STAGES["FINAL_E"])[f"FINALe6c4_{m}_s0"] if f"FINALe6c4_{m}_s0" in dict(STAGES["FINAL_E"]) else None
       for m in ("pinn", "ddn")}


def _fe(mode, n, seed, *extra):
    base = [a for a in _FE[mode]]
    return [*base, "--n-terrestrial", str(n), "--seed", str(seed), *extra]


# FINAL_SPARSE: sparse-data curve, hold-out + early stopping (as FINAL_E), 4 sizes x 5 seeds x PINN/DDN = 40 runs.
# The same seed gives PINN and DDN the identical terrestrial subset (splits.subsample_terrestrial); airborne is kept whole.
STAGES["FINAL_SPARSE"] = [(f"FINALsp_{m}_n{n}_s{s}", _fe(m, n, s))
                          for n in (500, 1000, 2000, 4000) for s in range(5) for m in ("pinn", "ddn")]

# FINAL_WL: Laplace-weight ablation at n=1000, seeds 0-2. w_L=0 is the DDN and w_L=1000 the PINN of FINAL_SPARSE.
# Reported as an ablation only, NOT used to choose a setting.
STAGES["FINAL_WL"] = [(f"FINALwl_pinn_wl{w:g}_n1000_s{s}", _fe("pinn", 1000, s, "--w-l", str(w)))
                      for w in (10, 100, 10000) for s in range(3)]

# FINAL_EA_SEEDS: seeds 3-9 of FINAL_EA (all gravity data, fixed 3000 steps) -> 10 seeds for the headline PINN vs DDN test.
STAGES["FINAL_EA_SEEDS"] = [(f"FINALea6c4_{m}_s{s}", [*_fe(m, 0, s), "--all-data", "--val-every", "3000",
                                                       "--min-steps", "3000", "--steps", "3000"])
                            for s in range(3, 10) for m in ("pinn", "ddn")]


# FINAL_BLOCK: spatial leave-out (extensibility): ALL gravity data inside a 1-degree longitude band is removed before
# training; GSVS17 stations inside vs outside the band are scored separately. Bands cover the line (lon 252.1-255.2).
STAGES["FINAL_BLOCK"] = [(f"FINALblk{lo:g}_{m}_s{s}", _fe(m, 0, s, "--exclude-lon", str(lo), str(hi)))
                         for lo, hi in ((252.0, 253.0), (253.0, 254.0), (254.0, 255.3)) for s in range(3) for m in ("pinn", "ddn")]

# FINAL_SYN: Direction-2 pilot, label densification (as in Jiang et al. 2026). Reference only to degree 1080 (e1080); synthetic
# disturbance labels = EIGEN-6C4 (1081-2190) on a jittered grid are added by scripts/make_synth_labels.py (data/processed/e1080_synXX).
# Settings are FINAL_EA1080's, unchanged. Compare with FINAL_EA1080 (no labels: PINN 4.97, DDN 7.55, harmonic 2.81, 1080+RTM base).
def _syn(args, tag):
    return [str(v).replace("e1080", f"e1080_syn{tag}") if str(v).endswith("e1080") else v for v in args]


STAGES["FINAL_SYN"] = [(n.replace("FINALea1080", f"FINALsyn{sp}"), _syn(a, sp))
                       for sp in (10, 5, 3) for n, a in STAGES["FINAL_EA1080"]]


# ---- Direction 3: GPS/levelling zeta rows in training (scripts/make_gpsbm_obs.py -> <processed>/gpsbm_obs.parquet) ----------
# Pre-registered: w_z = 1, sigma_z = 3 cm, marks within 5 km of a GSVS17 station removed (positions only). Sensitivity runs are
# reported as sensitivity, never used to pick the setting. PINN and DDN get the same rows.
_GPS = ["--gpsbm", "--w-z", "1", "--sigma-z", "0.03"]
STAGES["FINAL_GPS"] = [(f"FINALgps_{m}_s{s}", _fe(m, 0, s, *_GPS)) for s in range(5) for m in ("pinn", "ddn")]
STAGES["FINAL_GPS_A"] = [(f"FINALgpsa_{m}_s{s}", [*_fe(m, 0, s, *_GPS), "--all-data", "--val-every", "3000", "--min-steps", "3000", "--steps", "3000"])
                         for s in range(5) for m in ("pinn", "ddn")]
STAGES["FINAL_GPS_SENS"] = [(f"FINALgpssens_pinn_sz{sz}_s{s}", _fe("pinn", 0, s, "--gpsbm", "--w-z", "1", "--sigma-z", sz))
                            for sz in ("0.015", "0.06") for s in range(3)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=sorted(STAGES))
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    env = {**os.environ, "OMP_NUM_THREADS": str(max(1, 6 // a.workers)), "PYTHONIOENCODING": "utf-8"}

    def run(job):
        tag, extra = job
        common = [c for c in COMMON if c != "--tune"] if a.stage.startswith("FINAL") else COMMON
        cmd = [sys.executable, str(ROOT / "scripts" / "train.py"), *common, *extra, "--tag", tag, *(["--device", a.device] if a.device else [])]
        print(" ".join(cmd), flush=True)
        if a.dry_run:
            return
        out = subprocess.run(cmd, env=env, capture_output=True, text=True)
        line = [l for l in out.stdout.splitlines() if "[tune" in l or "GSVS17 zeta STD" in l or "FAILED" in l or "skipping" in l]
        print(f"[{tag}] " + (line[-1] if line else f"no result line; stderr tail: {out.stderr[-300:]}"), flush=True)

    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(run, STAGES[a.stage]))


if __name__ == "__main__":
    main()
