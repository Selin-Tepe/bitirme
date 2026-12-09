"""Tune the network on the degree-1080 data against a pseudo-truth that does NOT involve GSVS17.

Why: block hold-out of gravity barely reacts to the geoid quality (a harmonic solution that improves the geoid from
5.8 to 3.2 cm changes the gravity validation misfit by only ~5 %). Pseudo-truth: the full degree-2190 reference
model plus its RTM on a regular grid inside the data area. It is not independent of the gravity data (the reference
was built from related data) and this must be stated; GSVS17 heights and positions are not used here.

    python scripts/tune_pseudo.py --set 1 [--device cuda]
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pinngeoid import conventions as C                                              # noqa: E402
from pinngeoid.io.dem import TerrainCeiling                                         # noqa: E402
from pinngeoid.pipeline import load_region, load_yaml, pick_device, region_geometry  # noqa: E402
from pinngeoid.residuals import RefbField                                           # noqa: E402
from pinngeoid.rtm import RtmConfig, RtmModel                                       # noqa: E402
from pinngeoid.splits import cell_average, spatial_block_split                      # noqa: E402

PROC = ROOT / "data" / "processed" / "n1080v2"
FULL = ROOT / "data" / "processed" / "v4"
GRID_FILE = ROOT / "outputs" / "pseudo_grid.parquet"


def pseudo_grid():
    """Points on the ground, 36-39N 251-257E: target = zeta(2190 + RTM 7.5') - zeta(1080 + RTM 10')."""
    if GRID_FILE.exists():
        return pd.read_parquet(GRID_FILE)
    la, lo = np.meshgrid(np.arange(36.05, 39.0, 0.15), np.arange(251.05, 257.0, 0.15), indexing="ij")
    la, lo = la.ravel(), lo.ravel()
    dem = ROOT / "data" / "raw" / "Colorado_dem.grd"
    m7 = RtmModel.from_dem(dem, RtmConfig(rho=2400.0, ref_window_arcmin=7.5))
    m10 = RtmModel.from_dem(dem, RtmConfig(rho=2400.0, ref_window_arcmin=10.0))
    H = m7.station_height(la, lo, np.zeros_like(la))
    h = H - 18.0
    full, low = RefbField.load(FULL / "refb_levels.npz"), RefbField.load(PROC / "refb_levels.npz")
    gam = C.normal_gravity_at_height(la, h)
    r7, r10 = m7.zeta(la, lo, H, height="orthometric"), m10.zeta(la, lo, H, height="orthometric")
    g = pd.DataFrame(dict(lat=la, lon=lo, h=h, target=(full.eval(la, lo, h)[0] - low.eval(la, lo, h)[0]) / gam + r7 - r10))
    GRID_FILE.parent.mkdir(exist_ok=True)
    g.to_parquet(GRID_FILE, index=False)
    return g


BASE = dict(w_L=0.0, w_T=1.0, w_d=1.0, local_feat=1, fit_bias=1, lr=1e-3, steps=6000, val_every=20,
            min_steps=2000, patience=50)
FREE = dict(w_d=10.0, w_T=0.01, val_every=6000, min_steps=6000)          # airborne weighted, no early stop
SETS = {
    "1": [("A_current", {}),
          ("A_wd10", dict(w_d=10.0)),
          ("A_wd10_wT001", dict(w_d=10.0, w_T=0.01)),
          ("A_free", FREE),
          ("C1_free", {**FREE, "fourier_sigma": 1.0}),
          ("C2_free", {**FREE, "fourier_sigma": 2.0}),
          ("C4_free", {**FREE, "fourier_sigma": 4.0}),
          ("C2_free_nofeat", {**FREE, "fourier_sigma": 2.0, "local_feat": 0})],
    # set 1: free DDN runs fit the data but are wild away from them. Set 2: stop by a fixed step count / decay.
    "2": [(f"{tag}_{n}", {**FREE, **extra, "steps": n, "val_every": n, "min_steps": n})
          for tag, extra in (("A", {}), ("C4", {"fourier_sigma": 4.0, "local_feat": 0}),
                             ("C8", {"fourier_sigma": 8.0, "local_feat": 0}))
          for n in (500, 1500)]
         + [(f"C4_wdecay{w:g}", {**FREE, "fourier_sigma": 4.0, "local_feat": 0, "weight_decay": w}) for w in (1.0, 10.0)],
    # set 3: PINN, the Laplace condition as the regulariser (no early stop)
    "3": [(f"PINN_{tag}_wl{wl:g}", {**FREE, **extra, "w_L": wl, "steps": 3000, "val_every": 3000, "min_steps": 3000})
          for tag, extra, wl in (("A", {}, 1e3), ("C2", {"fourier_sigma": 2.0, "local_feat": 0}, 1e3),
                                 ("C4", {"fourier_sigma": 4.0, "local_feat": 0}, 1e2),
                                 ("C4", {"fourier_sigma": 4.0, "local_feat": 0}, 1e3),
                                 ("C4", {"fourier_sigma": 4.0, "local_feat": 0}, 1e4))],
    # set 4: set 3 improved with larger Fourier scale and smaller Laplace weight -> extend both directions
    "4": [(f"PINN_C{s:g}_wl{wl:g}", {**FREE, "fourier_sigma": s, "local_feat": 0, "w_L": wl, "steps": 3000,
                                     "val_every": 3000, "min_steps": 3000})
          for s in (4.0, 8.0, 16.0) for wl in (1.0, 10.0, 100.0) if not (s == 4.0 and wl == 100.0)],
    # set 5: one terrestrial offset per large gravity survey (fit_bias=2)
    "5": [("DDN_A_s2", dict(fit_bias=2)),
          ("PINN_A_s2", dict(fit_bias=2, w_L=1000.0, steps=3000)),
          ("DDN_C4_s2", {**FREE, "fourier_sigma": 4.0, "local_feat": 0, "fit_bias": 2, "steps": 3000, "val_every": 3000, "min_steps": 3000}),
          ("PINN_C4_wl100_s2", {**FREE, "fourier_sigma": 4.0, "local_feat": 0, "fit_bias": 2, "w_L": 100.0, "steps": 3000, "val_every": 3000, "min_steps": 3000}),
          ("PINN_C4_wl10_s2", {**FREE, "fourier_sigma": 4.0, "local_feat": 0, "fit_bias": 2, "w_L": 10.0, "steps": 3000, "val_every": 3000, "min_steps": 3000})],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True)
    ap.add_argument("--device", default=None)
    ap.add_argument("--only", nargs="*", default=None)
    a = ap.parse_args()
    device = pick_device(a.device)
    from pinngeoid.predictors import NetPredictor
    from pinngeoid.train import build_model, train

    grid = pseudo_grid()
    print(f"pseudo grid: {len(grid)} points, error of doing nothing {100 * grid.target.std():.2f} cm")
    rc = load_region("colorado")
    obs = pd.read_parquet(PROC / "observations.parquet")
    obs = obs[~obs["outlier"]].reset_index(drop=True)
    tr, va = spatial_block_split(obs, 0.5, rc["split"]["val_frac"], rc["split"]["seed"])
    tr, va = cell_average(tr, 0.05), cell_average(va, 0.05)
    z = np.load(PROC / "dem_ceiling.npz")
    region = dict(**region_geometry(rc), lat=tuple(rc["lat"]), lon=tuple(rc["lon"]),
                  h_lo=TerrainCeiling(z["lat"], z["lon"], z["z"]), h_hi=rc["collocation"]["h_hi"],
                  dem=dict(lat=z["lat"], lon=z["lon"], z=z["z"]))
    field = RefbField.load(PROC / "refb_levels.npz")
    rows = []
    for name, extra in SETS[a.set]:
        if a.only and name not in a.only:
            continue
        cfg = {**load_yaml(ROOT / "configs" / "exp" / "base.yaml"), **BASE, **extra, "seed": 0}
        t0 = time.time()
        res, _ = train(tr, va, region, cfg, device=device)
        pred = NetPredictor(build_model(res, region, device), region["centre"], field, name=name, device=device,
                            rtm_zeta=lambda la, lo, h: np.zeros_like(la))
        t_net = pred.zeta(grid.lat.to_numpy(), grid.lon.to_numpy(), grid.h.to_numpy()) \
            - field.eval(grid.lat, grid.lon, grid.h)[0] / C.normal_gravity_at_height(grid.lat.to_numpy(), grid.h.to_numpy())
        err = 100 * np.std(t_net - grid.target.to_numpy())
        rows.append(dict(name=name, pseudo_err_cm=err, train_misfit=res.train_misfit, val_misfit=res.val_misfit,
                         best_step=res.best_step, seconds=time.time() - t0))
        print(f"{name:20s} pseudo error {err:5.2f} cm | train {res.train_misfit:.3f} val {res.val_misfit:.3f} "
              f"| step {res.best_step} | {time.time() - t0:.0f} s", flush=True)
        pd.DataFrame(rows).to_csv(ROOT / "outputs" / f"tune_pseudo_{a.set}.csv", index=False)


if __name__ == "__main__":
    main()
