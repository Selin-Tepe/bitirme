"""Why does the network recover less than the harmonic point-mass solution? A controlled test with a KNOWN answer.

Truth = the degree 1081-2190 part of the reference model, (T_2190 - T_1080) / gamma. Synthetic gravity of that field is
generated at exactly the real observation positions (cell-averaged, same block split), optionally with noise, and every
method is trained on the same training blocks and judged against the truth at the GSVS17 station POSITIONS (no GSVS17
observation is used) and on the 0.15 degree grid of scripts/tune_pseudo.py.

    python scripts/diagnose_pinn.py --noise 0 --device cuda
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from pinngeoid import conventions as C, rbf                                          # noqa: E402
from pinngeoid.io.dem import TerrainCeiling                                          # noqa: E402
from pinngeoid.io.gsvs import read_gsvs17                                            # noqa: E402
from pinngeoid.pipeline import load_region, load_yaml, pick_device, region_geometry   # noqa: E402
from pinngeoid.residuals import RefbField                                            # noqa: E402
from pinngeoid.splits import cell_average, spatial_block_split                       # noqa: E402
import rbf_solve as S                                                                # noqa: E402

PROC = ROOT / "data" / "processed" / "n1080v2"
FULL = ROOT / "data" / "processed" / "v4"
FREE = dict(w_d=10.0, w_T=0.01, val_every=3000, min_steps=3000, steps=3000, local_feat=0)

CONFIGS = [  # name, cfg overrides (train.py defaults: lr 1e-3, 128x4 tanh)
    ("DDN_A", dict(w_L=0.0, w_T=1.0, local_feat=0, steps=3000, val_every=3000, min_steps=3000)),
    ("DDN_C4", dict(FREE, w_L=0.0, fourier_sigma=4.0)),
    ("PINN_C4_wl10", dict(FREE, w_L=10.0, fourier_sigma=4.0)),
    ("PINN_C4_wl100", dict(FREE, w_L=100.0, fourier_sigma=4.0)),
    ("PINN_C4_wl10_long", dict(FREE, w_L=10.0, fourier_sigma=4.0, steps=12000, val_every=12000, min_steps=12000)),
    ("PINN_C4_wl10_wide", dict(FREE, w_L=10.0, fourier_sigma=4.0, hidden=256, layers=5, fourier_features=128)),
    ("PINN_C8_wl10", dict(FREE, w_L=10.0, fourier_sigma=8.0, fourier_features=128)),
]

BIG = dict(FREE, batch=16384, steps=6000, val_every=6000, min_steps=6000)
CAPACITY = [  # noise-free, all data: can ANY network setting reach the harmonic solution's ~1-2 cm?
    ("PINN_C16_b16k", dict(BIG, w_L=10.0, fourier_sigma=16.0, fourier_features=128)),
    ("PINN_C32_b16k", dict(BIG, w_L=10.0, fourier_sigma=32.0, fourier_features=128)),
    ("PINN_C16_wide_b16k", dict(BIG, w_L=10.0, fourier_sigma=16.0, fourier_features=256, hidden=256)),
    ("PINN_C16_wl1_b16k", dict(BIG, w_L=1.0, fourier_sigma=16.0, fourier_features=128)),
    ("DDN_C16_b16k", dict(BIG, w_L=0.0, fourier_sigma=16.0, fourier_features=128)),
]

OPT = [  # optimiser variants of the best soft-constraint setting (noise-free, all data)
    ("PINN_C4_wl10_lbfgs", dict(FREE, w_L=10.0, fourier_sigma=4.0, lbfgs_iters=600)),
    ("PINN_C4_wl3", dict(FREE, w_L=3.0, fourier_sigma=4.0)),
    ("PINN_C4_wl10_lr3e3", dict(FREE, w_L=10.0, fourier_sigma=4.0, lr=3e-3, lr_final=1e-5)),
    ("PINN_C4_wl10_wT1", dict(FREE, w_L=10.0, fourier_sigma=4.0, w_T=1.0)),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--noise", type=float, default=0.0, help="white noise std on cell means, mGal (terrestrial; airborne = half)")
    ap.add_argument("--all", action="store_true", help="train on ALL cells (no hold-out blocks); validation = a copy of the training set")
    ap.add_argument("--device", default=None)
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--set", default="base", choices=["base", "capacity", "opt"])
    ap.add_argument("--no-rbf", action="store_true")
    a = ap.parse_args()
    device = pick_device(a.device)
    from pinngeoid.predictors import NetPredictor
    from pinngeoid.train import build_model, train

    obs = pd.read_parquet(PROC / "observations.parquet")
    obs = obs[~obs["outlier"]].reset_index(drop=True)
    rc = load_region("colorado")
    tr, va = spatial_block_split(obs, 0.5, rc["split"]["val_frac"], rc["split"]["seed"])
    tr, va = cell_average(tr, 0.05), cell_average(va, 0.05)
    if a.all:
        tr = cell_average(obs, 0.05); va = tr
    full, low = RefbField.load(FULL / "refb_levels.npz"), RefbField.load(PROC / "refb_levels.npz")
    rng = np.random.default_rng(0)

    def synth(d):
        lat, lon, h = (d[k].to_numpy() for k in ("lat", "lon", "h_ell"))
        x = rbf.ecef(lat, lon, h); r = np.linalg.norm(x, axis=1)
        T1, d1 = full.eval(lat, lon, h); T0, d0 = low.eval(lat, lon, h)
        terr = (d["kind"] == "terrestrial").to_numpy()
        y = -(d1 - d0) - terr * 2.0 * (T1 - T0) / r
        y = y + 1e-5 * a.noise * rng.standard_normal(len(y)) * np.where(terr, 1.0, 0.5)
        return d.assign(res=y)
    tr = synth(tr); va = tr if a.all else synth(va)

    g = read_gsvs17(ROOT / "data" / "raw" / "GSVS17_FieldData.xlsx")           # positions only
    pts = pd.DataFrame(dict(lat=g["lat"].to_numpy(float), lon=g["lon"].to_numpy(float), h=g["h_ell"].to_numpy(float)))
    grid = pd.read_parquet(ROOT / "outputs" / "pseudo_grid.parquet")[["lat", "lon", "h"]]
    sets = {"line": pts, "grid": grid}
    truth = {k: (full.eval(v.lat, v.lon, v.h)[0] - low.eval(v.lat, v.lon, v.h)[0]) / C.normal_gravity_at_height(v.lat.to_numpy(), v.h.to_numpy())
             for k, v in sets.items()}
    print(f"noise {a.noise} mGal | signal std (cm): line {100 * truth['line'].std():.2f}, grid {100 * truth['grid'].std():.2f} | "
          f"train {len(tr)} val {len(va)} cells", flush=True)
    rows = []

    def report(name, pred, extra=""):
        e = {k: 100 * np.std(pred[k] - truth[k]) for k in sets}
        rows.append(dict(name=name, noise=a.noise, err_line=e["line"], err_grid=e["grid"]))
        print(f"{name:20s} error vs truth: line {e['line']:5.2f} cm, grid {e['grid']:5.2f} cm {extra}", flush=True)
        pd.DataFrame(rows).to_csv(ROOT / "outputs" / f"diagnose_pinn_noise{a.noise:g}{'_all' if a.all else ''}_{a.set}.csv", index=False)

    # classical harmonic solution on the same training cells
    x = rbf.ecef(tr["lat"].to_numpy(), tr["lon"].to_numpy(), tr["h_ell"].to_numpy())
    terr = (tr["kind"] == "terrestrial").to_numpy(); y = tr["res"].to_numpy()
    for depth_km in (() if a.no_rbf else (5.0, 10.0)):
        depth = depth_km * 1000.0
        src = rbf.source_grid((35.0, 40.0), (250.0, 258.0), 0.1, 0.3, depth, S.surface_fn(PROC))
        blk = S.normal_blocks(x, terr, y, np.zeros(len(y), int), src, depth ** 2)
        for lam in (1e-3, 1e-2, 1e-1):
            n = blk[(0, True)][0] + 10.0 * blk[(0, False)][0]; b = blk[(0, True)][1] + 10.0 * blk[(0, False)][1]
            c = S.solve_normal(n, b, lam * np.trace(n[:-1, :-1]) / len(src))
            pred = {k: rbf.potential_matrix(rbf.ecef(v.lat.to_numpy(), v.lon.to_numpy(), v.h.to_numpy()), src) @ (c[:-1] * depth ** 2)
                    / C.normal_gravity_at_height(v.lat.to_numpy(), v.h.to_numpy()) for k, v in sets.items()}
            report(f"RBF_d{depth_km:g}_lam{lam:g}", pred)
    z = np.load(PROC / "dem_ceiling.npz")
    region = dict(**region_geometry(rc), lat=tuple(rc["lat"]), lon=tuple(rc["lon"]),
                  h_lo=TerrainCeiling(z["lat"], z["lon"], z["z"]), h_hi=rc["collocation"]["h_hi"],
                  dem=dict(lat=z["lat"], lon=z["lon"], z=z["z"]))
    for name, extra in {"capacity": CAPACITY, "opt": OPT}.get(a.set, CONFIGS):
        if a.only and name not in a.only:
            continue
        cfg = {**load_yaml(ROOT / "configs" / "exp" / "base.yaml"), "lr": 1e-3, "fit_bias": 0, "seed": 0, **extra}
        t0 = time.time()
        res, _ = train(tr, va, region, cfg, device=device)
        net = NetPredictor(build_model(res, region, device), region["centre"], None, name=name, device=device)
        pred = {k: net.zeta(v.lat.to_numpy(), v.lon.to_numpy(), v.h.to_numpy()) for k, v in sets.items()}
        report(name, pred, f"| train misfit {res.train_misfit:.3f} val {res.val_misfit:.3f} | {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
