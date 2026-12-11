"""Hybrid: harmonic point-mass solution (per-survey offsets) + a PINN for what it leaves unexplained.

    T = T_rbf + T_net      (both harmonic above the terrain: the net is trained with the Laplace loss)

Stage 1 fits the RBF on all gravity cells with a deliberately STRONG regularisation. Stage 2 trains the network on the
remaining residual gravity (survey offsets already removed), fixed steps, all data (same refit protocol as the RBF).
`--eval pseudo` judges against the pseudo-truth (no GSVS17 observations); `--eval gsvs17` scores once and appends to results.

    python scripts/hybrid.py --eval pseudo --depth 8 --w-air 3 --lam 0.3 --net-set A
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from pinngeoid import conventions as C, rbf                                            # noqa: E402
from pinngeoid.io.dem import TerrainCeiling                                            # noqa: E402
from pinngeoid.pipeline import load_region, load_yaml, pick_device, region_geometry     # noqa: E402
import rbf_solve as S                                                                  # noqa: E402
import tune_rbf as T                                                                   # noqa: E402

PROC = ROOT / "data" / "processed" / "n1080v2"
FREE = dict(w_d=10.0, w_T=0.01, val_every=3000, min_steps=3000, steps=3000, local_feat=0, fit_bias=0)
NET_SETS = {
    "A": dict(FREE, w_L=10.0, fourier_sigma=4.0),
    "B": dict(FREE, w_L=100.0, fourier_sigma=4.0),
    "C": dict(FREE, w_L=10.0, fourier_sigma=4.0, steps=1000, val_every=1000, min_steps=1000),
    "D": dict(FREE, w_L=10.0, fourier_sigma=8.0, fourier_features=128),
    "E": dict(FREE, w_L=0.0, fourier_sigma=4.0, steps=1000, val_every=1000, min_steps=1000),     # DDN counterpart of C
    "F": dict(FREE, w_L=0.0, fourier_sigma=4.0),                                                  # DDN counterpart of A
}


def fit_rbf(d, depth_km, spacing, w_air, lam):
    x = rbf.ecef(d["lat"].to_numpy(), d["lon"].to_numpy(), d["h_ell"].to_numpy())
    terr = (d["kind"] == "terrestrial").to_numpy(); y = d["res"].to_numpy(); gg = d["grp"].to_numpy(); G = int(gg.max()) + 1
    depth = depth_km * 1000.0
    src = rbf.source_grid((35.0, 40.0), (250.0, 258.0), spacing, 0.3, depth, S.surface_fn(PROC)); m = len(src)
    cols = m + 1 + G
    N = np.zeros((cols, cols)); b = np.zeros(cols)
    for i in range(0, len(d), 1500):
        k = np.arange(i, min(i + 1500, len(d)))
        A = np.zeros((len(k), cols))
        for j in range(0, len(k), 500):
            s = k[j:j + 500]; A[j:j + 500, :m] = rbf.gravity_matrix(x[s], src, terr[s]) * depth ** 2
        A[:, m] = terr[k] & (gg[k] == -1)
        for q in range(G):
            A[:, m + 1 + q] = (gg[k] == q)
        w = np.where(terr[k], 1.0, w_air)
        N += (A * w[:, None]).T @ A; b += (A * w[:, None]).T @ y[k]
    md = np.trace(N[:m, :m]) / m
    N[np.arange(m), np.arange(m)] += lam * md
    c = np.linalg.solve(N + 1e-12 * np.eye(cols) * md, b)
    # fitted gravity (incl. survey offsets) at the cells, to form the residual
    fit = np.zeros(len(d))
    for i in range(0, len(d), 1500):
        k = np.arange(i, min(i + 1500, len(d)))
        A = np.zeros((len(k), cols))
        for j in range(0, len(k), 500):
            s = k[j:j + 500]; A[j:j + 500, :m] = rbf.gravity_matrix(x[s], src, terr[s]) * depth ** 2
        A[:, m] = terr[k] & (gg[k] == -1)
        for q in range(G):
            A[:, m + 1 + q] = (gg[k] == q)
        fit[k] = A @ c
    return src, c[:m] * depth ** 2, fit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", choices=["pseudo", "gsvs17"], default="pseudo")
    ap.add_argument("--depth", type=float, default=8.0)
    ap.add_argument("--spacing", type=float, default=0.1)
    ap.add_argument("--w-air", type=float, default=3.0)
    ap.add_argument("--lam", type=float, default=0.3, help="strong regularisation of the RBF stage")
    ap.add_argument("--net-set", default="A", choices=sorted(NET_SETS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-net", action="store_true", help="RBF stage only (reference)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    device = pick_device(a.device)
    from pinngeoid.predictors import NetPredictor
    from pinngeoid.train import build_model, train

    d = T.prepare_cells(PROC, 300)
    src, coef, fit = fit_rbf(d, a.depth, a.spacing, a.w_air, a.lam)
    d2 = d.assign(res=d["res"].to_numpy() - fit)
    print(f"RBF stage: data std {1e5 * d['res'].std():.2f} mGal -> residual {1e5 * d2['res'].std():.2f} mGal", flush=True)
    rc = load_region("colorado")
    z = np.load(PROC / "dem_ceiling.npz")
    region = dict(**region_geometry(rc), lat=tuple(rc["lat"]), lon=tuple(rc["lon"]),
                  h_lo=TerrainCeiling(z["lat"], z["lon"], z["z"]), h_hi=rc["collocation"]["h_hi"],
                  dem=dict(lat=z["lat"], lon=z["lon"], z=z["z"]))
    net = None
    if not a.no_net:
        cfg = {**load_yaml(ROOT / "configs" / "exp" / "base.yaml"), "lr": 1e-3, "seed": a.seed, **NET_SETS[a.net_set]}
        t0 = time.time()
        res, _ = train(d2, d2, region, cfg, device=device)
        net = NetPredictor(build_model(res, region, device), region["centre"], None, device=device)
        print(f"network stage: train misfit {res.train_misfit:.3f} | {time.time() - t0:.0f} s", flush=True)
    depth = a.depth * 1000.0

    def zeta_extra(lat, lon, h):
        t = rbf.potential_matrix(rbf.ecef(lat, lon, h), src) @ coef
        out = t / C.normal_gravity_at_height(lat, h)
        return out + (net.zeta(lat, lon, h) if net is not None else 0.0)

    name = f"HYB_{'rbf' if a.no_net else 'net' + a.net_set}_d{a.depth:g}_w{a.w_air:g}_l{a.lam:g}{a.tag}"
    if a.eval == "pseudo":
        ev = T.evaluation_sets(PROC)
        g = pd.read_parquet(ROOT / "outputs" / "pseudo_grid.parquet")
        g0 = read_line()
        e_line = 100 * np.std(zeta_extra(g0.lat.to_numpy(), g0.lon.to_numpy(), g0.h.to_numpy()) - ev["line"][2])
        e_grid = 100 * np.std(zeta_extra(g.lat.to_numpy(), g.lon.to_numpy(), g.h.to_numpy()) - ev["grid"][2])
        print(f"{name}: error vs pseudo-truth: line {e_line:.2f} cm, grid {e_grid:.2f} cm, score {0.5 * (e_line + e_grid):.2f}")
        return
    from pinngeoid.evaluate import append_results, evaluate, git_commit
    from pinngeoid.io.gsvs import read_gsvs17
    from pinngeoid.predictors import TabulatedZeta
    from pinngeoid.residuals import RefbField
    field = RefbField.load(PROC / "refb_levels.npz")
    rz = pd.read_parquet(PROC / "gsvs17_rtm_zeta.parquet")
    rtm_zeta = TabulatedZeta(rz["lat"], rz["lon"], rz["zeta_rtm"])

    class Pred:
        tide_system = field.tide_system

        def zeta(self, lat, lon, h):
            return field.eval(lat, lon, h)[0] / C.normal_gravity_at_height(lat, h) + zeta_extra(lat, lon, h) + rtm_zeta(lat, lon, h)
    Pred.name = name
    gsvs = read_gsvs17(ROOT / "data" / "raw" / "GSVS17_FieldData.xlsx")
    r = evaluate(Pred(), gsvs, "GSVS17", "zeta")
    r["slope_rms_mm_per_km"] = str(r["slope_rms_mm_per_km"])
    r.update(model=name, mode="hybrid", status="ok", commit=git_commit(), seed=a.seed)
    append_results(ROOT / "outputs" / "results.parquet", [r])
    print(f"{name}: GSVS17 zeta STD {100 * r['std_m']:.2f} cm, mean {r['mean_m']:+.3f} m (n={r['n']})")


def read_line():
    from pinngeoid.io.gsvs import read_gsvs17
    g = read_gsvs17(ROOT / "data" / "raw" / "GSVS17_FieldData.xlsx")                  # positions only
    return pd.DataFrame(dict(lat=g["lat"].to_numpy(float), lon=g["lon"].to_numpy(float), h=g["h_ell"].to_numpy(float)))


if __name__ == "__main__":
    main()
