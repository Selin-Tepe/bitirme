"""Point-mass RBF solution of the residual field.

    python scripts/rbf_solve.py cv      # choose depth / spacing / regularisation on GRAVITY only (5 spatial folds)
    python scripts/rbf_solve.py score   # solve with the chosen setting on all data and score GSVS17 (logged look)

`cv` never reads GSVS17. Selection rule (fixed before any score): smallest pooled validation misfit
sqrt(mean((residual / std of the data)^2)) over 5 folds of whole 0.5 degree blocks.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator
from scipy.linalg import cho_factor, cho_solve

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pinngeoid import conventions as C, rbf                      # noqa: E402
from pinngeoid.splits import block_ids, cell_average              # noqa: E402

N_GEOID = -18.0
N_FOLDS = 5


def load_obs(processed, cell_deg):
    obs = pd.read_parquet(Path(processed) / "observations.parquet")
    obs = obs[~obs["outlier"]].reset_index(drop=True)
    return cell_average(obs, cell_deg)


def surface_fn(processed):
    """Smoothed terrain (~0.25 deg) as ellipsoidal height, so the sources follow the topography."""
    from scipy.ndimage import uniform_filter
    z = np.load(Path(processed) / "dem_ceiling.npz")
    zs = uniform_filter(z["z"].astype(float), size=15, mode="nearest")
    f = RegularGridInterpolator((z["lat"], z["lon"]), zs, bounds_error=False, fill_value=None)

    def surface(lat, lon):
        return f(np.column_stack([np.clip(lat, z["lat"][0], z["lat"][-1]),
                                  np.clip(lon, z["lon"][0], z["lon"][-1])])) + N_GEOID
    return surface


def normal_blocks(x, terr, y, fold, src, scale_col, chunk=2000):
    """Per (fold, kind) normal matrix, right-hand side, y'y and count. Last column = terrestrial bias."""
    m = src.shape[0] + 1
    out = {}
    for f in range(N_FOLDS):
        for kind in (True, False):
            idx = np.flatnonzero((fold == f) & (terr == kind))
            n = np.zeros((m, m)); b = np.zeros(m)
            for i in range(0, len(idx), chunk):
                k = idx[i:i + chunk]
                a = np.empty((len(k), m))
                for j in range(0, len(k), 500):
                    s = k[j:j + 500]
                    a[j:j + 500, :-1] = rbf.gravity_matrix(x[s], src, terr[s]) * scale_col
                a[:, -1] = terr[k]
                n += a.T @ a; b += a.T @ y[k]
            out[(f, kind)] = (n, b, float(y[idx] @ y[idx]), len(idx))
    return out


def solve_normal(n, b, lam):
    n = n.copy()
    m = n.shape[0] - 1
    n[np.arange(m), np.arange(m)] += lam
    return cho_solve(cho_factor(n, overwrite_a=True, check_finite=False), b, check_finite=False)


def cross_validate(a):
    obs = load_obs(a.processed, a.cell_deg)
    x = rbf.ecef(obs["lat"].to_numpy(), obs["lon"].to_numpy(), obs["h_ell"].to_numpy())
    terr = (obs["kind"] == "terrestrial").to_numpy()
    y = obs["res"].to_numpy()
    ids = block_ids(obs["lat"], obs["lon"], 0.5)
    uniq = np.unique(ids)
    lut = dict(zip(uniq, np.random.default_rng(0).permutation(len(uniq)) % N_FOLDS))
    fold = np.array([lut[i] for i in ids])
    std = y.std()
    print(f"{len(obs)} points ({terr.sum()} terrestrial), data std {1e5 * std:.2f} mGal")
    out = Path(a.out) / "rbf"; out.mkdir(parents=True, exist_ok=True)
    rows = []
    surface = surface_fn(a.processed)
    for spacing in a.spacing:
        for depth in a.depth:
            t0 = time.time()
            src = rbf.source_grid((35.0, 40.0), (250.0, 258.0), spacing, 0.3, depth * 1000.0, surface)
            blk = normal_blocks(x, terr, y, fold, src, (depth * 1000.0) ** 2)
            for w_air in a.w_air:
                w = {True: 1.0, False: w_air}
                total_n = sum(w[k] * v[0] for (f, k), v in blk.items())
                total_b = sum(w[k] * v[1] for (f, k), v in blk.items())
                mean_diag = np.trace(total_n[:-1, :-1]) / len(src)
                for lam_rel in a.lam:
                    sse = {True: 0.0, False: 0.0}; cnt = {True: 0, False: 0}
                    for f in range(N_FOLDS):
                        n = total_n - sum(w[k] * blk[(f, k)][0] for k in (True, False))
                        b = total_b - sum(w[k] * blk[(f, k)][1] for k in (True, False))
                        c = solve_normal(n, b, lam_rel * mean_diag)
                        for k in (True, False):
                            nk, bk, yy, num = blk[(f, k)]
                            sse[k] += yy - 2.0 * c @ bk + c @ (nk @ c); cnt[k] += num
                    row = dict(spacing=spacing, depth_km=depth, w_air=w_air, lam_rel=lam_rel,
                               n_src=len(src), cell_deg=a.cell_deg,
                               val_misfit=float(np.sqrt((sse[True] + sse[False]) / (cnt[True] + cnt[False])) / std),
                               rms_terr_mgal=float(1e5 * np.sqrt(sse[True] / cnt[True])),
                               rms_air_mgal=float(1e5 * np.sqrt(sse[False] / cnt[False])))
                    rows.append(row)
                    print("spacing {spacing} depth {depth_km} km w_air {w_air} lam {lam_rel:g}: val {val_misfit:.4f} "
                          "terr {rms_terr_mgal:.3f} air {rms_air_mgal:.3f} mGal".format(**row), flush=True)
                pd.DataFrame(rows).to_csv(out / f"cv{a.tag}.csv", index=False)
            print(f"  ({time.time() - t0:.0f} s for this source set)", flush=True)
    best = min(rows, key=lambda r: r["val_misfit"])
    (out / f"best{a.tag}.json").write_text(json.dumps(best, indent=2))
    print("BEST", best)


def score(a):
    from pinngeoid.evaluate import append_results, evaluate, git_commit
    from pinngeoid.io.gsvs import read_gsvs17
    from pinngeoid.predictors import TabulatedZeta
    from pinngeoid.residuals import RefbField

    out = Path(a.out) / "rbf"
    best = json.loads((out / f"best{a.tag}.json").read_text())
    obs = load_obs(a.processed, best["cell_deg"])
    x = rbf.ecef(obs["lat"].to_numpy(), obs["lon"].to_numpy(), obs["h_ell"].to_numpy())
    terr = (obs["kind"] == "terrestrial").to_numpy()
    y = obs["res"].to_numpy()
    depth = best["depth_km"] * 1000.0
    src = rbf.source_grid((35.0, 40.0), (250.0, 258.0), best["spacing"], 0.3, depth, surface_fn(a.processed))
    blk = normal_blocks(x, terr, y, np.zeros(len(y), int), src, depth ** 2)
    w = {True: 1.0, False: best["w_air"]}
    n = sum(w[k] * blk[(0, k)][0] for k in (True, False))
    b = sum(w[k] * blk[(0, k)][1] for k in (True, False))
    c = solve_normal(n, b, best["lam_rel"] * np.trace(n[:-1, :-1]) / len(src))
    coef, bias = c[:-1] * depth ** 2, c[-1]

    field = RefbField.load(Path(a.processed) / "refb_levels.npz")
    rz = pd.read_parquet(Path(a.processed) / "gsvs17_rtm_zeta.parquet")
    rtm_zeta = TabulatedZeta(rz["lat"], rz["lon"], rz["zeta_rtm"])

    class Pred:
        name = f"RBF{a.tag}"
        tide_system = field.tide_system

        def zeta(self, lat, lon, h):
            t = field.eval(lat, lon, h)[0] + rbf.potential_matrix(rbf.ecef(lat, lon, h), src) @ coef
            return t / C.normal_gravity_at_height(lat, h) + rtm_zeta(lat, lon, h)

    gsvs = read_gsvs17(ROOT / "data" / "raw" / "GSVS17_FieldData.xlsx")
    m = evaluate(Pred(), gsvs, "GSVS17", "zeta")
    m["slope_rms_mm_per_km"] = str(m["slope_rms_mm_per_km"])
    m.update(model=Pred.name, mode="rbf", status="ok", commit=git_commit())
    append_results(Path(a.out) / "results.parquet", [m])
    print(f"{Pred.name}: GSVS17 zeta STD {100 * m['std_m']:.2f} cm, mean {m['mean_m']:+.3f} m (n={m['n']}), "
          f"terrestrial bias {1e5 * bias:+.2f} mGal")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["cv", "score"])
    ap.add_argument("--processed", default=str(ROOT / "data" / "processed"))
    ap.add_argument("--out", default=str(ROOT / "outputs"))
    ap.add_argument("--tag", default="")
    ap.add_argument("--cell-deg", type=float, default=0.05)
    ap.add_argument("--spacing", type=float, nargs="+", default=[0.1])
    ap.add_argument("--depth", type=float, nargs="+", default=[5.0, 10.0, 20.0, 35.0], help="km")
    ap.add_argument("--w-air", type=float, nargs="+", default=[0.5, 1.0, 3.0])
    ap.add_argument("--lam", type=float, nargs="+", default=[1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1])
    a = ap.parse_args()
    {"cv": cross_validate, "score": score}[a.stage](a)


if __name__ == "__main__":
    main()
