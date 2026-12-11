"""Classical ML (GPR, SVR, gradient boosting) as a residual correction on top of EIGEN-6C4 + RTM.

Two routes, never mixed:
  gravity : learn the residual gravity (same data as PINN/DDN), predict a 2' ground grid, keep degrees > 200, planar Stokes
  gpsbm   : learn zeta(GPS/levelling) - base at the historical marks (a DIFFERENT, geometric data type)
Hyperparameters come from 0.5 deg spatial block CV (SVR, boosting) or marginal likelihood (GPR) on that training data only.
GSVS17 is read once per model, at the end, for scoring.

    python scripts/ml_residual.py --route gravity     # then --route gpsbm
"""
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd, yaml
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.model_selection import GroupKFold
from sklearn.svm import SVR

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from pinngeoid import conventions as C                                   # noqa: E402
from pinngeoid.evaluate import append_results, git_commit, std_after_mean_removal   # noqa: E402
from pinngeoid.io.gpsbm import read_gpsbm                                # noqa: E402
from pinngeoid.io.gsvs import read_gsvs17                                # noqa: E402
from pinngeoid.predictors import GridPredictor                           # noqa: E402
from pinngeoid.residuals import RefbField                                # noqa: E402
from pinngeoid.rtm import RtmConfig, RtmModel, read_dem_grd              # noqa: E402
from pinngeoid.splits import block_ids                                   # noqa: E402
from longwave_diag import cells                                          # noqa: E402
from chain_cgs import MGAL, N_GEOID, LAT0, SRC, xyz, lowpass             # noqa: E402

RAW = ROOT / "data/raw"


def feats(lat, lon, h):
    p = xyz(lat, lon, h).astype(float)
    return np.c_[p[:, 0] / 2e4, p[:, 1] / 2e4, p[:, 2] / 1e3]            # 20 km horizontal, 1 km vertical units


def cv_score(make, X, y, groups):
    err = []
    for tr, te in GroupKFold(5).split(X, y, groups):
        err.append(np.mean((make().fit(X[tr], y[tr]).predict(X[te]) - y[te]) ** 2))
    return float(np.sqrt(np.mean(err)))


def select(X, y, groups, n_gpr):
    """Return {name: fitted model}; prints the choice and its block-CV rms (zero model for reference)."""
    zero = float(np.sqrt(np.mean((y - y.mean()) ** 2)))
    s = y.std()
    out = {}
    grids = dict(
        SVR=[(dict(C=c * s, gamma=g, epsilon=e * s), lambda p: SVR(**p, cache_size=1000)) for c in (0.5, 2.0) for g in (0.1, 0.5) for e in (0.2, 0.5)],
        GBM=[(dict(max_depth=d, learning_rate=lr, max_iter=n), lambda p: HistGradientBoostingRegressor(**p, min_samples_leaf=30, random_state=0))
             for d in (2, 4) for lr, n in ((0.02, 200), (0.05, 200), (0.05, 600))])
    for name, grid in grids.items():
        best = min(((cv_score(lambda: mk(p), X, y, groups), i) for i, (p, mk) in enumerate(grid)))
        p, mk = grid[best[1]]
        print(f"  {name}: block-CV rms {best[0]:.3f} (zero model {zero:.3f}) with {p}", flush=True)
        out[name] = mk(p).fit(X, y - 0.0)
    rng = np.random.default_rng(0); sub = rng.choice(len(y), min(n_gpr, len(y)), replace=False)
    kern = ConstantKernel(s ** 2, (1e-3, 1e5)) * Matern([1.0, 1.0, 1.0], (1e-1, 1e2), nu=1.5) + WhiteKernel(s ** 2, (1e-4, 1e5))
    hp = rng.choice(sub, min(1500, len(sub)), replace=False)
    k = GaussianProcessRegressor(kern, normalize_y=False).fit(X[hp], y[hp]).kernel_      # marginal likelihood on a subsample
    make = lambda: GaussianProcessRegressor(k, optimizer=None)
    print(f"  GPR: block-CV rms {cv_score(make, X[sub], y[sub], groups[sub]):.3f} (zero model {zero:.3f}) with {k}", flush=True)
    out["GPR"] = make().fit(X[sub], y[sub])
    return out


def predict(model, X, chunk=4000):
    return np.concatenate([model.predict(X[i:i + chunk]) for i in range(0, len(X), chunk)])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--route", choices=["gravity", "gpsbm"], required=True); a = ap.parse_args()
    cfg = yaml.safe_load(open(ROOT / "configs/data_sources.yaml"))
    field = RefbField.load(SRC / "refb_levels.npz")
    gs = read_gsvs17(RAW / "GSVS17_FieldData.xlsx")
    lat, lon, h = (gs[k].to_numpy(float) for k in ("lat", "lon", "h_ell"))
    gam = C.normal_gravity_at_height(lat, h)
    base = field.eval(lat, lon, h)[0] / gam + pd.read_parquet(SRC / "gsvs17_rtm_zeta.parquet")["zeta_rtm"].to_numpy()
    corr = {}

    if a.route == "gravity":
        d = cells(SRC)
        y = d["res"].to_numpy() / MGAL
        terr = (d["kind"] == "terrestrial").to_numpy()
        y = y - np.where(terr, y[terr].mean(), y[~terr].mean())          # one offset per data type
        X = feats(d.lat, d.lon, d.h_ell)
        models = select(X, y, block_ids(d.lat, d.lon, 0.5), n_gpr=6000)
        dem, lat0, lon0, step = read_dem_grd(RAW / "Colorado_dem.grd")
        from scipy.ndimage import map_coordinates, uniform_filter
        zs = uniform_filter(dem.astype(np.float32), int(round(2 / 60 / step)))
        la = np.arange(35.0 + 1 / 60, 40.0, 2 / 60); lo = np.arange(250.0 + 1 / 60, 258.0, 2 / 60)
        LA, LO = np.meshgrid(la, lo, indexing="ij")
        h_ell = map_coordinates(zs, [(LA - lat0) / step, (LO - lon0) / step], order=1, mode="nearest") + N_GEOID
        Xg = feats(LA.ravel(), LO.ravel(), h_ell.ravel()); pg = xyz(LA.ravel(), LO.ravel(), h_ell.ravel()).astype(float)
        dy, dx = 111.2 / 30, 111.2 / 30 * np.cos(np.radians(LAT0))
        area = dy * dx * 1e6; r0 = np.sqrt(area / np.pi); xp = xyz(lat, lon, h).astype(float)
        weights = []
        for i in range(len(lat)):                                          # planar Stokes kernel, once
            l = np.sqrt(((pg - xp[i]) ** 2).sum(1))
            weights.append((np.where(l < r0, 2 * np.pi * r0, area / np.maximum(l, r0)) / (2 * np.pi)).astype(np.float32))
        W = np.array(weights)
        for name, m in models.items():
            g = predict(m, Xg).reshape(LA.shape)
            g = g - lowpass(g, 200, dy, dx)                                # degrees < 200 stay with EIGEN-6C4 (as in the chain)
            corr[name] = (W @ (g.ravel() * MGAL).astype(np.float32)).astype(float) / gam
            print(f"  {name}: grid gravity std {g.std():.2f} mGal", flush=True)
    else:
        gb = read_gpsbm(RAW / "Colorado_GPSBM_v2.2_08Feb18.txt")
        gb = gb[(gb.lat > 35.0) & (gb.lat < 40.0) & (gb.lon > 250.0) & (gb.lon < 258.0)].reset_index(drop=True)
        bl, bo, bh = (gb[k].to_numpy(float) for k in ("lat", "lon", "h_ell"))
        ngs = cfg["comparison_models"]["NGS_SHAWG"]
        sep = GridPredictor.from_file(RAW / Path(ngs["G"]).name, "G", "g").geoid(bl, bo, bh) - GridPredictor.from_file(RAW / Path(ngs["Q"]).name, "Q", "q").zeta(bl, bo, bh)
        rtm = RtmModel.from_dem(RAW / "Colorado_dem.grd", RtmConfig(rho=2400, ref_window_arcmin=7.5))
        zb = field.eval(bl, bo, bh)[0] / C.normal_gravity_at_height(bl, bh) + rtm.zeta(bl, bo, rtm.station_height(bl, bo, gb.H_navd88.to_numpy()), height="orthometric")
        r = gb.N_obs.to_numpy() - sep - zb
        ok = np.isfinite(r)
        ok &= np.abs(r - np.median(r[ok])) < 5 * 1.4826 * np.median(np.abs(r[ok] - np.median(r[ok])))   # gross marks, from the marks only
        print(f"  {int(ok.sum())} marks used of {len(gb)}; residual std {100 * r[ok].std():.2f} cm", flush=True)
        y = 100 * (r[ok] - r[ok].mean())
        X = feats(bl[ok], bo[ok], bh[ok])
        models = select(X, y, block_ids(bl[ok], bo[ok], 0.5), n_gpr=2000)
        for name, m in models.items():
            corr[name] = predict(m, feats(lat, lon, h)) / 100.0

    rows = []
    for name, zc in corr.items():
        diff = base + zc - gs["zeta_obs"].to_numpy()
        std, mean, n = std_after_mean_removal(diff[np.isfinite(diff)])
        model = f"ML_{name}_{a.route}"
        rows.append(dict(model=model, mode="ml_residual", cluster="GSVS17", quantity="zeta", std_m=std, mean_m=mean, n=n,
                         status="ok", commit=git_commit(), processed="e6c4"))
        print(f"{model}: GSVS17 zeta STD {100 * std:.2f} cm (n={n}); correction on the line std {100 * np.std(zc):.2f} cm", flush=True)
    append_results(ROOT / "outputs/results.parquet", rows)


if __name__ == "__main__":
    main()
