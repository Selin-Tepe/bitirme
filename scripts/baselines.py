"""GPR (kriging), random forest and gradient boosting on the same split and residual gravity as the networks.

They predict gravity residuals only (no potential), so they are comparable on validation gain, not on geoid
height. Hyperparameters are picked on the validation blocks, like the networks. GSVS17 is never read.

    python scripts/baselines.py            # writes outputs/tune/baselines.csv
"""
import sys
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pinngeoid.pipeline import load_region                                      # noqa: E402
from pinngeoid.splits import cell_average, spatial_block_split, subsample_terrestrial  # noqa: E402


def features(d):
    """Local east/north km, height km, kind flag."""
    return np.c_[(d["lon"] - 254.0) * 111.0 * np.cos(np.radians(37.5)), (d["lat"] - 37.5) * 111.0,
                 d["h_ell"] / 1000.0, (d["kind"] == "airborne").astype(float)]


def gpr(x, y, xv, length_km, length_h, noise):
    """Zero-mean (= REFB+RTM) Matern 3/2 GPR; the kind flag is ignored (one gravity field)."""
    s = np.array([length_km, length_km, length_h])

    def k(a, b):
        r = np.sqrt(3.0) * cdist(a[:, :3] / s, b[:, :3] / s)
        return (1.0 + r) * np.exp(-r)

    K = k(x, x)
    K[np.diag_indices_from(K)] += noise
    return k(xv, x) @ cho_solve(cho_factor(K, overwrite_a=True), y)


def main():
    rc = load_region("colorado")
    obs = pd.read_parquet(ROOT / "data" / "processed" / "observations.parquet")
    obs = obs[~obs["outlier"]].reset_index(drop=True)
    tr_all, va = spatial_block_split(obs, 1.5, rc["split"]["val_frac"], rc["split"]["seed"])
    va = cell_average(va, 0.05)
    xv, yv = features(va), va["res"].to_numpy()
    n_ter = int((tr_all["kind"] == "terrestrial").sum())
    gain = lambda p: 100 * (1 - np.sqrt(np.mean((p - yv) ** 2) / np.mean(yv ** 2)))
    rows = []
    for n, seed in product((500, 1000, 2000, 4000, 0), (0, 1, 2)):
        tr = cell_average(subsample_terrestrial(tr_all, n or n_ter, seed), 0.05)
        x, y = features(tr), tr["res"].to_numpy()
        n_points = int((tr["kind"] == "terrestrial").sum())
        # GPR hyperparameters are chosen on seed 0 of n=1000 (as for the networks' stage D) and then kept
        if (n, seed) == (500, 0):
            t = cell_average(subsample_terrestrial(tr_all, 1000, 0), 0.05)
            grid = list(product((10, 20, 40, 80), (1.0, 5.0, 20.0), (0.3, 1.0, 3.0)))
            scores = [gain(gpr(features(t), t["res"].to_numpy(), xv, *g)) for g in grid]
            best = grid[int(np.argmax(scores))]
            print("GPR length_km, length_h_km, noise:", best, "grid size", len(grid), flush=True)
        preds = {"GPR": gpr(x, y, xv, *best),
                 "RF": RandomForestRegressor(n_estimators=200, min_samples_leaf=5, max_features=1.0,
                                             random_state=seed, n_jobs=1).fit(x, y).predict(xv),
                 "HGB": HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, min_samples_leaf=40,
                                                      random_state=seed).fit(x, y).predict(xv)}
        for name, p in preds.items():
            rows.append(dict(model=name, n=n, seed=seed, n_points=n_points, val_gain=gain(p)))
        print(n, seed, {k: round(gain(p), 2) for k, p in preds.items()}, flush=True)
        pd.DataFrame(rows).to_csv(ROOT / "outputs" / "tune" / "baselines.csv", index=False)


if __name__ == "__main__":
    main()
