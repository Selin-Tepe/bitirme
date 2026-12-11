"""Is the residual gravity learnable at all? Run after prepare.py (no GSVS17 involved).

Prints, per data kind: std, correlation with height, empirical semivariogram (nugget, sill, practical range),
and how much of the variance of held-out blocks a purely spatial smoother (median of training points within a
radius) explains. A range much shorter than the 0.5 deg split block is fine for the split; a nugget near the
sill means the residuals are mostly short-wavelength noise that no network can generalise.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pinngeoid.splits import spatial_block_split  # noqa: E402


def xy_km(d):
    return np.c_[d["lat"].to_numpy() * 111.19, d["lon"].to_numpy() * 111.19 * np.cos(np.radians(d["lat"].mean()))]


def semivariogram(d, bins_km=(0, 1, 2, 5, 10, 20, 40, 80, 160), n_pairs=400000, seed=0):
    rng = np.random.default_rng(seed)
    x, y = xy_km(d), d["res_mgal"].to_numpy()
    i, j = rng.integers(0, len(d), n_pairs), rng.integers(0, len(d), n_pairs)
    dist = np.linalg.norm(x[i] - x[j], axis=1)
    g = 0.5 * (y[i] - y[j]) ** 2
    out = []
    for a, b in zip(bins_km[:-1], bins_km[1:]):
        m = (dist >= a) & (dist < b)
        out.append((a, b, int(m.sum()), float(g[m].mean()) if m.any() else np.nan))
    return out


def smoother_r2(tr, va, radius_km):
    t = cKDTree(xy_km(tr))
    nb = t.query_ball_point(xy_km(va), radius_km)
    ytr, yva = tr["res_mgal"].to_numpy(), va["res_mgal"].to_numpy()
    pred = np.array([np.median(ytr[n]) if len(n) else np.nan for n in nb])
    ok = np.isfinite(pred)
    return 1 - np.mean((yva[ok] - pred[ok]) ** 2) / np.var(yva[ok]), ok.mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--proc", default=str(Path(__file__).resolve().parents[1] / "data" / "processed"))
    a = ap.parse_args()
    obs = pd.read_parquet(Path(a.proc) / "observations.parquet")
    obs = obs[~obs["outlier"]].reset_index(drop=True)
    tr, va = spatial_block_split(obs, 0.5, 0.2, 0)
    for kind in ("terrestrial", "airborne"):
        d = obs[obs["kind"] == kind]
        if len(d) < 100:
            continue
        print(f"\n== {kind}: n={len(d)} std={d['res_mgal'].std():.2f} mGal mean={d['res_mgal'].mean():.2f}")
        h = d["h_ell"].to_numpy()
        print(f"corr(residual, height) = {np.corrcoef(d['res_mgal'], h)[0, 1]:+.3f}")
        t_, v_ = tr[tr["kind"] == kind], va[va["kind"] == kind]
        print(f"train: n={len(t_)} mean={t_['res_mgal'].mean():+.2f} rms={np.sqrt((t_['res_mgal']**2).mean()):.2f} | "
              f"val: n={len(v_)} mean={v_['res_mgal'].mean():+.2f} rms={np.sqrt((v_['res_mgal']**2).mean()):.2f} | "
              f"mean height train {t_['h_ell'].mean():.0f} m, val {v_['h_ell'].mean():.0f} m")
        print("semivariogram [km bin, pairs, gamma mGal^2]:")
        for a_, b_, n, g in semivariogram(d):
            print(f"  {a_:>4}-{b_:<4} {n:>7} {g:8.2f}")
        for r in (5, 20, 50):
            t_, v_ = tr[tr["kind"] == kind], va[va["kind"] == kind]
            r2, cov = smoother_r2(t_, v_, r)
            print(f"held-out blocks, median of train points within {r:>2} km: R^2 = {r2:+.3f} (coverage {cov:.0%})")


if __name__ == "__main__":
    main()
