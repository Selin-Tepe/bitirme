"""Direction-2 pilot: label densification with synthetic gravity (as in Jiang et al. 2026).

The 1080-degree reference leaves the 1081-2190 band to the network. EIGEN-6C4 knows that band, so on a jittered grid we add
synthetic *disturbance* labels  delta_g_res = [-dT2/dr] - [-dT1/dr]  (field 2190 minus field 1080, same point, mGal): exactly the
residual a perfect observation would have w.r.t. the 1080 reference (the RTM cancels). Labels are `kind="airborne"` rows
(disturbances at a given ellipsoidal height, 150 m above the terrain ceiling), group -3 (no survey offset, never averaged with real
flight lines). No GSVS17 data is used. Real observations are kept unchanged.

    python scripts/make_synth_labels.py --src data/processed/e1080 --full data/processed/e6c4 --spacing 5
    -> data/processed/e1080_syn5 (spacing in arcmin)
Then: python scripts/tune_sweep.py --stage FINAL_SYN --device cuda
"""
import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pinngeoid import conventions as C                      # noqa: E402
from pinngeoid.pipeline import load_region                    # noqa: E402
from pinngeoid.residuals import RefbField                     # noqa: E402


def make_labels(f1080, f2190, lat, lon, h):
    """Residual disturbance label [mGal] of the 1081-2190 band at (lat, lon, h_ell)."""
    _, d1 = f1080.eval(lat, lon, h)
    _, d2 = f2190.eval(lat, lon, h)
    return -(d2 - d1) / C.MGAL


def jittered_grid(lat_rng, lon_rng, spacing_arcmin, seed, margin=0.1):
    st = spacing_arcmin / 60.0
    la = np.arange(lat_rng[0] + margin, lat_rng[1] - margin, st)
    lo = np.arange(lon_rng[0] + margin, lon_rng[1] - margin, st)
    LA, LO = np.meshgrid(la, lo, indexing="ij")
    rng = np.random.default_rng(seed)
    return (LA.ravel() + rng.uniform(-0.5, 0.5, LA.size) * st).clip(*lat_rng), (LO.ravel() + rng.uniform(-0.5, 0.5, LO.size) * st).clip(*lon_rng)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(ROOT / "data/processed/e1080"), help="processed set with the 1080-degree reference")
    ap.add_argument("--full", default=str(ROOT / "data/processed/e6c4"), help="processed set with the 2190-degree reference (refb_levels.npz)")
    ap.add_argument("--spacing", type=float, default=5.0, help="grid spacing [arcmin]")
    ap.add_argument("--clearance", type=float, default=150.0, help="label height above the terrain ceiling [m]")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    src, full = Path(a.src), Path(a.full)
    out = Path(a.out) if a.out else src.parent / f"{src.name}_syn{a.spacing:g}"
    out.mkdir(parents=True, exist_ok=True)
    rc = load_region("colorado")
    f1, f2 = RefbField.load(src / "refb_levels.npz"), RefbField.load(full / "refb_levels.npz")
    z = np.load(src / "dem_ceiling.npz")
    from scipy.interpolate import RegularGridInterpolator
    dem = RegularGridInterpolator((z["lat"], z["lon"]), z["z"], bounds_error=False, fill_value=None)
    lat, lon = jittered_grid(tuple(rc["lat"]), tuple(rc["lon"]), a.spacing, a.seed)
    h = np.clip(dem(np.c_[lat, lon]) + a.clearance, f1.heights.min() + 1.0, f1.heights.max() - 1.0)
    res = make_labels(f1, f2, lat, lon, h)
    print(f"{len(lat)} synthetic labels, std {res.std():.2f} mGal (1081-2190 band), height {h.min():.0f}-{h.max():.0f} m")
    obs = pd.read_parquet(src / "observations.parquet")
    syn = pd.DataFrame(dict(kind="airborne", lat=lat, lon=lon, h_ell=h, res_mgal=res, res=res * C.MGAL,
                            rtm="applied", outlier=False, grp=-3))
    for c in obs.columns:
        if c not in syn:
            syn[c] = np.nan
    pd.concat([obs, syn[obs.columns]], ignore_index=True).to_parquet(out / "observations.parquet", index=False)
    for f in ("dem_ceiling.npz", "refb_levels.npz", "gsvs17_rtm_zeta.parquet"):
        shutil.copy(src / f, out / f)
    print("saved", out)


if __name__ == "__main__":
    main()
