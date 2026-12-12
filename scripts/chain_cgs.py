"""CGS-style data chain: downward continuation + LSC gridding + spectral combination, then Stokes (network-free).

All gravity is the residual relative to EIGEN-6C4 + RTM (data/processed/e6c4). Planar least-squares collocation with the
harmonic Poisson-kernel covariance C(s, z1, z2) = C0 4D^2 H / (s^2 + H^2)^1.5, H = z1 + z2 + 2D, which continues the
airborne data down to the ground in a stable way. Combination on a 1' grid at terrain height (A airborne, T terrestrial):

    dg = LP800(A) - LP200(A) + T - LP800(T)        (degrees < 200 stay with EIGEN-6C4)

Band limits are fixed beforehand. LSC depth/noise are chosen on gravity data only. GSVS17 is read only by --score.

    python scripts/chain_cgs.py                # select, grid, write data/processed/chain
    python scripts/chain_cgs.py --score        # also one GSVS17 evaluation of the planar Stokes result
"""
import argparse, shutil, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.linalg import cho_factor, cho_solve
from scipy.ndimage import gaussian_filter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from pinngeoid import conventions as C                      # noqa: E402
from pinngeoid.pipeline import load_region                  # noqa: E402
from pinngeoid.rtm import read_dem_grd                      # noqa: E402
from pinngeoid.splits import block_ids                      # noqa: E402
from longwave_diag import cells                             # noqa: E402

MGAL, R, H0, N_GEOID = 1e-5, 6371000.0, 1000.0, -18.0
LAT0, LON0 = 37.5, 254.0
SRC = ROOT / "data/processed/e6c4"
OUT = ROOT / "data/processed/chain"


def xyz(lat, lon, h):
    return np.c_[R * np.cos(np.radians(LAT0)) * np.radians(np.asarray(lon) - LON0), R * np.radians(np.asarray(lat) - LAT0),
                 np.asarray(h) - H0].astype(np.float32)


def cov(a, b, depth):
    s2 = (a[:, None, 0] - b[None, :, 0]) ** 2 + (a[:, None, 1] - b[None, :, 1]) ** 2
    H = a[:, None, 2] + b[None, :, 2] + np.float32(2 * depth)
    q = s2 + H * H
    return np.float32(4 * depth ** 2) * H / (q * np.sqrt(q))


def lsc(x, y, depth, noise):
    """Weights of the collocation solution; signal variance = data variance."""
    c0 = float(np.var(y))
    K = np.empty((len(x), len(x)), np.float32)
    for i in range(0, len(x), 1000):
        K[i:i + 1000] = cov(x[i:i + 1000], x, depth) * np.float32(c0)
    K[np.diag_indices_from(K)] += np.float32(noise ** 2)
    f = cho_factor(K, lower=True, overwrite_a=True, check_finite=False)
    return cho_solve(f, y.astype(np.float32), check_finite=False) * np.float32(c0)


def predict(xp, x, w, depth):
    return np.concatenate([cov(xp[i:i + 1000], x, depth) @ w for i in range(0, len(xp), 1000)]).astype(float)


def block_std(df, v):
    g = pd.DataFrame(dict(i=np.floor(df["lat"] / 0.25), j=np.floor(df["lon"] / 0.25), v=v)).groupby(["i", "j"])["v"]
    m, n = g.mean(), g.size()
    return float(m[n >= 3].std())


def lowpass(field, degree, dy_km, dx_km):
    sigma_km = (40000.0 / degree) * np.sqrt(np.log(2) / (2 * np.pi ** 2))      # half response at that degree
    return gaussian_filter(field, (sigma_km / dy_km, sigma_km / dx_km), mode="reflect")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--score", action="store_true")
    a = ap.parse_args()
    d = cells(SRC)
    air, ter = d[d["kind"] == "airborne"], d[d["kind"] == "terrestrial"]
    xa, ya = xyz(air.lat, air.lon, air.h_ell), air["res"].to_numpy() / MGAL
    xt, yt = xyz(ter.lat, ter.lon, ter.h_ell), ter["res"].to_numpy() / MGAL
    print(f"airborne cells {len(air)} (std {ya.std():.2f} mGal), terrestrial cells {len(ter)} (std {yt.std():.2f} mGal)", flush=True)

    # airborne: choose by how well the downward-continued field predicts the (unused) terrestrial block means
    best_a = None
    for depth in (5e3, 10e3, 20e3):
        for noise in (1.0, 2.0, 4.0):
            w = lsc(xa, ya, depth, noise)
            s = block_std(ter, yt - predict(xt, xa, w, depth))
            print(f"air D {depth / 1e3:4.0f} km noise {noise}: terrestrial block std {s:.3f} mGal (none: {block_std(ter, yt):.3f})", flush=True)
            if best_a is None or s < best_a[0]:
                best_a = (s, depth, noise, w)
    # terrestrial: one spatial hold-out fold of whole 0.5 deg blocks
    ids = block_ids(ter.lat, ter.lon, 0.5)
    u = np.unique(ids); rng = np.random.default_rng(0)
    hold = np.isin(ids, rng.choice(u, max(1, len(u) // 5), replace=False))
    best_t = None
    for depth in (3e3, 6e3, 12e3):
        for noise in (1.5, 3.0, 5.0):
            w = lsc(xt[~hold], yt[~hold], depth, noise)
            s = float(np.std(yt[hold] - predict(xt[hold], xt[~hold], w, depth)))
            print(f"terr D {depth / 1e3:4.0f} km noise {noise}: hold-out std {s:.3f} mGal (zero: {np.std(yt[hold]):.3f})", flush=True)
            if best_t is None or s < best_t[0]:
                best_t = (s, depth, noise)
    _, da, na, wa = best_a
    _, dt, nt = best_t
    print(f"selected: airborne D {da / 1e3:g} km noise {na}; terrestrial D {dt / 1e3:g} km noise {nt}", flush=True)
    wt = lsc(xt, yt, dt, nt)

    rc = load_region("colorado")
    z, lat0, lon0, step = read_dem_grd(ROOT / "data/raw" / rc["raw_files"]["dem"])
    la = np.arange(35.0 + 0.5 / 60, 40.0, 1 / 60); lo = np.arange(250.0 + 0.5 / 60, 258.0, 1 / 60)
    from scipy.ndimage import map_coordinates, uniform_filter
    zs = uniform_filter(z.astype(np.float32), int(round(1 / 60 / step)))
    LA, LO = np.meshgrid(la, lo, indexing="ij")
    H = map_coordinates(zs, [(LA - lat0) / step, (LO - lon0) / step], order=1, mode="nearest")
    h_ell = H + N_GEOID
    xg = xyz(LA.ravel(), LO.ravel(), h_ell.ravel())
    A = predict(xg, xa, wa, da).reshape(LA.shape); T = predict(xg, xt, wt, dt).reshape(LA.shape)
    dy, dx = 111.2 / 60, 111.2 / 60 * np.cos(np.radians(LAT0))
    comb = lowpass(A, 800, dy, dx) - lowpass(A, 200, dy, dx) + T - lowpass(T, 800, dy, dx)
    print(f"grid {LA.shape}: std (mGal) airborne {A.std():.2f}, terrestrial {T.std():.2f}, combined {comb.std():.2f}", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    for f in ("refb_levels.npz", "dem_ceiling.npz", "gsvs17_rtm_zeta.parquet"):
        shutil.copy(SRC / f, OUT / f)
    g = pd.DataFrame(dict(kind="terrestrial", lat=LA.ravel(), lon=LO.ravel(), h_ell=h_ell.ravel(),
                          res=comb.ravel() * MGAL, rtm="applied", outlier=False, grp=-1))
    g.to_parquet(OUT / "observations.parquet", index=False)
    if not a.score:
        return

    from pinngeoid.evaluate import append_results, git_commit, std_after_mean_removal
    from pinngeoid.io.gsvs import read_gsvs17
    from pinngeoid.residuals import RefbField
    gs = read_gsvs17(ROOT / "data/raw" / rc["raw_files"]["gsvs17"])
    lat, lon, h = (gs[k].to_numpy(float) for k in ("lat", "lon", "h_ell"))
    gam = C.normal_gravity_at_height(lat, h)
    xp = xyz(lat, lon, h)
    area = (dy * 1e3) * (dx * 1e3); r0 = np.sqrt(area / np.pi)
    dg = (comb.ravel() * MGAL).astype(float)
    T_stokes = np.empty(len(lat))
    for i in range(len(lat)):                                       # planar Stokes / Neumann: T = 1/(2 pi) sum dg dA / l
        l = np.sqrt((xg[:, 0] - xp[i, 0]) ** 2 + (xg[:, 1] - xp[i, 1]) ** 2 + (xg[:, 2] - xp[i, 2]) ** 2).astype(float)
        T_stokes[i] = np.sum(dg * np.where(l < r0, 2 * np.pi * r0, area / np.maximum(l, r0))) / (2 * np.pi)
    zc = T_stokes / gam
    base = RefbField.load(SRC / "refb_levels.npz").eval(lat, lon, h)[0] / gam + pd.read_parquet(SRC / "gsvs17_rtm_zeta.parquet")["zeta_rtm"].to_numpy()
    diff = base + zc - gs["zeta_obs"].to_numpy()
    std, mean, n = std_after_mean_removal(diff[np.isfinite(diff)])
    append_results(ROOT / "outputs/results.parquet", [dict(model="CHAIN_stokes", mode="chain", cluster="GSVS17", quantity="zeta",
                   std_m=std, mean_m=mean, n=n, status="ok", commit=git_commit(), processed="chain")])
    print(f"CHAIN_stokes: GSVS17 zeta STD {100 * std:.2f} cm (n={n}); correction on the line std {100 * np.std(zc):.2f} cm")


if __name__ == "__main__":
    main()
