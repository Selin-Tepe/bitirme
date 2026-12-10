"""Add the airborne (GRAV-D) information to reference + RTM as a smooth harmonic correction.

Point masses at depth D are fitted to the AIRBORNE residual gravity only. The terrestrial residuals are not used in the
fit, so they are an independent check of the correction: the setting (D, lambda) is the one that most reduces the std of
the 0.25 deg block means of (terrestrial residual - predicted anomaly). GSVS17 is not read for the selection; --score
evaluates that single selected setting once.

    python scripts/air_correction.py                 # selection table, no GSVS17 observations
    python scripts/air_correction.py --score         # one GSVS17 evaluation of the selected setting
"""
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from pinngeoid import conventions as C, rbf                 # noqa: E402
from pinngeoid.residuals import RefbField                   # noqa: E402
from longwave_diag import cells                             # noqa: E402

MGAL = 1e-5


def solve(air, depth_km, lams):
    depth = depth_km * 1e3
    src = rbf.source_grid((35.0, 40.0), (250.0, 258.0), max(0.1, depth_km / 150.0), 0.5, depth)
    x = rbf.ecef(air["lat"].to_numpy(), air["lon"].to_numpy(), air["h_ell"].to_numpy())
    y = air["res"].to_numpy(); m = len(src)
    N = np.zeros((m, m)); b = np.zeros(m)
    for i in range(0, len(air), 2000):
        A = rbf.gravity_matrix(x[i:i + 2000], src, np.zeros(len(y[i:i + 2000]), bool)) * depth ** 2
        N += A.T @ A; b += A.T @ y[i:i + 2000]
    md = np.trace(N) / m
    for lam in lams:
        yield lam, src, np.linalg.solve(N + lam * md * np.eye(m), b) * depth ** 2


def block_std(df, v):
    """std of the 0.25 deg block means (suppresses short wavelengths the correction cannot and should not fit)."""
    g = pd.DataFrame(dict(i=np.floor(df["lat"] / 0.25), j=np.floor(df["lon"] / 0.25), v=v)).groupby(["i", "j"])["v"]
    m, n = g.mean(), g.size()
    return float(m[n >= 3].std())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed", default=str(ROOT / "data/processed/e6c4"))
    ap.add_argument("--depth", type=float, nargs="+", default=[10.0, 20.0, 30.0, 45.0])
    ap.add_argument("--lam", type=float, nargs="+", default=[1e-3, 1e-2, 1e-1, 1.0])
    ap.add_argument("--score", action="store_true")
    a = ap.parse_args(); proc = Path(a.processed)
    d = cells(proc)
    air = d[d["kind"] == "airborne"]; ter = d[d["kind"] == "terrestrial"]
    xt = rbf.ecef(ter["lat"].to_numpy(), ter["lon"].to_numpy(), ter["h_ell"].to_numpy())
    yt = ter["res"].to_numpy()
    base = block_std(ter, yt)
    print(f"airborne cells {len(air)}, terrestrial cells {len(ter)} | terrestrial block-mean std without correction {base / MGAL:.3f} mGal", flush=True)
    rows, best = [], None
    for depth in a.depth:
        for lam, src, c in solve(air, depth, a.lam):
            pred = np.concatenate([rbf.gravity_matrix(xt[i:i + 2000], src, np.ones(len(xt[i:i + 2000]), bool)) @ c for i in range(0, len(xt), 2000)])
            s = block_std(ter, yt - pred)
            rows.append(dict(depth_km=depth, lam=lam, terr_block_std_mgal=s / MGAL, corr_std_mgal=float(np.std(pred)) / MGAL))
            print(f"D {depth:4.0f} km lam {lam:g}: terrestrial block std {s / MGAL:.3f} mGal (correction at stations std {np.std(pred) / MGAL:.3f})", flush=True)
            if best is None or s < best[0]:
                best = (s, depth, lam, src, c)
    pd.DataFrame(rows).to_csv(ROOT / "outputs" / "air_correction_select.csv", index=False)
    s, depth, lam, src, c = best
    print(f"selected D {depth:g} km lam {lam:g}: {s / MGAL:.3f} mGal vs {base / MGAL:.3f} without")
    if not a.score:
        return
    from pinngeoid.evaluate import append_results, git_commit, std_after_mean_removal
    from pinngeoid.io.gsvs import read_gsvs17
    g = read_gsvs17(ROOT / "data/raw/GSVS17_FieldData.xlsx")
    lat, lon, h = (g[k].to_numpy(float) for k in ("lat", "lon", "h_ell"))
    gam = C.normal_gravity_at_height(lat, h)
    z0 = RefbField.load(proc / "refb_levels.npz").eval(lat, lon, h)[0] / gam + pd.read_parquet(proc / "gsvs17_rtm_zeta.parquet")["zeta_rtm"].to_numpy()
    zc = rbf.potential_matrix(rbf.ecef(lat, lon, h), src) @ c / gam
    diff = z0 + zc - g["zeta_obs"].to_numpy()
    std, mean, n = std_after_mean_removal(diff[np.isfinite(diff)])
    name = f"AIRCORR_{proc.name}_D{depth:g}_lam{lam:g}"
    append_results(ROOT / "outputs/results.parquet", [dict(model=name, mode="aircorr", cluster="GSVS17", quantity="zeta",
                   std_m=std, mean_m=mean, n=n, status="ok", commit=git_commit(), processed=proc.name)])
    print(f"{name}: GSVS17 zeta STD {100 * std:.2f} cm (n={n}); correction on the line std {100 * np.std(zc):.2f} cm")


if __name__ == "__main__":
    main()
