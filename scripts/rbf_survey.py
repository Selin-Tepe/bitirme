"""Point-mass harmonic solution with one terrestrial offset per large gravity survey (plus a common offset for the
rest), scored once on GSVS17. Setting fixed from the gravity cross-validation of scripts/rbf_solve.py (depth 5 km,
w_air 10, lam 0.1); the survey offsets themselves are estimated from the gravity data only.

    python scripts/rbf_survey.py --processed data/processed/n1080v2 --tag _survey_n1080v2
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from pinngeoid import conventions as C, rbf                      # noqa: E402
from pinngeoid.io.gravity import read_terrestrial                # noqa: E402
import rbf_solve as S                                            # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed", required=True)
    ap.add_argument("--tag", default="_survey")
    ap.add_argument("--depth", type=float, default=5.0, help="km")
    ap.add_argument("--w-air", type=float, default=10.0)
    ap.add_argument("--lam", type=float, default=0.1)
    ap.add_argument("--min-points", type=int, default=300)
    a = ap.parse_args()
    from pinngeoid.evaluate import append_results, evaluate, git_commit
    from pinngeoid.io.gsvs import read_gsvs17
    from pinngeoid.predictors import TabulatedZeta
    from pinngeoid.residuals import RefbField

    proc = Path(a.processed)
    o = pd.read_parquet(proc / "observations.parquet")
    t = read_terrestrial(ROOT / "data" / "raw" / "Colorado_gravity_data.dat")
    nt = len(t)
    assert np.allclose(o["lat"].iloc[:nt].to_numpy(), t["lat"].to_numpy())
    o["survey"] = -1; o.loc[:nt - 1, "survey"] = t["survey"].to_numpy()
    o = o[~o["outlier"]]
    cnt = o[o["kind"] == "terrestrial"]["survey"].value_counts()
    big = list(cnt[cnt >= a.min_points].index); G = len(big)
    o["grp"] = o["survey"].map({s: i for i, s in enumerate(big)}).fillna(-1).astype(int)
    o.loc[o["kind"] == "airborne", "grp"] = -2
    o["ci"] = np.floor(o["lat"] / 0.05).astype(int); o["cj"] = np.floor(o["lon"] / 0.05).astype(int)
    d = o.groupby(["kind", "grp", "ci", "cj"], sort=False)[["lat", "lon", "h_ell", "res"]].mean().reset_index()
    x = rbf.ecef(d["lat"].to_numpy(), d["lon"].to_numpy(), d["h_ell"].to_numpy())
    terr = (d["kind"] == "terrestrial").to_numpy(); y = d["res"].to_numpy(); gg = d["grp"].to_numpy()
    depth = a.depth * 1000.0
    src = rbf.source_grid((35.0, 40.0), (250.0, 258.0), 0.1, 0.3, depth, S.surface_fn(proc)); m = len(src)
    cols = 1 + G
    N = np.zeros((m + cols, m + cols)); b = np.zeros(m + cols)
    for i in range(0, len(d), 1500):
        k = np.arange(i, min(i + 1500, len(d)))
        A = np.zeros((len(k), m + cols))
        for j in range(0, len(k), 500):
            s = k[j:j + 500]; A[j:j + 500, :m] = rbf.gravity_matrix(x[s], src, terr[s]) * depth ** 2
        A[:, m] = terr[k] & (gg[k] == -1)
        for q in range(G):
            A[:, m + 1 + q] = (gg[k] == q)
        w = np.where(terr[k], 1.0, a.w_air)
        N += (A * w[:, None]).T @ A; b += (A * w[:, None]).T @ y[k]
    md = np.trace(N[:m, :m]) / m
    N[np.arange(m), np.arange(m)] += a.lam * md
    c = np.linalg.solve(N + 1e-12 * np.eye(len(N)) * md, b)
    coef = c[:m] * depth ** 2

    field = RefbField.load(proc / "refb_levels.npz")
    rz = pd.read_parquet(proc / "gsvs17_rtm_zeta.parquet")
    rtm_zeta = TabulatedZeta(rz["lat"], rz["lon"], rz["zeta_rtm"])

    class Pred:
        name = f"RBF{a.tag}"
        tide_system = field.tide_system

        def zeta(self, lat, lon, h):
            t_ = field.eval(lat, lon, h)[0] + rbf.potential_matrix(rbf.ecef(lat, lon, h), src) @ coef
            return t_ / C.normal_gravity_at_height(lat, h) + rtm_zeta(lat, lon, h)

    gsvs = read_gsvs17(ROOT / "data" / "raw" / "GSVS17_FieldData.xlsx")
    r = evaluate(Pred(), gsvs, "GSVS17", "zeta")
    r["slope_rms_mm_per_km"] = str(r["slope_rms_mm_per_km"])
    r.update(model=Pred.name, mode="rbf", status="ok", commit=git_commit())
    append_results(ROOT / "outputs" / "results.parquet", [r])
    print(f"{Pred.name}: GSVS17 zeta STD {100 * r['std_m']:.2f} cm, mean {r['mean_m']:+.3f} m (n={r['n']}); "
          f"{G} survey offsets, range {1e5 * c[m + 1:].min():+.2f}..{1e5 * c[m + 1:].max():+.2f} mGal")


if __name__ == "__main__":
    main()
