"""Tune the harmonic point-mass solution (per-survey offsets) WITHOUT GSVS17 observations.

Criterion: error against the pseudo-truth (REFB 2190 + RTM minus REFB 1080 + RTM, see scripts/tune_pseudo.py) at the
GSVS17 station POSITIONS ('line') and on the 0.15 degree grid ('grid'). Selection score = mean of the two.
The data used for the solution are the gravity data only, all of them.

    python scripts/tune_rbf.py --processed data/processed/n1080v2 --spacing 0.1 --depth 3 5 8 --w-air 3 10 30 --lam 0.01 0.1 1
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from pinngeoid import conventions as C, rbf                      # noqa: E402
from pinngeoid.io.gsvs import read_gsvs17                        # noqa: E402
from pinngeoid.residuals import RefbField                        # noqa: E402
from pinngeoid.rtm import RtmConfig, RtmModel                    # noqa: E402
from pinngeoid.surveys import assign_groups                      # noqa: E402
import rbf_solve as S                                            # noqa: E402


def prepare_cells(proc, min_points):
    """Cell means per (kind, survey group, 0.05 deg cell). Needs the `grp` column (scripts/add_survey_groups.py)."""
    o = pd.read_parquet(proc / "observations.parquet")
    o = o[~o["outlier"]].copy()
    if min_points != 300:                                          # regroup with another size threshold
        from pinngeoid.io.gravity import read_terrestrial
        t = read_terrestrial(ROOT / "data" / "raw" / "Colorado_gravity_data.dat")
        full = pd.read_parquet(proc / "observations.parquet")
        sv = np.full(len(full), -1); sv[:len(t)] = t["survey"].to_numpy()
        o["grp"] = assign_groups(sv, (full["kind"] == "terrestrial").to_numpy(), full["outlier"].to_numpy(), min_points)[~full["outlier"].to_numpy()]
    o["ci"] = np.floor(o["lat"] / 0.05).astype(int); o["cj"] = np.floor(o["lon"] / 0.05).astype(int)
    return o.groupby(["kind", "grp", "ci", "cj"], sort=False)[["lat", "lon", "h_ell", "res"]].mean().reset_index()


def evaluation_sets(proc):
    full, low = RefbField.load(ROOT / "data/processed/v4/refb_levels.npz"), RefbField.load(proc / "refb_levels.npz")
    g = read_gsvs17(ROOT / "data" / "raw" / "GSVS17_FieldData.xlsx")                  # positions only
    line = pd.DataFrame(dict(lat=g["lat"].to_numpy(float), lon=g["lon"].to_numpy(float), h=g["h_ell"].to_numpy(float)))
    rz7 = pd.read_parquet(ROOT / "data/processed/v4/gsvs17_rtm_zeta.parquet")["zeta_rtm"].to_numpy()
    rz10 = pd.read_parquet(proc / "gsvs17_rtm_zeta.parquet")["zeta_rtm"].to_numpy()
    grid = pd.read_parquet(ROOT / "outputs" / "pseudo_grid.parquet")
    out = {}
    for name, p, extra in (("line", line, rz7 - rz10), ("grid", grid, 0.0)):
        gam = C.normal_gravity_at_height(p["lat"].to_numpy(), p["h"].to_numpy())
        band = (full.eval(p.lat, p.lon, p.h)[0] - low.eval(p.lat, p.lon, p.h)[0]) / gam
        out[name] = (rbf.ecef(p["lat"].to_numpy(), p["lon"].to_numpy(), p["h"].to_numpy()), gam,
                     band + extra if name == "line" else grid["target"].to_numpy())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed", default=str(ROOT / "data" / "processed" / "n1080v2"))
    ap.add_argument("--spacing", type=float, nargs="+", default=[0.1])
    ap.add_argument("--depth", type=float, nargs="+", default=[5.0])
    ap.add_argument("--w-air", type=float, nargs="+", default=[10.0])
    ap.add_argument("--lam", type=float, nargs="+", default=[0.1])
    ap.add_argument("--min-points", type=int, nargs="+", default=[300])
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    proc = Path(a.processed)
    ev = evaluation_sets(proc)
    rows = []
    for mp in a.min_points:
        d = prepare_cells(proc, mp)
        x = rbf.ecef(d["lat"].to_numpy(), d["lon"].to_numpy(), d["h_ell"].to_numpy())
        terr = (d["kind"] == "terrestrial").to_numpy(); y = d["res"].to_numpy(); gg = d["grp"].to_numpy(); G = int(gg.max()) + 1
        for spacing in a.spacing:
            for depth_km in a.depth:
                t0 = time.time(); depth = depth_km * 1000.0
                src = rbf.source_grid((35.0, 40.0), (250.0, 258.0), spacing, 0.3, depth, S.surface_fn(proc)); m = len(src)
                cols = m + 1 + G
                Nk = {k: np.zeros((cols, cols)) for k in (True, False)}; bk = {k: np.zeros(cols) for k in (True, False)}
                for i in range(0, len(d), 1500):
                    k = np.arange(i, min(i + 1500, len(d)))
                    A = np.zeros((len(k), cols))
                    for j in range(0, len(k), 500):
                        s = k[j:j + 500]; A[j:j + 500, :m] = rbf.gravity_matrix(x[s], src, terr[s]) * depth ** 2
                    A[:, m] = terr[k] & (gg[k] == -1)
                    for q in range(G):
                        A[:, m + 1 + q] = (gg[k] == q)
                    for kind in (True, False):
                        sel = terr[k] == kind
                        Nk[kind] += A[sel].T @ A[sel]; bk[kind] += A[sel].T @ y[k][sel]
                P = {n: rbf.potential_matrix(v[0], src) * depth ** 2 for n, v in ev.items()}
                for w_air in a.w_air:
                    N0 = Nk[True] + w_air * Nk[False]; b = bk[True] + w_air * bk[False]
                    md = np.trace(N0[:m, :m]) / m
                    for lam in a.lam:
                        N = N0.copy(); N[np.arange(m), np.arange(m)] += lam * md
                        c = np.linalg.solve(N + 1e-12 * np.eye(cols) * md, b)
                        e = {n: 100 * np.std(P[n] @ c[:m] / ev[n][1] - ev[n][2]) for n in ev}
                        rows.append(dict(min_points=mp, spacing=spacing, depth_km=depth_km, w_air=w_air, lam=lam,
                                         err_line=e["line"], err_grid=e["grid"], score=0.5 * (e["line"] + e["grid"])))
                        print(f"mp {mp} sp {spacing} depth {depth_km} w_air {w_air} lam {lam:g}: line {e['line']:.2f} grid {e['grid']:.2f} "
                              f"score {rows[-1]['score']:.2f}", flush=True)
                print(f"   ({time.time() - t0:.0f} s)", flush=True)
                pd.DataFrame(rows).to_csv(ROOT / "outputs" / f"tune_rbf{a.tag}.csv", index=False)
    best = min(rows, key=lambda r: r["score"])
    print("BEST", best)


if __name__ == "__main__":
    main()
