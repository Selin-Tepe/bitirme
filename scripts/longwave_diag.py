"""Does the terrestrial gravity hold the long-wavelength geoid signal that the classical models have and ours lacks?

A smooth harmonic correction (point masses at depth D, ridge) is fitted to ALL gravity residuals of a processed set
(terrestrial with 0, 1 or per-survey offsets). Its effect at the GSVS17 station POSITIONS is compared with the difference
'classical model minus our REFB+RTM' (CGS, NGS, ITU). No GSVS17 observed value is used here.

    python scripts/longwave_diag.py --processed data/processed/v4 --depth 20 40 --offsets one
"""
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd, yaml
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pinngeoid import conventions as C, rbf                 # noqa: E402
from pinngeoid.io.gsvs import read_gsvs17                   # noqa: E402
from pinngeoid.io.gpsbm import read_gpsbm                   # noqa: E402
from pinngeoid.predictors import GridPredictor              # noqa: E402
from pinngeoid.residuals import RefbField                   # noqa: E402


def cells(proc):
    o = pd.read_parquet(proc / "observations.parquet"); o = o[~o["outlier"]].copy()
    o["ci"] = np.floor(o["lat"] / 0.05).astype(int); o["cj"] = np.floor(o["lon"] / 0.05).astype(int)
    return o.groupby(["kind", "grp", "ci", "cj"], sort=False)[["lat", "lon", "h_ell", "res"]].mean().reset_index()


def fit(d, depth_km, spacing, w_air, lam, offsets, eval_x):
    x = rbf.ecef(d["lat"].to_numpy(), d["lon"].to_numpy(), d["h_ell"].to_numpy())
    terr = (d["kind"] == "terrestrial").to_numpy(); y = d["res"].to_numpy(); gg = d["grp"].to_numpy()
    depth = depth_km * 1e3
    src = rbf.source_grid((35.0, 40.0), (250.0, 258.0), spacing, 1.0, depth); m = len(src)
    if offsets == "none": O = np.zeros((len(d), 0))
    elif offsets == "one": O = terr[:, None].astype(float)
    else:
        G = int(gg.max()) + 1
        O = np.c_[terr & (gg == -1), *[(gg == q) for q in range(G)]].astype(float)
    cols = m + O.shape[1]; N = np.zeros((cols, cols)); b = np.zeros(cols)
    for i in range(0, len(d), 2000):
        k = slice(i, min(i + 2000, len(d)))
        A = np.c_[rbf.gravity_matrix(x[k], src, terr[k]) * depth ** 2, O[k]]
        w = np.where(terr[k], 1.0, w_air)
        N += (A * w[:, None]).T @ A; b += (A * w[:, None]).T @ y[k]
    md = np.trace(N[:m, :m]) / m; N[np.arange(m), np.arange(m)] += lam * md
    c = np.linalg.solve(N + 1e-12 * md * np.eye(cols), b)
    fitv = np.concatenate([np.c_[rbf.gravity_matrix(x[i:i + 2000], src, terr[i:i + 2000]) * depth ** 2, O[i:i + 2000]] @ c
                           for i in range(0, len(d), 2000)])
    return rbf.potential_matrix(eval_x, src) @ (c[:m] * depth ** 2), c[m:], fitv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed", default=str(ROOT / "data/processed/v4"))
    ap.add_argument("--depth", type=float, nargs="+", default=[20.0, 40.0])
    ap.add_argument("--lam", type=float, nargs="+", default=[0.01, 0.1, 1.0])
    ap.add_argument("--w-air", type=float, default=1.0)
    ap.add_argument("--offsets", default="one", choices=["none", "one", "survey"])
    ap.add_argument("--score", action="store_true", help="score the (single) chosen setting ONCE on GSVS17 and append to results")
    a = ap.parse_args(); proc = Path(a.processed)
    cfg = yaml.safe_load(open(ROOT / "configs/data_sources.yaml")); raw = ROOT / "data/raw"
    g = read_gsvs17(raw / "GSVS17_FieldData.xlsx")
    lat, lon, h = (g[k].to_numpy(float) for k in ("lat", "lon", "h_ell"))      # positions only
    gam = C.normal_gravity_at_height(lat, h)
    base = RefbField.load(proc / "refb_levels.npz").eval(lat, lon, h)[0] / gam \
        + pd.read_parquet(proc / "gsvs17_rtm_zeta.parquet")["zeta_rtm"].to_numpy()
    Q = {n: GridPredictor.from_file(raw / Path(u["Q"]).name, "Q", n).zeta(lat, lon, h) for n, u in cfg["comparison_models"].items()}
    target = {n: v - base for n, v in Q.items()}
    target["mean4"] = np.mean([v for v in Q.values()], 0) - base
    c0 = lambda v: v - v.mean()
    print("STD of (classical - ours) before any correction (cm):", {n: round(100 * np.std(c0(t)), 2) for n, t in target.items()})
    # independent check: historical GPS/levelling marks (NOT GSVS17). N_obs -> zeta via the NGS model's own G - Q.
    gb = read_gpsbm(raw / Path(cfg["validation"]["historical_gps_leveling"]["url"]).name)
    bl, bo, bh = (gb[k].to_numpy(float) for k in ("lat", "lon", "h_ell"))
    ngs = cfg["comparison_models"]["NGS_SHAWG"]
    sepb = GridPredictor.from_file(raw / Path(ngs["G"]).name, "G", "g").geoid(bl, bo, bh) - GridPredictor.from_file(raw / Path(ngs["Q"]).name, "Q", "q").zeta(bl, bo, bh)
    zb_obs = gb["N_obs"].to_numpy() - sepb
    gamb = C.normal_gravity_at_height(bl, bh)
    baseb = RefbField.load(proc / "refb_levels.npz").eval(bl, bo, bh)[0] / gamb
    from pinngeoid.rtm import RtmConfig, RtmModel  # noqa
    ok = np.isfinite(zb_obs) & (bl > 36.0) & (bl < 39.0) & (bo > 251.0) & (bo < 257.0)
    bstd = lambda v: 100 * np.nanstd((v - zb_obs)[ok])
    Qb = {n: GridPredictor.from_file(raw / Path(u["Q"]).name, "Q", n).zeta(bl, bo, bh) for n, u in cfg["comparison_models"].items()}
    print(f"GPSBM marks used: {int(ok.sum())} | STD (cm) REFB only {bstd(baseb):.2f} | " + " ".join(f"{n} {bstd(v):.2f}" for n, v in Qb.items()))
    d = cells(proc); ex = np.r_[rbf.ecef(lat, lon, h), rbf.ecef(bl, bo, bh)]; nl = len(lat)
    for depth in a.depth:
        for lam in a.lam:
            T, off, fv = fit(d, depth, max(0.05, depth / 150.0), a.w_air, lam, a.offsets, ex)
            zb = T[nl:] / gamb; z = T[:nl] / gam
            msg = " ".join(f"{n}:{100 * np.std(c0(t - z)):.2f}" for n, t in target.items())
            r = np.corrcoef(c0(z), c0(target["mean4"]))[0, 1]
            if a.score:
                from pinngeoid.evaluate import append_results, git_commit, std_after_mean_removal
                diff = base + z - g["zeta_obs"].to_numpy()
                std, mean, n = std_after_mean_removal(diff[np.isfinite(diff)])
                name = f"LONGWAVE_{proc.name}_D{depth:g}_lam{lam:g}_{a.offsets}"
                append_results(ROOT / "outputs/results.parquet", [dict(model=name, mode="longwave", cluster="GSVS17", quantity="zeta",
                               std_m=std, mean_m=mean, n=n, status="ok", commit=git_commit(), processed=proc.name)])
                print(f"{name}: GSVS17 zeta STD {100 * std:.2f} cm (n={n})")
            print(f"D {depth:4.0f} km lam {lam:g} offsets {a.offsets}: correction std {100 * np.std(z):.2f} cm, corr with mean4 {r:+.2f} | "
                  f"GPSBM REFB+corr {bstd(baseb + zb):.2f} | STD(classical - corrected ours): {msg} | offsets(mGal) {np.round(off[:3] * 1e5, 2)} | data fit std {1e5 * np.std(d['res'] - fv):.2f}",
                  flush=True)


if __name__ == "__main__":
    main()
