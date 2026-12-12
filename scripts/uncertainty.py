"""Pointwise uncertainty map of the final PINN quasigeoid (EIGEN-6C4 + RTM + network). GSVS17 is never read.

Components (assumed independent, added in quadrature):
  net  : delete-a-block jackknife of the final PINN setting (10 folds of 0.5 deg blocks, a different seed per fold)
  rtm  : spread over RTM density 2200/2400/2670 kg/m^3 and reference window 5/7.5/10 arcmin (one at a time)
  ref  : formal coefficient errors of EIGEN-6C4 (one regional number, global average)
Not included: data errors common to all members, tide system, systematic modelling errors. The result is a LOWER bound.
Independent checks: GPS/levelling marks, and the disagreement among the four published quasigeoid grids.

    python scripts/uncertainty.py --device cuda
"""
import argparse, json, sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd, torch, yaml
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from pinngeoid import conventions as C                                      # noqa: E402
from pinngeoid.io.dem import TerrainCeiling                                 # noqa: E402
from pinngeoid.io.gpsbm import read_gpsbm                                   # noqa: E402
from pinngeoid.pipeline import load_region, pick_device, region_geometry    # noqa: E402
from pinngeoid.predictors import GridPredictor, NetPredictor                # noqa: E402
from pinngeoid.residuals import RefbField                                   # noqa: E402
from pinngeoid.rtm import RtmConfig, RtmModel, read_dem_grd                 # noqa: E402
from pinngeoid.splits import block_ids, cell_average                        # noqa: E402
from pinngeoid.train import build_model, train                              # noqa: E402

PROC, OUT, K, N_GEOID = ROOT / "data/processed/e6c4", ROOT / "outputs/uncertainty", 10, -18.0


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--device", default=None); ap.add_argument("--replot", action="store_true"); a = ap.parse_args()
    if a.replot:
        report({k: pd.read_csv(OUT / f"uncertainty_{k}.csv") for k in ("grid", "gpsbm")})
        return
    device = pick_device(a.device); OUT.mkdir(parents=True, exist_ok=True)
    rc = load_region("colorado"); raw = ROOT / "data/raw"
    run = sorted((ROOT / "outputs/runs").glob("PINN_*_alldata_FINALea6c4_pinn_s0*"))[0]
    meta = json.load(open(run / "config.json")); cfg = {k: v for k, v in meta["cfg"].items() if k not in ("feat_shape", "feat_box")}
    obs = pd.read_parquet(PROC / "observations.parquet"); obs = obs[~obs["outlier"]].reset_index(drop=True)
    z = np.load(PROC / "dem_ceiling.npz")
    region = dict(**region_geometry(rc), lat=tuple(rc["lat"]), lon=tuple(rc["lon"]),
                  h_lo=TerrainCeiling(z["lat"], z["lon"], z["z"]), h_hi=rc["collocation"]["h_hi"], dem=dict(lat=z["lat"], lon=z["lon"], z=z["z"]))

    # evaluation points: map grid at terrain height, and the GPS/levelling marks
    dem, lat0, lon0, step = read_dem_grd(raw / rc["raw_files"]["dem"])
    la, lo = np.arange(35.5, 39.5001, 0.05), np.arange(251.0, 257.0001, 0.05)
    LA, LO = np.meshgrid(la, lo, indexing="ij")
    Hg = dem[np.clip(np.round((LA - lat0) / step).astype(int), 0, dem.shape[0] - 1),
             np.clip(np.round((LO - lon0) / step).astype(int), 0, dem.shape[1] - 1)].ravel().astype(float)
    glat, glon = LA.ravel(), LO.ravel()
    gb = read_gpsbm(raw / "Colorado_GPSBM_v2.2_08Feb18.txt")
    gb = gb[(gb.lat > 35.5) & (gb.lat < 39.5) & (gb.lon > 251.0) & (gb.lon < 257.0)]
    pts = {"grid": (glat, glon, Hg + N_GEOID, Hg), "gpsbm": (gb.lat.to_numpy(), gb.lon.to_numpy(), gb.h_ell.to_numpy(), gb.H_navd88.to_numpy())}

    ids = block_ids(obs["lat"], obs["lon"], 0.5)
    blocks = np.random.default_rng(0).permutation(np.unique(ids))
    members = {k: [] for k in pts}
    for k in range(K):
        keep = ~np.isin(ids, blocks[k::K])
        tr = cell_average(obs[keep], meta["cell_deg"])
        res, _ = train(tr, tr, region, {**cfg, "seed": k}, device=device)
        net = NetPredictor(build_model(res, region, device), region["centre"], None, device=device)
        for key, (lat, lon, h, _) in pts.items():
            members[key].append(net.zeta(lat, lon, h))
        print(f"fold {k + 1}/{K}: train misfit {res.train_misfit:.3f}, net zeta std on grid {100 * np.std(members['grid'][-1]):.2f} cm", flush=True)

    rtm = {}
    dem_path = raw / rc["raw_files"]["dem"]
    for name, (rho, win) in dict(base=(2400, 7.5), rho_lo=(2200, 7.5), rho_hi=(2670, 7.5), win_lo=(2400, 5.0), win_hi=(2400, 10.0)).items():
        m = RtmModel.from_dem(dem_path, RtmConfig(rho=rho, ref_window_arcmin=win))
        rtm[name] = {key: m.zeta(lat, lon, m.station_height(lat, lon, H), height="orthometric") for key, (lat, lon, h, H) in pts.items()}
        print("rtm", name, "done", flush=True)

    # formal error of the reference: R * sqrt(sum of coefficient variances), degrees 2..2190 (global average)
    var = 0.0
    with open(raw / "eigen6c4" / "EIGEN-6C4.gfc") as f:
        for line in f:
            p = line.split()
            if p and p[0] == "gfc" and 2 <= int(p[1]) <= 2190:
                var += float(p[5].replace("D", "E")) ** 2 + float(p[6].replace("D", "E")) ** 2
    s_ref = 6378136.46 * np.sqrt(var)

    field = RefbField.load(PROC / "refb_levels.npz")
    cfgm = yaml.safe_load(open(ROOT / "configs/data_sources.yaml"))["comparison_models"]
    result = {}
    for key, (lat, lon, h, H) in pts.items():
        M = np.array(members[key]); mean = M.mean(0)
        s_net = np.sqrt((K - 1) / K * ((M - mean) ** 2).sum(0))
        s_rtm = np.std(np.array([rtm[n][key] for n in rtm]), 0, ddof=1)
        zeta = field.eval(lat, lon, h)[0] / C.normal_gravity_at_height(lat, h) + rtm["base"][key] + mean
        Q = np.array([GridPredictor.from_file(raw / Path(u["Q"]).name, "Q", n).zeta(lat, lon, h) for n, u in cfgm.items()])
        Q = Q - np.nanmean(Q - zeta, axis=1, keepdims=True)                  # datum offsets removed
        result[key] = pd.DataFrame(dict(lat=lat, lon=lon, H=H, zeta=zeta, s_net=s_net, s_rtm=s_rtm, s_ref=s_ref,
                                        s_total=np.sqrt(s_net ** 2 + s_rtm ** 2 + s_ref ** 2), s_classical=Q.std(0, ddof=1),
                                        d_classical=zeta - Q.mean(0)))
        result[key].to_csv(OUT / f"uncertainty_{key}.csv", index=False)

    report(result)


def report(result):
    """Statistics and figure from the two tables (also used by --replot, without retraining)."""
    cfgm = yaml.safe_load(open(ROOT / "configs/data_sources.yaml"))["comparison_models"]
    raw = ROOT / "data/raw"
    gb = read_gpsbm(raw / "Colorado_GPSBM_v2.2_08Feb18.txt")
    gb = gb[(gb.lat > 35.5) & (gb.lat < 39.5) & (gb.lon > 251.0) & (gb.lon < 257.0)]
    la, lo = np.arange(35.5, 39.5001, 0.05), np.arange(251.0, 257.0001, 0.05)
    LA = np.meshgrid(la, lo, indexing="ij")[0]
    d = result["grid"]
    print(f"reference formal error {100 * d.s_ref.iloc[0]:.2f} cm")
    for c in ("s_net", "s_rtm", "s_total", "s_classical"):
        print(f"{c:12s} median {100 * d[c].median():.2f} cm, 95th percentile {100 * d[c].quantile(0.95):.2f} cm")
    print(f"rank correlation with the classical-model spread: total {d.s_total.corr(d.s_classical, method='spearman'):+.2f}, "
          f"net {d.s_net.corr(d.s_classical, method='spearman'):+.2f}")
    z = d.d_classical - d.d_classical.mean(); v = z.notna()          # only where all four published grids exist
    s2 = np.hypot(d.s_net, d.s_rtm)
    print(f"all 4 models available on {v.mean():.2f} of the grid; |PINN - their mean| std {100 * z[v].std():.2f} cm; share within 2 s_total "
          f"{np.mean(np.abs(z[v]) < 2 * d.s_total[v]):.2f}, within 2 sqrt(net^2 + rtm^2) {np.mean(np.abs(z[v]) < 2 * s2[v]):.2f}")
    # GPS/levelling: zeta_obs from the NAVD88 marks with the NGS model's own N - zeta
    g = result["gpsbm"]
    ngs = cfgm["NGS_SHAWG"]
    sep = GridPredictor.from_file(raw / Path(ngs["G"]).name, "G", "g").geoid(g.lat.to_numpy(), g.lon.to_numpy(), gb.h_ell.to_numpy()) \
        - GridPredictor.from_file(raw / Path(ngs["Q"]).name, "Q", "q").zeta(g.lat.to_numpy(), g.lon.to_numpy(), gb.h_ell.to_numpy())
    r = g.zeta.to_numpy() - (gb.N_obs.to_numpy() - sep)
    ok = np.isfinite(r); r = r - np.nanmean(r)
    rr = pd.Series(np.abs(r[ok])).corr(pd.Series(g.s_total.to_numpy()[ok]), method="spearman")
    print(f"GPS/levelling (n={int(ok.sum())}): residual std {100 * np.std(r[ok]):.2f} cm vs median s_total {100 * g.s_total.median():.2f} cm; "
          f"rank correlation |residual| vs s_total {rr:+.2f}")

    L = lo - 360
    fig, axs = plt.subplots(2, 2, figsize=(12, 8), sharex=True, sharey=True)
    for ax, c, title in zip(axs.ravel(), ("s_net", "s_rtm", "s_total", "s_classical"),
                            ("PINN data/seed spread (jackknife)", "RTM parameter sensitivity", "Total (with reference formal error)",
                             "Spread of 4 published models (comparison)")):
        v = 100 * d[c].to_numpy().reshape(LA.shape)
        im = ax.pcolormesh(L, la, v, shading="auto", vmin=np.nanmin(v) if c == "s_total" else 0, vmax=np.nanpercentile(v, 98), cmap="viridis")
        ax.set_title(title); plt.colorbar(im, ax=ax, label="cm")
    for ax in axs[1]: ax.set_xlabel("longitude [deg]")
    for ax in axs[:, 0]: ax.set_ylabel("latitude [deg]")
    fig.tight_layout(); fig.savefig(OUT / "uncertainty_map.png", dpi=160); plt.close(fig)
    print("saved", OUT)


if __name__ == "__main__":
    main()
