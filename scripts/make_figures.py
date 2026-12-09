"""Thesis figures: (1) GSVS17 residual (model - observed zeta) along the line and in the plane, (2) train/val curves.

The residuals are those of models ALREADY scored (REFB+RTM, PINN s0, DDN s0 on the 2190 reference); nothing is selected
or tuned from them (they are only redrawn, GSVS17 look log note). Curves come from each run's log.csv.

    python scripts/make_figures.py --device cpu
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pinngeoid import conventions as C                                                  # noqa: E402
from pinngeoid.io.dem import TerrainCeiling                                             # noqa: E402
from pinngeoid.io.gsvs import read_gsvs17                                               # noqa: E402
from pinngeoid.models.mlp import PotentialNet                                              # noqa: E402
from pinngeoid.pipeline import load_region, pick_device, region_geometry                 # noqa: E402
from pinngeoid.predictors import NetPredictor, TabulatedZeta                             # noqa: E402
from pinngeoid.residuals import RefbField                                                # noqa: E402
from pinngeoid.splits import cell_average, spatial_block_split, subsample_terrestrial    # noqa: E402
from pinngeoid.train import build_features                                               # noqa: E402

RUNS = ROOT / "outputs" / "runs"
OUT = ROOT / "outputs" / "figures"


def run_dir(pattern):
    m = sorted(RUNS.glob(pattern))
    if not m:
        raise SystemExit(f"no run matches {pattern}")
    return m[0]


def load_net(rdir, proc, device):
    cfg = json.load(open(rdir / "config.json"))
    c = cfg["cfg"]
    rc = load_region("colorado")
    obs = pd.read_parquet(proc / "observations.parquet")
    obs = obs[~obs["outlier"]].reset_index(drop=True)
    tr, va = spatial_block_split(obs, rc["split"]["block_deg"], rc["split"]["val_frac"], rc["split"]["seed"])
    tr = subsample_terrestrial(tr, int((tr["kind"] == "terrestrial").sum()), c["seed"])
    tr = cell_average(tr, cfg["cell_deg"])
    z = np.load(proc / "dem_ceiling.npz")
    region = dict(**region_geometry(rc), lat=tuple(rc["lat"]), lon=tuple(rc["lon"]),
                  h_lo=TerrainCeiling(z["lat"], z["lon"], z["z"]), h_hi=rc["collocation"]["h_hi"],
                  dem=dict(lat=z["lat"], lon=z["lon"], z=z["z"]))
    fkw = {}
    if c.get("local_feat", 0):
        G, box, lat_hi = build_features(tr, region, int(c["local_feat"]), region["dem"])
        fkw = dict(feat_shape=G.shape, feat_box=(box[0], lat_hi, box[2], box[3]), abs_centre=region["centre"])
    model = PotentialNet(np.zeros(3), region["span"], hidden=c["hidden"], layers=c["layers"], activation=c["activation"],
                         fourier_sigma=c["fourier_sigma"], fourier_features=c["fourier_features"],
                         output_scale=c["output_scale"], seed=c["seed"], **fkw)
    model.load_state_dict(torch.load(rdir / "model.pt", map_location="cpu"))
    field = RefbField.load(proc / "refb_levels.npz")
    rz = pd.read_parquet(proc / "gsvs17_rtm_zeta.parquet")
    return NetPredictor(model.to(device).eval(), region["centre"], field, name=rdir.name, device=device,
                        rtm_zeta=TabulatedZeta(rz["lat"], rz["lon"], rz["zeta_rtm"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default=None)
    ap.add_argument("--processed", default="v4", help="processed set of the plotted runs (v4 = xGEOID17RefB, e6c4 = EIGEN-6C4)")
    ap.add_argument("--tag", default="FINALs2190", help="run tag of the plotted PINN/DDN runs")
    ap.add_argument("--suffix", default="")
    a = ap.parse_args()
    device = pick_device(a.device)
    OUT.mkdir(parents=True, exist_ok=True)
    proc = ROOT / "data" / "processed" / a.processed
    g = read_gsvs17(ROOT / "data" / "raw" / "GSVS17_FieldData.xlsx")
    lat, lon, h, obs = (g[k].to_numpy(float) for k in ("lat", "lon", "h_ell", "zeta_obs"))
    field = RefbField.load(proc / "refb_levels.npz")
    rz = pd.read_parquet(proc / "gsvs17_rtm_zeta.parquet")["zeta_rtm"].to_numpy()
    preds = {"REF+RTM": field.eval(lat, lon, h)[0] / C.normal_gravity_at_height(lat, h) + rz}
    for label, pat in (("PINN", f"PINN_A_nall_s0_*bias2_{a.tag}_pinn_s0*"), ("DDN", f"DDN_A_nall_s0_*bias2_{a.tag}_ddn_s0*")):
        preds[label] = load_net(run_dir(pat), proc, device).zeta(lat, lon, h)
    res = {k: v - obs for k, v in preds.items()}
    res = {k: v - np.nanmean(v) for k, v in res.items()}               # datum offset removed as in the STD metric
    for k, v in res.items():
        print(f"{k}: STD {100 * np.nanstd(v):.2f} cm")
    cols = {"REF+RTM": "tab:gray", "PINN": "tab:red", "DDN": "tab:blue"}
    fig, ax = plt.subplots(2, 1, figsize=(9, 7), gridspec_kw=dict(height_ratios=[2, 1.2]), sharex=False)
    order = np.argsort(lon)
    for k, v in res.items():
        ax[0].plot(lon[order] - 360 * (lon[order] > 180), 100 * v[order], ".-", ms=3, lw=0.7, color=cols[k],
                   label=f"{k} (STD {100 * np.nanstd(v):.2f} cm)")
    ax[0].axhline(0, color="k", lw=0.5); ax[0].set_ylabel("model - GSVS17 observed ζ [cm]"); ax[0].legend(); ax[0].grid(alpha=0.3)
    ax[0].set_title(f"GSVS17 residuals along the survey line ({a.processed}, {a.tag}, seed 0)")
    sc = ax[1].scatter(lon - 360 * (lon > 180), lat, c=100 * res["PINN"], cmap="RdBu_r", vmin=-8, vmax=8, s=14)
    ax[1].set_xlabel("longitude [deg]"); ax[1].set_ylabel("latitude [deg]"); ax[1].set_title("PINN residual [cm], station map")
    plt.colorbar(sc, ax=ax[1], label="cm"); fig.tight_layout(); fig.savefig(OUT / f"gsvs17_error_map{a.suffix}.png", dpi=160); plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for axx, tag, title in zip(axs, (a.tag, "FINALs1080"), (a.tag, "1080 reference (xGEOID17RefB)")):
        for mode, col in (("pinn", "tab:red"), ("ddn", "tab:blue")):
            for s in range(3):
                d = sorted(RUNS.glob(f"*{tag}_{mode}_s{s}_*"))
                if not d:
                    continue
                lg = pd.read_csv(d[0] / "log.csv")
                axx.plot(lg["step"], lg["train_misfit"], "-o", ms=3, color=col, alpha=0.6, lw=1, label=f"{mode.upper()} train" if s == 0 else None)
                axx.plot(lg["step"], lg["val_misfit"], "--s", ms=3, color=col, alpha=0.6, lw=1, label=f"{mode.upper()} val" if s == 0 else None)
        axx.set_title(title); axx.set_xlabel("step"); axx.grid(alpha=0.3); axx.set_yscale("log"); axx.margins(x=0.1)
    axs[0].set_ylabel("data misfit (1 = zero model); 1080: one check at step 3000"); axs[0].legend()
    fig.tight_layout(); fig.savefig(OUT / f"train_val_curves{a.suffix}.png", dpi=160); plt.close(fig)
    print("saved", OUT)


if __name__ == "__main__":
    main()
