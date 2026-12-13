"""Train one run (PINN or DDN, architecture A or C) and score it on GSVS17 once, at the end.

    python scripts/train.py --mode pinn --arch A --n-terrestrial 500 --seed 0
    python scripts/train.py --mode ddn  --arch C --sigma 2.0 --n-terrestrial 0 --seed 0   # 0 = all

DDN = the same network with the Laplace weight set to zero. GSVS17 is never used for training, tuning
or early stopping: validation for early stopping is a spatial block hold-out of the gravity data.
Finished runs (same config + seed) are skipped.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pinngeoid.pipeline import (device_mem_mb, load_region, load_yaml, pick_device,   # noqa: E402
                                region_geometry, run_id)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--region", default="colorado")
    ap.add_argument("--mode", choices=["pinn", "ddn"], required=True)
    ap.add_argument("--arch", choices=["A", "C"], default="A")
    ap.add_argument("--sigma", type=float, default=2.0, help="Fourier scale for architecture C")
    ap.add_argument("--n-terrestrial", type=int, default=0, help="0 = all terrestrial points")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr", type=float, default=None, help="initial learning rate (default from base.yaml)")
    ap.add_argument("--cell-deg", type=float, default=0.05, help="average points per cell before training (0 = off)")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--w-l", type=float, default=None)
    ap.add_argument("--tune", action="store_true",
                    help="tuning run: validation only. GSVS17 is NOT read or scored; results go to outputs/tune/")
    ap.add_argument("--block-deg", type=float, default=None, help="validation block size (default from region yaml)")
    ap.add_argument("--w-d", type=float, default=None, help="weight of the airborne (disturbance) data term")
    ap.add_argument("--w-t", type=float, default=None, help="weight of the prior on T (null-space regulariser)")
    ap.add_argument("--alpha-t", type=float, default=None, help="a-priori scale of T in m^2/s^2 (default 3 = gamma*0.3 m)")
    ap.add_argument("--sigma-out", type=float, default=None, help="output_scale of the potential (m^2/s^2)")
    ap.add_argument("--fourier-features", type=int, default=None)
    for flag, typ in (("--weight-decay", float), ("--hidden", int), ("--layers", int),
                      ("--val-every", int), ("--min-steps", int), ("--patience", int)):
        ap.add_argument(flag, type=typ, default=None)
    ap.add_argument("--local-feat", type=int, default=None, help="1 = terrain, 2 = local gravity mean, 3 = both (extra smooth inputs, training data only)")
    ap.add_argument("--fit-bias", type=int, default=None, help="1 = fit a constant offset of the terrestrial anomalies, 2 = one offset per large gravity survey (needs the grp column: scripts/add_survey_groups.py)")
    ap.add_argument("--adaptive", type=int, default=None, help="1 = gradient-norm balancing of the Laplace / T-prior weights")
    ap.add_argument("--adapt-scale", type=float, default=None)
    ap.add_argument("--lbfgs-iters", type=int, default=None, help="L-BFGS refinement iterations after Adam (kept only if validation improves)")
    ap.add_argument("--all-data", action="store_true",
                    help="refit on ALL gravity data with the settings already chosen on the hold-out: no hold-out, no early stopping (use with --val-every = --steps)")
    ap.add_argument("--exclude-lon", type=float, nargs=2, default=None, metavar=("LO", "HI"),
                    help="spatial leave-out test: drop ALL gravity data with lon in [LO, HI] (0..360) before the split; GSVS17 stations inside "
                         "the band are then scored separately (std_in_cm / std_out_cm / base_in_cm). Extensibility check, not a tuning knob")
    ap.add_argument("--gpsbm", action="store_true", help="add the GPS/levelling zeta rows of <processed>/gpsbm_obs.parquet (scripts/make_gpsbm_obs.py) to the training data")
    ap.add_argument("--w-z", type=float, default=1.0, help="weight of the GPS/levelling zeta term (with --gpsbm)")
    ap.add_argument("--sigma-z", type=float, default=0.03, help="noise of a GPS/levelling zeta residual [m] (with --gpsbm)")
    ap.add_argument("--tag", default="", help="free label appended to the run name")
    ap.add_argument("--device", default=None)
    ap.add_argument("--processed", default=str(ROOT / "data" / "processed"))
    ap.add_argument("--raw", default=str(ROOT / "data" / "raw"))
    ap.add_argument("--out", default=str(ROOT / "outputs"))
    a = ap.parse_args()

    device = pick_device(a.device)
    import torch
    from pinngeoid.evaluate import append_results, evaluate
    from pinngeoid.io.dem import TerrainCeiling
    from pinngeoid.io.gsvs import read_gsvs17
    from pinngeoid.predictors import NetPredictor, TabulatedZeta
    from pinngeoid.residuals import RefbField
    from pinngeoid.splits import cell_average, spatial_block_split, subsample_terrestrial
    from pinngeoid.train import train, build_model

    rc = load_region(a.region)
    cfg = load_yaml(ROOT / "configs" / "exp" / "base.yaml")
    cfg.update(seed=a.seed)
    if a.steps:
        cfg["steps"] = a.steps
    if a.lr:
        cfg["lr"] = a.lr
    if a.arch == "C":
        cfg["fourier_sigma"] = a.sigma
    cfg["w_L"] = 0.0 if a.mode == "ddn" else (a.w_l if a.w_l is not None else cfg["w_L"])
    if a.w_d is not None:
        cfg["w_d"] = a.w_d
    if a.w_t is not None:
        cfg["w_T"] = a.w_t
    if a.alpha_t is not None:
        cfg["alpha_T"] = a.alpha_t
    if a.sigma_out is not None:
        cfg["output_scale"] = a.sigma_out
    if a.fourier_features is not None:
        cfg["fourier_features"] = a.fourier_features
    for k in ("weight_decay", "hidden", "layers", "val_every", "min_steps", "patience"):
        if getattr(a, k) is not None:
            cfg[k] = getattr(a, k)
    for k in ("adaptive", "adapt_scale", "lbfgs_iters", "local_feat", "fit_bias"):
        if getattr(a, k) is not None:
            cfg[k] = getattr(a, k)
    if a.gpsbm:
        cfg["w_z"], cfg["sigma_z"] = a.w_z, a.sigma_z
    if a.block_deg is not None:
        rc["split"]["block_deg"] = a.block_deg
    if a.tune and a.out == str(ROOT / "outputs"):
        a.out = str(ROOT / "outputs" / "tune")
    if device == "mps":
        cfg["dtype"] = "float32"                           # MPS has no float64
    from pinngeoid.train import DEFAULTS
    ident = dict(**(dict(gpsbm=[a.w_z, a.sigma_z]) if a.gpsbm else {}), **(dict(exclude_lon=list(a.exclude_lon)) if a.exclude_lon else {}), **({} if Path(a.processed).name == "processed" else dict(processed=Path(a.processed).name)), **(dict(all_data=True) if a.all_data else {}), cfg={**DEFAULTS, **cfg}, cell_deg=a.cell_deg, mode=a.mode, arch=a.arch, n_terrestrial=a.n_terrestrial, split=rc["split"],
                 region=rc["name"])
    rid = run_id(ident)
    name = f"{a.mode.upper()}_{a.arch}_n{a.n_terrestrial or 'all'}_s{a.seed}" + (f"_wl{cfg['w_L']:g}" if a.mode == "pinn" and cfg["w_L"] != 1.0 else "") + (f"_lr{a.lr:g}" if a.lr else "") \
           + (f"_b{rc['split']['block_deg']:g}" if a.block_deg else "") + (f"_wd{cfg['w_d']:g}" if a.w_d is not None else "") \
           + (f"_so{a.sigma_out:g}" if a.sigma_out is not None else "") + (f"_nf{a.fourier_features}" if a.fourier_features else "") \
           + (f"_wT{a.w_t:g}" if a.w_t else "") + (f"_lf{a.local_feat}" if a.local_feat else "") + ("_bias" if a.fit_bias == 1 else f"_bias{a.fit_bias}" if a.fit_bias else "") + ("_adapt" if a.adaptive else "") + (f"_lbfgs{a.lbfgs_iters}" if a.lbfgs_iters else "") + ("_alldata" if a.all_data else "") + (f"_gz{a.w_z:g}" if a.gpsbm else "") + (f"_{a.tag}" if a.tag else "") + ("_tune" if a.tune else "")
    rdir = Path(a.out) / "runs" / f"{name}_{rid}"
    if (rdir / "metrics.json").exists():
        print(f"{name}: already done ({rdir}), skipping")
        return
    rdir.mkdir(parents=True, exist_ok=True)
    (rdir / "config.json").write_text(json.dumps(ident, indent=2, default=str))

    proc = Path(a.processed)
    obs = pd.read_parquet(proc / "observations.parquet")
    if a.gpsbm:
        zr = pd.read_parquet(proc / "gpsbm_obs.parquet")
        obs = pd.concat([obs, zr.reindex(columns=obs.columns)], ignore_index=True)
        obs["outlier"] = obs["outlier"].fillna(False).astype(bool)
        print(f"GPS/levelling rows added: {len(zr)} (w_z {a.w_z}, sigma_z {a.sigma_z} m)")
    if a.exclude_lon:
        lo_, hi_ = a.exclude_lon
        inb = (np.mod(obs["lon"].to_numpy(), 360.0) >= lo_) & (np.mod(obs["lon"].to_numpy(), 360.0) <= hi_)
        print(f"leave-out band lon [{lo_}, {hi_}]: dropping {int(inb.sum())} of {len(obs)} gravity rows")
        obs = obs[~inb].reset_index(drop=True)
    if "outlier" in obs:
        print(f"excluding {int(obs['outlier'].sum())} flagged outliers")
        obs = obs[~obs["outlier"]].reset_index(drop=True)
    obs_tr, obs_va = spatial_block_split(obs, rc["split"]["block_deg"], rc["split"]["val_frac"], rc["split"]["seed"])
    n_before = int((obs_tr["kind"] == "terrestrial").sum())
    obs_tr = subsample_terrestrial(obs_tr, a.n_terrestrial if a.n_terrestrial else n_before, a.seed)
    if a.all_data:
        obs_tr = pd.concat([obs_tr, obs_va], ignore_index=True); obs_va = obs_tr
    obs_tr, obs_va = cell_average(obs_tr, a.cell_deg), cell_average(obs_va, a.cell_deg)
    # leakage audit: min distance (km) train->val and GSVS17 are never in these sets
    from scipy.spatial import cKDTree
    _k = lambda d: np.c_[d["lat"].to_numpy() * 111.0, d["lon"].to_numpy() * 111.0 * np.cos(np.radians(37.5))]
    min_tv_km = float(cKDTree(_k(obs_tr)).query(_k(obs_va))[0].min())
    print(f"split audit: min train-val distance {min_tv_km:.1f} km, val blocks {obs_va.shape[0]} points")
    print(f"{name}: device={device} train={len(obs_tr)} (terrestrial {int((obs_tr['kind']=='terrestrial').sum())}, "
          f"airborne {int((obs_tr['kind']=='airborne').sum())}) val={len(obs_va)}")

    z = np.load(proc / "dem_ceiling.npz")
    region = dict(**region_geometry(rc), lat=tuple(rc["lat"]), lon=tuple(rc["lon"]),
                  h_lo=TerrainCeiling(z["lat"], z["lon"], z["z"]), h_hi=rc["collocation"]["h_hi"],
                  dem=dict(lat=z["lat"], lon=z["lon"], z=z["z"]))
    gsvs = None if a.tune else read_gsvs17(Path(a.raw) / rc["raw_files"]["gsvs17"])   # load now: fail early; --tune never touches GSVS17
    res, model = train(obs_tr, obs_va, region, cfg, device=device, log=print)
    status = "failed" if res.failed or not res.state else "ok"

    row = dict(run_id=rid, model=name, mode=a.mode, arch=a.arch, seed=a.seed,
               n_points=int((obs_tr["kind"] == "terrestrial").sum()), status=status,
               train_misfit=res.train_misfit, val_misfit=res.val_misfit, gap=res.gap, best_step=res.best_step,
               stopped_early=res.stopped_early, wall_s=res.wall_s, bias_mgal=res.bias * 1e5,
               processed=Path(a.processed).name,
               gpu_mem_mb=device_mem_mb(device), n_params=sum(p.numel() for p in model.parameters()),
               device=device, min_train_val_km=min_tv_km, n_val=len(obs_va),
               val_zero=res.val_zero, val_gain=(1 - res.val_misfit / res.val_zero) if res.state else float("nan"),
               block_deg=rc["split"]["block_deg"], w_d=cfg["w_d"], output_scale=cfg["output_scale"],
               fourier_features=cfg["fourier_features"], lr=cfg["lr"], w_T=ident["cfg"]["w_T"], alpha_T=ident["cfg"]["alpha_T"], w_L=cfg["w_L"], tune=a.tune,
               commit=__import__("pinngeoid.evaluate", fromlist=["git_commit"]).git_commit())
    if a.tune:
        if res.state:
            torch.save(res.state, rdir / "model.pt")      # for the T-drift diagnostic (no GSVS17 involved)
        print(f"{name}: [tune, GSVS17 not used] val misfit {res.val_misfit:.4f} vs zero-model {res.val_zero:.4f} "
              f"(gain {100 * row['val_gain']:.1f}%) | train {res.train_misfit:.4f} gap {res.gap:.2f} | best step {res.best_step} | {res.wall_s:.0f} s")
    elif status == "ok":
        field = RefbField.load(proc / "refb_levels.npz")
        rz = pd.read_parquet(proc / "gsvs17_rtm_zeta.parquet")
        pred = NetPredictor(build_model(res, region, device), region["centre"], field, name=name, device=device,
                            rtm_zeta=TabulatedZeta(rz["lat"], rz["lon"], rz["zeta_rtm"]))
        m = evaluate(pred, gsvs, "GSVS17", "zeta")        # the one and only look at GSVS17
        m["slope_rms_mm_per_km"] = str(m["slope_rms_mm_per_km"])
        if a.exclude_lon:                                   # same predictor, same single GSVS17 pass: just split the stations
            from pinngeoid import conventions as C
            lo_, hi_ = a.exclude_lon
            lon_g = np.mod(gsvs["lon"].to_numpy(float), 360.0)
            inb = (lon_g >= lo_) & (lon_g <= hi_)
            la_, h_, ze_ = (gsvs[k].to_numpy(float) for k in ("lat", "h_ell", "zeta_obs"))
            base = field.eval(la_, gsvs["lon"].to_numpy(float), h_)[0] / C.normal_gravity_at_height(la_, h_) + rz["zeta_rtm"].to_numpy()
            mod = np.asarray(pred.zeta(la_, gsvs["lon"].to_numpy(float), h_), float)
            sd = lambda d: float(np.nanstd(d - np.nanmean(d)))
            row.update(excl_lo=lo_, excl_hi=hi_, n_in=int(inb.sum()), std_in_cm=100 * sd((mod - ze_)[inb]),
                       std_out_cm=100 * sd((mod - ze_)[~inb]), base_in_cm=100 * sd((base - ze_)[inb]), base_out_cm=100 * sd((base - ze_)[~inb]))
            print(f"{name}: leave-out band: GSVS17 inside {row['std_in_cm']:.2f} cm (n={row['n_in']}; REFB+RTM {row['base_in_cm']:.2f}), outside {row['std_out_cm']:.2f} cm")
        row.update(m)
        try:                                                # per-station scores, for calibration / error maps (no new GSVS17 pass)
            from pinngeoid import conventions as C
            la_, lo_g, h_ = (gsvs[k].to_numpy(float) for k in ("lat", "lon", "h_ell"))
            pd.DataFrame(dict(lat=la_, lon=lo_g, zeta_obs=gsvs["zeta_obs"].to_numpy(float),
                              zeta_pred=np.asarray(pred.zeta(la_, lo_g, h_), float),
                              zeta_base=field.eval(la_, lo_g, h_)[0] / C.normal_gravity_at_height(la_, h_) + rz["zeta_rtm"].to_numpy())
                         ).to_csv(rdir / "gsvs17_stations.csv", index=False)
        except Exception as e:                              # never lose a finished run over a side file
            print(f"gsvs17_stations.csv not written: {e!r}")
        torch.save(res.state, rdir / "model.pt")
        print(f"{name}: GSVS17 zeta STD {100 * m['std_m']:.2f} cm (n={m['n']}) | train/val misfit "
              f"{res.train_misfit:.3f}/{res.val_misfit:.3f} gap {res.gap:.2f} | {res.wall_s:.0f} s")
    else:
        row.update(model=name, cluster="GSVS17", quantity="zeta")
        print(f"{name}: FAILED (non-finite loss)")
    pd.DataFrame(res.history).to_csv(rdir / "log.csv", index=False)
    (rdir / "metrics.json").write_text(json.dumps(row, indent=2, default=str))
    append_results(Path(a.out) / "results.parquet", [row])


if __name__ == "__main__":
    main()
