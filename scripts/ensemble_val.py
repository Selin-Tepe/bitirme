"""Seed ensemble + uncertainty on the VALIDATION set (GSVS17 is not touched).

    python scripts/ensemble_val.py --glob 'DDN_A_n1000_s*_wT1_E_ddn_*' --out outputs/tune/ensemble_ddn_n1000.json

Loads model.pt of every matching run (same config, different seeds), predicts the validation gravity
residuals, and reports: mean member val_gain, ensemble val_gain, mean ensemble spread (std over members)
and a calibration check (fraction of validation points whose |error| <= 1 / 2 ensemble std).
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd, torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pinngeoid.pipeline import load_region, region_geometry
from pinngeoid.splits import spatial_block_split, cell_average
from pinngeoid.io.dem import TerrainCeiling
from pinngeoid.train import _prep, _data_residuals, build_model, TrainResult


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--glob", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--runs", default=str(ROOT / "outputs" / "tune" / "runs"))
    a = ap.parse_args()
    dirs = sorted(Path(a.runs).glob(a.glob))
    dirs = [d for d in dirs if (d / "model.pt").exists()]
    assert len(dirs) >= 2, f"need >=2 runs, found {len(dirs)}"
    rc = load_region("colorado")
    proc = ROOT / "data" / "processed"
    obs = pd.read_parquet(proc / "observations.parquet")
    obs = obs[~obs["outlier"]].reset_index(drop=True)
    cfg0 = json.load(open(dirs[0] / "config.json"))
    rc["split"]["block_deg"] = cfg0["split"]["block_deg"]
    _, va = spatial_block_split(obs, rc["split"]["block_deg"], rc["split"]["val_frac"], rc["split"]["seed"])
    tr_all, _ = spatial_block_split(obs, rc["split"]["block_deg"], rc["split"]["val_frac"], rc["split"]["seed"])
    va = cell_average(va, cfg0["cell_deg"])
    z = np.load(proc / "dem_ceiling.npz")
    region = dict(**region_geometry(rc), lat=tuple(rc["lat"]), lon=tuple(rc["lon"]),
                  h_lo=TerrainCeiling(z["lat"], z["lon"], z["z"]), h_hi=rc["collocation"]["h_hi"])
    d = _prep(va, np.asarray(region["centre"], float), torch.float32, "cpu")
    scale0 = None
    preds, members = [], []
    for dd in dirs:
        cfg = json.load(open(dd / "config.json"))["cfg"]
        res = TrainResult(state=torch.load(dd / "model.pt"), cfg=cfg)
        m = build_model(res, region)
        idx = torch.arange(len(d["y"]))
        with torch.enable_grad():
            r = _data_residuals(m, d, idx).detach().numpy()      # prediction - observation
        preds.append(r + d["y"].numpy())
        members.append(dd.name)
    y = d["y"].numpy()
    P = np.array(preds)
    ens = P.mean(0)
    rms = lambda e: float(np.sqrt(np.mean(e ** 2)))
    zero = rms(y)
    mem = [1 - rms(p - y) / zero for p in P]
    spread = P.std(0, ddof=1)
    err = np.abs(ens - y)
    out = dict(n_members=len(dirs), members=members, member_val_gain=mem,
               mean_member_gain=float(np.mean(mem)), std_member_gain=float(np.std(mem, ddof=1)),
               ensemble_gain=1 - rms(ens - y) / zero, mean_spread_mgal=float(spread.mean() * 1e5),
               cover_1sigma=float((err <= spread).mean()), cover_2sigma=float((err <= 2 * spread).mean()),
               note="gain = 1 - RMS(pred-obs)/RMS(obs) on validation (unscaled; differs slightly from train.py's scaled val_gain only by constant)")
    Path(a.out).write_text(json.dumps(out, indent=2))
    print(json.dumps({k: v for k, v in out.items() if k != "members"}, indent=2))


if __name__ == "__main__":
    main()
