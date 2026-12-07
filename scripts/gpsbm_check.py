"""Geoid-height check on historical GPS/levelling marks (GPSBM) for TUNING runs; GSVS17 is not used.

Follows docs/overfitting_protocol.md item 2: marks within --exclude-km of any GSVS17 *station location*
(coordinates only, no GSVS17 values) are removed, the rest serve as a development geoid-height check.
The marks give N_obs = h - H_navd88 (a geoid-type height, not a true zeta; datum offset removed by the mean),
so absolute STDs are inflated by the N-zeta separation. Read the PAIRED numbers: STD of the REFB+RTM baseline
vs STD with the network correction on the same marks. A drift of T shows up as a much larger STD.

    python scripts/gpsbm_check.py outputs/tune/runs/<run> [<run> ...]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pinngeoid import conventions as C                          # noqa: E402
from pinngeoid.io.gpsbm import read_gpsbm                       # noqa: E402
from pinngeoid.io.gsvs import read_gsvs17                       # noqa: E402
from pinngeoid.models.mlp import PotentialNet                   # noqa: E402
from pinngeoid.pipeline import load_region, region_geometry     # noqa: E402
from pinngeoid.predictors import NetPredictor                   # noqa: E402
from pinngeoid.residuals import RefbField                       # noqa: E402
from pinngeoid.rtm import RtmModel                              # noqa: E402


def std_cm(d):
    return 100 * float(np.std(d, ddof=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--exclude-km", type=float, default=30.0)
    a = ap.parse_args()
    rc = load_region("colorado")
    raw, proc = ROOT / "data" / "raw", ROOT / "data" / "processed"
    gps = read_gpsbm(raw / rc["raw_files"]["gpsbm"])
    st = read_gsvs17(raw / rc["raw_files"]["gsvs17"])[["lat", "lon"]]          # station locations only
    k = lambda d: np.c_[d["lat"].to_numpy() * 111.19, d["lon"].to_numpy() * 111.19 * np.cos(np.radians(37.5))]
    far = cKDTree(k(st)).query(k(gps))[0] > a.exclude_km
    inside = gps["lat"].between(*rc["lat"]) & gps["lon"].between(*rc["lon"])
    gps = gps[far & inside.to_numpy()].reset_index(drop=True)
    print(f"GPSBM marks used: {len(gps)} (excluded within {a.exclude_km:.0f} km of a GSVS17 station)")
    rtm = RtmModel.from_dem(raw / rc["raw_files"]["dem"])
    lat, lon, h = gps["lat"].to_numpy(), gps["lon"].to_numpy(), gps["h_ell"].to_numpy()
    zr = rtm.zeta(lat, lon, h)
    field = RefbField.load(proc / "refb_levels.npz")
    base = field.eval(lat, lon, h)[0] / C.normal_gravity_at_height(lat, h) + zr
    obs = gps["N_obs"].to_numpy()
    print(f"{'REFB+RTM baseline':70s} STD {std_cm(obs - base):7.2f} cm")
    g = region_geometry(rc)
    for d in a.runs:
        d = Path(d)
        cfg = json.load(open(d / "config.json"))["cfg"]
        m = PotentialNet(np.zeros(3), g["span"], hidden=cfg["hidden"], layers=cfg["layers"], activation=cfg["activation"],
                         fourier_sigma=cfg["fourier_sigma"], fourier_features=cfg["fourier_features"],
                         output_scale=cfg["output_scale"], seed=cfg["seed"])
        m.load_state_dict(torch.load(d / "model.pt"))
        m.eval()
        pred = NetPredictor(m, g["centre"], field, rtm_zeta=lambda la, lo, hh: rtm.zeta(la, lo, hh)).zeta(lat, lon, h)
        print(f"{d.name[:70]:70s} STD {std_cm(obs - pred):7.2f} cm   (corr. STD {std_cm(pred - base):6.2f} cm)")


if __name__ == "__main__":
    main()
