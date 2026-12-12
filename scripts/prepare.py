"""'Remove' step. Builds data/processed/{refb_levels.npz, observations.parquet, dem_ceiling.npz}.

    python scripts/prepare.py [--region colorado] [--nmax 2190]

RTM is applied unless --no-rtm (recorded in the parquet as rtm='applied'/'none').
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pinngeoid import conventions as C                      # noqa: E402
from pinngeoid.ggm import read_gfc                          # noqa: E402
from pinngeoid.io.dem import coarsen_max                    # noqa: E402
from pinngeoid.io.gsvs import read_gsvs17                    # noqa: E402
from pinngeoid.rtm import RtmConfig, RtmModel, read_dem_grd   # noqa: E402
from pinngeoid.io.gravity import read_gravd, read_terrestrial   # noqa: E402
from pinngeoid.qc import local_outliers                      # noqa: E402
from pinngeoid.pipeline import load_region                  # noqa: E402
from pinngeoid.residuals import RefbField, airborne_residual, terrestrial_residual   # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--region", default="colorado")
    ap.add_argument("--nmax", type=int, default=None)
    ap.add_argument("--raw", default=str(ROOT / "data" / "raw"))
    ap.add_argument("--out", default=str(ROOT / "data" / "processed"))
    ap.add_argument("--no-rtm", action="store_true", help="skip the RTM removal (REFB only)")
    ap.add_argument("--gfc", default=None, help="reference model .gfc to use instead of the region's REFB (e.g. EIGEN-6C4)")
    ap.add_argument("--field", default=None, help="reuse an existing refb_levels.npz instead of re-synthesising it")
    ap.add_argument("--rtm-density", type=float, default=2670.0, help="kg/m^3 (choose on gravity data only)")
    ap.add_argument("--rtm-window", type=float, default=7.5, help="RTM reference surface window [arcmin]")
    ap.add_argument("--no-atm", action="store_true", help="skip the atmospheric correction of terrestrial gravity")
    a = ap.parse_args()
    rc = load_region(a.region)
    raw, out = Path(a.raw), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    nmax = a.nmax or rc["refb_nmax"]
    if a.gfc:
        rc["gfc_override"] = a.gfc
    t0 = time.time()

    if a.field:
        field = RefbField.load(a.field)
        field.save(out / "refb_levels.npz")
        print(f"[1-2/4] REFB level cache reused from {a.field}")
    else:
        field = synthesize_field(rc, raw, nmax, out, t0)

    rtm = None
    if not a.no_rtm:
        print("      building RTM model from the DEM")
        rtm = RtmModel.from_dem(raw / rc["raw_files"]["dem"],
                                RtmConfig(rho=a.rtm_density, ref_window_arcmin=a.rtm_window))
    print("[3/4] residual gravity (RTM " + ("applied" if rtm is not None else "NOT applied") + ")")
    ter = read_terrestrial(raw / rc["raw_files"]["terrestrial"])
    if not a.no_atm:                      # GRS80 GM includes the atmosphere (IAG formula, H in metres)
        H = ter["h_ortho"].to_numpy()
        ter["g_mgal"] = ter["g_mgal"] + 0.874 - 9.9e-5 * H + 3.56e-9 * H ** 2
    finish(a, rc, raw, out, field, rtm, ter, t0)


def synthesize_field(rc, raw, nmax, out, t0):
    print(f"[1/4] reading REFB (nmax={nmax})")
    g = read_gfc(Path(rc["gfc_override"]) if rc.get("gfc_override") else raw / rc["raw_files"]["gfc"], nmax=nmax)
    print(f"      {g.name}: nmax={g.nmax} tide_system={g.tide_system} GM={g.gm:.6e} a={g.radius:.4f}")

    lv = rc["levels"]
    step = lv["grid_step_arcmin"] / 60.0
    lats = np.arange(rc["lat"][0] - lv["lat_margin"], rc["lat"][1] + lv["lat_margin"] + 1e-9, step)
    lons = np.arange(rc["lon"][0] - lv["lon_margin"], rc["lon"][1] + lv["lon_margin"] + 1e-9, step)
    heights = np.arange(lv["h_min"], lv["h_max"] + 1e-9, lv["step"])
    print(f"[2/4] REFB level cache: {len(heights)} levels x {len(lats)} x {len(lons)} (takes a few minutes)")
    from pinngeoid import ggm
    T = np.empty((len(heights), len(lats), len(lons))); dT = np.empty_like(T)
    for i, h in enumerate(heights):
        T[i], dT[i] = ggm.synthesize_grid(g, lats, lons, h, nmax=nmax, batch=100)
        print(f"      level {i + 1}/{len(heights)} h={h:.0f} m  ({time.time() - t0:.0f} s)", flush=True)
    field = RefbField(heights, lats, lons, T, dT, g.tide_system)
    field.save(out / "refb_levels.npz")
    return field


def gsvs17_rtm_zeta(rtm, gs):
    """RTM height anomaly at the GSVS17 stations: evaluated at the surveyed orthometric height (DEM floor), the same
    station height convention as the terrestrial gravity (positions and heights only, no observed zeta)."""
    lat, lon = gs["lat"].to_numpy(), gs["lon"].to_numpy()
    return rtm.zeta(lat, lon, rtm.station_height(lat, lon, gs["H_ortho"].to_numpy()), height="orthometric")


def finish(a, rc, raw, out, field, rtm, ter, t0):
    air = read_gravd(raw / rc["raw_files"]["airborne"])
    inside = (air["lat"].between(*rc["lat"]) & air["lon"].between(*rc["lon"]))
    print(f"      airborne: dropping {int((~inside).sum())} of {len(air)} records outside the region")
    air = air[inside]
    r_t, h_t = terrestrial_residual(field, ter["lat"].to_numpy(), ter["lon"].to_numpy(),
                                    ter["h_ortho"].to_numpy(), ter["g_mgal"].to_numpy(), rtm=rtm)
    r_a = airborne_residual(field, air["lat"].to_numpy(), air["lon"].to_numpy(),
                            air["h_ell"].to_numpy(), air["g_mgal"].to_numpy(), rtm=rtm)
    obs = pd.concat([
        pd.DataFrame(dict(kind="terrestrial", lat=ter["lat"].to_numpy(), lon=ter["lon"].to_numpy(),
                          h_ell=h_t, res_mgal=r_t)),
        pd.DataFrame(dict(kind="airborne", lat=air["lat"].to_numpy(), lon=air["lon"].to_numpy(),
                          h_ell=air["h_ell"].to_numpy(), res_mgal=r_a))], ignore_index=True)
    obs["res"] = obs["res_mgal"] * C.MGAL                      # m/s^2
    obs["rtm"] = "applied" if rtm is not None else "none"
    obs["outlier"] = False
    sv = np.full(len(obs), -1); sv[:len(ter)] = ter["survey"].to_numpy()          # terrestrial rows come first
    obs["_sv"] = sv
    for k in obs["kind"].unique():                             # robust spike flags, gravity data only
        m = (obs["kind"] == k).to_numpy()
        obs.loc[m, "outlier"] = local_outliers(obs.loc[m, "lat"], obs.loc[m, "lon"], obs.loc[m, "res_mgal"])
        print(f"      {k:12s} flagged {int(obs.loc[m, 'outlier'].sum())} of {int(m.sum())} as local outliers (kept in the file, excluded from training)")
    from pinngeoid.surveys import assign_groups
    obs["grp"] = assign_groups(obs.pop("_sv"), (obs["kind"] == "terrestrial").to_numpy(), obs["outlier"].to_numpy())
    obs.to_parquet(out / "observations.parquet", index=False)
    for k, d in obs.groupby("kind"):
        print(f"      {k:12s} n={len(d):7d}  residual mean {d['res_mgal'].mean():+7.2f}  std {d['res_mgal'].std():6.2f}  "
              f"min {d['res_mgal'].min():+8.1f}  max {d['res_mgal'].max():+8.1f} mGal")

    print("[4/4] terrain ceiling for collocation")
    z, lat0, lon0, d = read_dem_grd(raw / rc["raw_files"]["dem"])
    lat, lon = lat0 + d * np.arange(z.shape[0]), lon0 + d * np.arange(z.shape[1])
    k = max(1, int(round(rc["collocation"]["dem_block_arcmin"] / 60.0 / d)))
    la, lo, zb = coarsen_max(lat, lon, z, k)
    np.savez_compressed(out / "dem_ceiling.npz", lat=la, lon=lo, z=zb)
    print(f"      DEM {z.shape} -> {zb.shape}, max terrain {zb.max():.0f} m")
    gs = read_gsvs17(raw / rc["raw_files"]["gsvs17"])                 # stations only: RTM effect to add back at restore
    zt = gsvs17_rtm_zeta(rtm, gs) if rtm is not None else np.zeros(len(gs))
    pd.DataFrame(dict(lat=gs["lat"], lon=gs["lon"], zeta_rtm=zt)).to_parquet(out / "gsvs17_rtm_zeta.parquet", index=False)
    print(f"done in {time.time() - t0:.0f} s -> {out}")


if __name__ == "__main__":
    main()
