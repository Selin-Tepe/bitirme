"""GPS/levelling marks as training rows for the PINN (Direction 3: geometric data the EIGEN-6C4 baseline does not contain).

zeta residual r = (GPSBM N_obs - NGS (N - zeta) separation) - (EIGEN-6C4 + RTM zeta), the same quantity as the `gpsbm` route of
ml_residual.py (which gave boosting 1.97 cm). Marks within --exclude-km of any GSVS17 station are dropped (station POSITIONS only,
no GSVS17 values) so the independent line stays independent in space too. Gross marks (5 MAD) are dropped from the marks alone.

    python scripts/make_gpsbm_obs.py --processed data/processed/e6c4 --exclude-km 5
    -> data/processed/e6c4/gpsbm_obs.parquet (kind="gpsbm", res = zeta residual [m], mean removed; the net fits the datum offset)
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pinngeoid import conventions as C                                   # noqa: E402
from pinngeoid.io.gpsbm import read_gpsbm                                # noqa: E402
from pinngeoid.io.gsvs import read_gsvs17                                # noqa: E402
from pinngeoid.predictors import GridPredictor                           # noqa: E402
from pinngeoid.residuals import RefbField                                # noqa: E402
from pinngeoid.rtm import RtmConfig, RtmModel                            # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--processed", default=str(ROOT / "data/processed/e6c4"))
ap.add_argument("--exclude-km", type=float, default=5.0)
ap.add_argument("--rho", type=float, default=2400.0)
ap.add_argument("--window", type=float, default=7.5)
a = ap.parse_args()
raw, proc = ROOT / "data/raw", Path(a.processed)
cfg = yaml.safe_load(open(ROOT / "configs/data_sources.yaml"))
field = RefbField.load(proc / "refb_levels.npz")
gb = read_gpsbm(raw / "Colorado_GPSBM_v2.2_08Feb18.txt")
gb = gb[(gb.lat > 35.0) & (gb.lat < 40.0) & (gb.lon > 250.0) & (gb.lon < 258.0)].reset_index(drop=True)
bl, bo, bh = (gb[k].to_numpy(float) for k in ("lat", "lon", "h_ell"))
ngs = cfg["comparison_models"]["NGS_SHAWG"]
sep = GridPredictor.from_file(raw / Path(ngs["G"]).name, "G", "g").geoid(bl, bo, bh) - GridPredictor.from_file(raw / Path(ngs["Q"]).name, "Q", "q").zeta(bl, bo, bh)
rtm = RtmModel.from_dem(raw / "Colorado_dem.grd", RtmConfig(rho=a.rho, ref_window_arcmin=a.window))
zb = field.eval(bl, bo, bh)[0] / C.normal_gravity_at_height(bl, bh) + rtm.zeta(bl, bo, rtm.station_height(bl, bo, gb.H_navd88.to_numpy()), height="orthometric")
r = gb.N_obs.to_numpy() - sep - zb
ok = np.isfinite(r)
med = np.median(r[ok]); ok &= np.abs(r - med) < 5 * 1.4826 * np.median(np.abs(r[ok] - med))
gs = read_gsvs17(raw / "GSVS17_FieldData.xlsx")                          # positions only
gla, glo = gs["lat"].to_numpy(float), gs["lon"].to_numpy(float)
kx = lambda la, lo: np.c_[la * 111.2, lo * 111.2 * np.cos(np.radians(37.5))]
from scipy.spatial import cKDTree
d_km = cKDTree(kx(gla, np.mod(glo, 360.0))).query(kx(bl, np.mod(bo, 360.0)))[0]
keep = ok & (d_km > a.exclude_km)
print(f"{len(gb)} marks, {int(ok.sum())} after the gross filter, {int(keep.sum())} after dropping those within {a.exclude_km} km of a GSVS17 station; "
      f"residual std {100 * r[keep].std():.2f} cm")
out = pd.DataFrame(dict(kind="gpsbm", lat=bl[keep], lon=bo[keep], h_ell=bh[keep], res=r[keep] - r[keep].mean(), res_mgal=0.0,
                        rtm="applied", outlier=False, grp=-2))
out.to_parquet(proc / "gpsbm_obs.parquet", index=False)
print("saved", proc / "gpsbm_obs.parquet")
