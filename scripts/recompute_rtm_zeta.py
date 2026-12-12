"""Recompute only the GSVS17 RTM restore term (gsvs17_rtm_zeta.parquet) of a processed set with the current rtm.py.

    python scripts/recompute_rtm_zeta.py data/processed/e6c4 --rho 2400 --window 7.5 [--out-name gsvs17_rtm_zeta.parquet]
"""
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from pinngeoid.io.gsvs import read_gsvs17            # noqa: E402
from pinngeoid.pipeline import load_region           # noqa: E402
from pinngeoid.rtm import RtmConfig, RtmModel        # noqa: E402
from prepare import gsvs17_rtm_zeta                  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("processed"); ap.add_argument("--rho", type=float, required=True); ap.add_argument("--window", type=float, required=True)
ap.add_argument("--out-name", default="gsvs17_rtm_zeta.parquet")
a = ap.parse_args()
rc = load_region("colorado"); raw = ROOT / "data" / "raw"
rtm = RtmModel.from_dem(raw / rc["raw_files"]["dem"], RtmConfig(rho=a.rho, ref_window_arcmin=a.window))
gs = read_gsvs17(raw / rc["raw_files"]["gsvs17"])
zt = gsvs17_rtm_zeta(rtm, gs)
old = pd.read_parquet(Path(a.processed) / "gsvs17_rtm_zeta.parquet")["zeta_rtm"].to_numpy()
print(f"new - old RTM zeta: mean {100 * np.mean(zt - old):+.2f} cm, std {100 * np.std(zt - old):.2f} cm, range {100 * (zt - old).min():+.2f}..{100 * (zt - old).max():+.2f} cm")
pd.DataFrame(dict(lat=gs["lat"], lon=gs["lon"], zeta_rtm=zt)).to_parquet(Path(a.processed) / a.out_name, index=False)
