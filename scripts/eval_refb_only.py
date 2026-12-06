"""Baseline: REFB-only (T_res = 0) zeta at GSVS17, with and without the RTM restore term. Same evaluate() as every model.

Context for every network result: a trained model is only useful to the extent it beats these rows.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pinngeoid import conventions as C                                    # noqa: E402
from pinngeoid.evaluate import append_results, evaluate                   # noqa: E402
from pinngeoid.io.gsvs import read_gsvs17                                 # noqa: E402
from pinngeoid.pipeline import load_region                                # noqa: E402
from pinngeoid.predictors import TabulatedZeta                            # noqa: E402
from pinngeoid.residuals import RefbField                                 # noqa: E402


class RefbOnly:
    def __init__(self, field, name, rtm=None):
        self.field, self.name, self.rtm = field, name, rtm

    def zeta(self, lat, lon, h):
        lat, lon, h = (np.atleast_1d(np.asarray(v, float)) for v in (lat, lon, h))
        z = self.field.eval(lat, lon, h)[0] / C.normal_gravity_at_height(lat, h)
        return z if self.rtm is None else z + self.rtm(lat, lon, h)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=str(ROOT / "data" / "raw"))
    ap.add_argument("--processed", default=str(ROOT / "data" / "processed"))
    ap.add_argument("--out", default=str(ROOT / "outputs"))
    ap.add_argument("--region", default=str(ROOT / "configs" / "region" / "colorado.yaml"))
    a = ap.parse_args()
    rc = load_region(a.region)
    gs = read_gsvs17(Path(a.raw) / rc["raw_files"]["gsvs17"])
    proc = Path(a.processed)
    field = RefbField.load(proc / "refb_levels.npz")
    rz = pd.read_parquet(proc / "gsvs17_rtm_zeta.parquet")
    rows = []
    for name, rtm in (("REFB_only", None), ("REFB_plus_RTM", TabulatedZeta(rz["lat"], rz["lon"], rz["zeta_rtm"]))):
        m = evaluate(RefbOnly(field, name, rtm), gs, "GSVS17", "zeta")
        m["slope_rms_mm_per_km"] = str(m["slope_rms_mm_per_km"])
        m.update(model=name, mode="baseline", status="ok")
        print(f"{name}: GSVS17 zeta STD {100 * m['std_m']:.2f} cm, mean {m['mean_m']:+.3f} m (n={m['n']})")
        rows.append(m)
    append_results(Path(a.out) / "results.parquet", rows)


if __name__ == "__main__":
    main()
