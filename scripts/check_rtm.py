"""Sanity check of the RTM step on real data: std of terrestrial/airborne residuals with and without RTM.

    python scripts/check_rtm.py [--n 20000] [--nmax 2190]
Writes outputs/rtm_check.txt.
"""
import argparse, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pinngeoid import ggm                                              # noqa: E402
from pinngeoid.io.gravity import read_gravd, read_terrestrial          # noqa: E402
from pinngeoid.residuals import RefbField, airborne_residual, terrestrial_residual   # noqa: E402
from pinngeoid.rtm import RtmModel                                     # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=20000)
ap.add_argument("--nmax", type=int, default=2190)
a = ap.parse_args()
raw = ROOT / "data" / "raw"
lines = []
def say(s): print(s); lines.append(s)

t = time.time()
terr, air = read_terrestrial(raw / "Colorado_gravity_data.dat"), read_gravd(raw / "GRAVD_ms05_median_debiased_1hz.txt")
print(terr.columns.tolist(), air.columns.tolist(), len(terr), len(air))
rng = np.random.default_rng(0)
terr = terr.iloc[rng.choice(len(terr), min(a.n, len(terr)), replace=False)]
air = air.iloc[rng.choice(len(air), min(a.n, len(air)), replace=False)]
g = ggm.read_gfc(raw / "xGEOID17RefB.gfc")
lats = np.arange(34.5, 40.51, 0.1); lons = np.arange(249.0, 259.51, 0.1)
hmax = max(float(air["h_ell"].max()), 5000.0) + 50
heights = np.arange(500.0, hmax + 250, 250.0)
field = RefbField.build(g, lats, lons, heights, nmax=a.nmax)
say(f"REFB field built ({len(heights)} levels, nmax={a.nmax}) in {time.time()-t:.0f} s")
m = RtmModel.from_dem(raw / "Colorado_dem.grd")
for name, df, fn, kind in (("terrestrial", terr, terrestrial_residual, "t"), ("airborne", air, airborne_residual, "a")):
    h = df["h_ortho"].to_numpy() if kind == "t" else df["h_ell"].to_numpy()
    r0 = fn(field, df["lat"].to_numpy(), df["lon"].to_numpy(), h, df["g_mgal"].to_numpy())
    r1 = fn(field, df["lat"].to_numpy(), df["lon"].to_numpy(), h, df["g_mgal"].to_numpy(), rtm=m)
    r0, r1 = (x[0] if isinstance(x, tuple) else x for x in (r0, r1))
    say(f"{name:12s} n={len(df)}  residual std without RTM {np.nanstd(r0):.2f} mGal, with RTM {np.nanstd(r1):.2f} mGal "
        f"(mean {np.nanmean(r0):+.2f} -> {np.nanmean(r1):+.2f})")
(ROOT / "outputs").mkdir(exist_ok=True)
(ROOT / "outputs" / "rtm_check.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
