"""Re-score already trained networks after a change of the RTM restore term only (no retraining, no selection).

    python scripts/rescore_restore.py --processed e6c4 --tag FINALe6c4
"""
import argparse, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from pinngeoid.evaluate import append_results, evaluate, git_commit   # noqa: E402
from pinngeoid.io.gsvs import read_gsvs17                             # noqa: E402
from pinngeoid.pipeline import pick_device                            # noqa: E402
from make_figures import load_net, run_dir                            # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--processed", default="e6c4"); ap.add_argument("--tag", default="FINALe6c4")
ap.add_argument("--device", default=None); a = ap.parse_args()
proc = ROOT / "data" / "processed" / a.processed; device = pick_device(a.device)
gs = read_gsvs17(ROOT / "data" / "raw" / "GSVS17_FieldData.xlsx")
rows = []
for mode, arch in (("pinn", "PINN"), ("ddn", "DDN")):
    for s in range(3):
        pred = load_net(run_dir(f"{arch}_*_s{s}_*{a.tag}_{mode}_s{s}_*"), proc, device)
        r = evaluate(pred, gs, "GSVS17", "zeta"); r["slope_rms_mm_per_km"] = str(r["slope_rms_mm_per_km"])
        r.update(model=f"{arch}_{a.tag}_s{s}_restore2", mode=mode, seed=s, status="ok", commit=git_commit(), processed=a.processed)
        rows.append(r); print(f"{r['model']}: GSVS17 zeta STD {100 * r['std_m']:.2f} cm", flush=True)
append_results(ROOT / "outputs" / "results.parquet", rows)
for mode in ("pinn", "ddn"):
    v = [100 * r["std_m"] for r in rows if r["mode"] == mode]; print(f"{mode}: {np.mean(v):.2f} +- {np.std(v, ddof=1):.2f} cm")
