"""Acceptance gate, step 1: evaluate the classical quasi-geoid grids on the historical GPS/levelling
marks with the SAME evaluate() that will later score the networks. Appends to outputs/results.parquet.

    python scripts/evaluate_classical.py
(GSVS17 is added once its workbook layout has been inspected.)
"""
from pathlib import Path
import sys

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pinngeoid.evaluate import append_results, evaluate      # noqa: E402
from pinngeoid.io.gpsbm import read_gpsbm                      # noqa: E402
from pinngeoid.predictors import GridPredictor                 # noqa: E402


def main():
    cfg = yaml.safe_load(open(ROOT / "configs" / "data_sources.yaml"))
    raw = ROOT / "data" / "raw"
    val = read_gpsbm(raw / Path(cfg["validation"]["historical_gps_leveling"]["url"]).name)
    rows = []
    for name, urls in cfg["comparison_models"].items():
        grid = GridPredictor.from_file(raw / Path(urls["Q"]).name, "Q", name)
        r = evaluate(grid, val, "GPSBM")
        r["slope_rms_mm_per_km"] = str(r["slope_rms_mm_per_km"])
        r.update(arch="", seed=-1, n_points=-1, ellipsoid=grid.ellipsoid)
        rows.append(r)
    df = append_results(ROOT / "outputs" / "results.parquet", rows)
    cols = ["model", "cluster", "std_m", "mean_m", "n", "n_missing", "tide_system", "ellipsoid"]
    pd.set_option("display.width", 200)
    print(df[cols].tail(len(rows)).to_string(index=False))


if __name__ == "__main__":
    main()
