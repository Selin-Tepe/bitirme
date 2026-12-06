"""The only place where a Predictor meets observations. Appends rows to outputs/results.parquet."""
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from .metrics import haversine_matrix_km, slope_rms, std_after_mean_removal

SLOPE_BINS_KM = [0, 1, 2, 5, 10, 20, 50, 100, 200, 500]


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                       stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return "unknown"


def evaluate(pred, validation: pd.DataFrame, cluster: str, quantity: str = "zeta"):
    """Evaluate a Predictor on one validation cluster.

    validation needs columns lat, lon (same longitude convention as the data), h_ell and the
    observed `zeta_obs` [m]. Returns one metrics dict; the mean (datum offset) is reported, not hidden.
    """
    v = validation if "cluster" not in validation else validation[validation["cluster"] == cluster]
    if quantity != "zeta":
        raise NotImplementedError("only zeta is evaluated in the main comparison")
    model = np.asarray(pred.zeta(v["lat"].to_numpy(), v["lon"].to_numpy(), v["h_ell"].to_numpy()), float)
    diff = model - v["zeta_obs"].to_numpy()
    ok = np.isfinite(diff)
    std, mean, n = std_after_mean_removal(diff[ok])
    d_km = haversine_matrix_km(v["lat"].to_numpy()[ok], v["lon"].to_numpy()[ok])
    slopes = slope_rms(diff[ok], d_km, SLOPE_BINS_KM)
    return {
        "model": pred.name, "cluster": cluster, "tide_system": getattr(pred, "tide_system", None),
        "std_m": std, "mean_m": mean, "n": n, "n_missing": int((~ok).sum()),
        "slope_rms_mm_per_km": [(lo, hi, r) for lo, hi, r, _ in slopes],
    }


def append_results(path, rows):
    """Append rows (list of dicts) to a parquet file; existing rows are kept."""
    path = Path(path)
    new = pd.DataFrame(rows)
    new["commit"] = git_commit()
    if path.exists():
        new = pd.concat([pd.read_parquet(path), new], ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    new.to_parquet(path, index=False)
    return new
