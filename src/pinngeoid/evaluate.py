"""The only place where a Predictor meets observations. Appends rows to outputs/results.parquet."""
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from .metrics import haversine_matrix_km, slope_rms, std_after_mean_removal

SLOPE_BINS_KM = [0, 1, 2, 5, 10, 20, 50, 100, 200, 500]


def git_commit():
    """Short commit hash of the repo (+ '-dirty' if tracked files are modified). Works from any cwd and
    finds Git for Windows even when it is not on PATH."""
    import shutil
    from pathlib import Path
    root = Path(__file__).resolve().parents[2]
    exe = shutil.which("git") or r"C:\Program Files\Git\cmd\git.exe"
    try:
        run = lambda *a: subprocess.check_output([exe, *a], cwd=root, stderr=subprocess.DEVNULL, text=True).strip()
        h = run("rev-parse", "--short", "HEAD")
        return h + ("-dirty" if run("status", "--porcelain", "--untracked-files=no") else "")
    except Exception:
        return "unknown"


def common_support(preds_quantities, validation: pd.DataFrame):
    """Boolean mask of validation rows where EVERY (predictor, quantity) pair gives a finite value.

    Fair comparison needs identical points: grids with different extents otherwise score different subsets.
    """
    ok = np.ones(len(validation), bool)
    for pred, q in preds_quantities:
        f = getattr(pred, q)
        ok &= np.isfinite(np.asarray(f(validation["lat"].to_numpy(), validation["lon"].to_numpy(),
                                      validation["h_ell"].to_numpy()), float))
    return ok


def evaluate(pred, validation: pd.DataFrame, cluster: str, quantity: str = "zeta", subset=None):
    """Evaluate a Predictor on one validation cluster.

    validation needs columns lat, lon (same longitude convention as the data), h_ell and the
    observed `zeta_obs` [m]. Returns one metrics dict; the mean (datum offset) is reported, not hidden.
    """
    v = validation if "cluster" not in validation else validation[validation["cluster"] == cluster]
    if quantity not in ("zeta", "geoid"):
        raise ValueError("quantity must be 'zeta' or 'geoid'")
    if subset is not None:
        v = v[np.asarray(subset, bool)]
    obs = v["zeta_obs"] if quantity == "zeta" else v["N_obs"]
    model = np.asarray(getattr(pred, quantity)(v["lat"].to_numpy(), v["lon"].to_numpy(), v["h_ell"].to_numpy()), float)
    diff = model - obs.to_numpy()
    ok = np.isfinite(diff)
    std, mean, n = std_after_mean_removal(diff[ok])
    d_km = haversine_matrix_km(v["lat"].to_numpy()[ok], v["lon"].to_numpy()[ok])
    slopes = slope_rms(diff[ok], d_km, SLOPE_BINS_KM)
    return {
        "model": pred.name, "cluster": cluster, "quantity": quantity, "tide_system": getattr(pred, "tide_system", None),
        "std_m": std, "mean_m": mean, "n": n, "n_missing": int((~ok).sum()),
        "slope_rms_mm_per_km": [(lo, hi, r) for lo, hi, r, _ in slopes],
    }


def append_results(path, rows):
    """Append rows (list of dicts) to a parquet file; existing rows are kept.

    Safe for parallel workers (tune_sweep --workers 2): the read-modify-write is serialised by a file lock and the file is
    replaced atomically, so a concurrent reader/writer can never see a half-written parquet."""
    import os
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = pd.DataFrame(rows)
    new["commit"] = git_commit()
    lock = open(str(path) + ".lock", "w")
    try:
        try:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX)
        except ImportError:                                  # Windows: single worker assumed
            pass
        if path.exists():
            try:
                new = pd.concat([pd.read_parquet(path), new], ignore_index=True)
            except Exception as e:                           # damaged file: keep it aside, rebuild later from runs/*/metrics.json
                path.replace(path.with_suffix(".damaged.parquet"))
                print(f"results.parquet unreadable ({e!r}); moved aside")
        tmp = path.with_suffix(".tmp.parquet")
        new.to_parquet(tmp, index=False)
        os.replace(tmp, path)
    finally:
        lock.close()
    return new
