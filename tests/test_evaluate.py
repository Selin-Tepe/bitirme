import numpy as np
import pandas as pd
from pinngeoid.evaluate import evaluate, append_results
from pinngeoid.isg import IsgGrid
from pinngeoid.predictors import GridPredictor


def _validation(n=60):
    rng = np.random.default_rng(3)
    lat = rng.uniform(36.2, 38.8, n); lon = rng.uniform(251.2, 255.8, n)
    # observed height anomaly is linear in lat/lon, so bilinear sampling reproduces it exactly
    zeta = 0.5 * lat - 0.2 * lon + 3.0
    return pd.DataFrame({"cluster": "T", "lat": lat, "lon": lon, "h_ell": 2000.0, "zeta_obs": zeta})


def _grid(offset):
    lat = np.linspace(36.0, 39.0, 91); lon = np.linspace(251.0, 256.0, 151)
    vals = 0.5 * lat[:, None] - 0.2 * lon[None, :] + 3.0 + offset
    return IsgGrid(lat=lat, lon=lon, values=vals, header={"tide system": "zero-tide"})


def test_constant_offset_gives_zero_std_and_reports_mean():
    r = evaluate(GridPredictor(_grid(0.87), "Q", "const"), _validation(), "T")
    assert r["std_m"] < 1e-9
    assert abs(r["mean_m"] - 0.87) < 1e-9
    assert r["n"] == 60 and r["n_missing"] == 0
    assert all(rms < 1e-6 for _, _, rms in r["slope_rms_mm_per_km"])


def test_points_outside_grid_are_counted_not_dropped_silently():
    v = _validation(); v.loc[0, "lat"] = 45.0
    r = evaluate(GridPredictor(_grid(0.0), "Q", "g"), v, "T")
    assert r["n_missing"] == 1 and r["n"] == 59


def test_geoid_grid_refuses_zeta():
    import pytest
    with pytest.raises(NotImplementedError):
        GridPredictor(_grid(0.0), "G", "g").zeta([37.0], [253.0])


def test_results_are_appended(tmp_path):
    p = tmp_path / "results.parquet"
    r = evaluate(GridPredictor(_grid(0.0), "Q", "g"), _validation(), "T")
    r["slope_rms_mm_per_km"] = str(r["slope_rms_mm_per_km"])
    append_results(p, [r]); df = append_results(p, [r])
    assert len(df) == 2 and "commit" in df
