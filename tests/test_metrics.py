import numpy as np
from pinngeoid.metrics import std_after_mean_removal, slope_rms, haversine_matrix_km

def test_std_removes_datum_offset():
    rng = np.random.default_rng(0)
    d = 0.87 + 0.02 * rng.standard_normal(5000)
    s, m, n = std_after_mean_removal(d)
    assert abs(m - 0.87) < 1e-3 and abs(s - 0.02) < 1e-3 and n == 5000

def test_slope_rms_linear_tilt():
    lat = np.linspace(38, 39, 20); lon = np.full(20, 255.0)
    D = haversine_matrix_km(lat, lon)
    diff = 1e-3 * D[0]                  # tilt of exactly 1 mm/km
    out = slope_rms(diff, D, [0, 200])
    assert abs(out[0][2] - 1.0) < 1e-6
