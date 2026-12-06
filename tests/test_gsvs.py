import numpy as np
import pytest
from pinngeoid.io.gsvs import read_gsvs17, ortho_normal_separation
from pinngeoid import conventions as C


def _write(tmp_path, n=223, g_gal=979.30):
    import openpyxl
    wb = openpyxl.Workbook(); ws = wb.active; ws.title = "GSVS17 Data"
    ws.append(["hdr"] * 22)
    rng = np.random.default_rng(0)
    for i in range(n):
        lat = 37.0 + 0.01 * i; lon = 252.0 + 0.02 * i
        ws.append([i + 1, f"S{i}", f"P{i}", i, 300 - i, 1.0, 75.0, 1.0, 75.0, lat, lon, 2000.0 + i, 2020.0 + i,
                   2020.005 + i, lat, lon, 2000.0, 1.0, -1.0, g_gal, -0.3, None])
    p = tmp_path / "g.xlsx"; wb.save(p); return p


def test_reader_and_derived_quantities(tmp_path):
    df = read_gsvs17(_write(tmp_path))
    assert len(df) == 223
    assert abs(df["N_obs"].iloc[0] - (2000.0 - 2020.0)) < 1e-9
    assert abs(df["g_mgal"].iloc[0] - 979300.0) < 1e-6
    assert np.allclose(df["zeta_obs"], df["N_obs"] - df["sep_N_minus_zeta"])
    assert abs((df["H_remmer"] - df["H_ngs"]).iloc[0] - 0.005) < 1e-9


def test_reader_rejects_wrong_station_count_and_units(tmp_path):
    with pytest.raises(ValueError):
        read_gsvs17(_write(tmp_path, n=100))
    with pytest.raises(ValueError):
        read_gsvs17(_write(tmp_path, g_gal=979300.0))


def test_separation_scale_and_sign_flag():
    lat, H = np.array([38.0]), np.array([3000.0])
    g = (C.normal_gravity_at_height(lat, H) / C.MGAL) - 150.0 + 0.1119 * H   # Bouguer anomaly ~ -150? check below
    s = ortho_normal_separation(lat, H, g)
    # dg_B = (g - gamma) - 0.1119 H = -150 mGal -> 3000 m * (-150/979000) = -0.46 m
    assert abs(s[0] + 0.4596) < 5e-3
    assert abs(ortho_normal_separation(lat, H, g, sign=-1.0)[0] - 0.4596) < 5e-3
