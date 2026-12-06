import numpy as np
from pinngeoid import conventions as C
from pinngeoid import ggm
from pinngeoid.residuals import RefbField, terrestrial_residual, airborne_residual, zeta_reference, _gamma_h
from test_ggm import _model


def _field():
    g = _model(40, seed=7)
    g.cnm[0, 0] = C.GM / g.gm
    lats = np.linspace(34.8, 40.2, 28); lons = np.linspace(249.8, 258.2, 43)
    heights = np.linspace(1000.0, 7000.0, 25)
    return g, RefbField.build(g, lats, lons, heights)


def test_levels_interpolate_to_direct_synthesis():
    g, f = _field()
    rng = np.random.default_rng(2)
    lat = rng.uniform(35.2, 39.8, 20); lon = rng.uniform(250.3, 257.7, 20); h = rng.uniform(1100, 6900, 20)
    T, dT = f.eval(lat, lon, h)
    d = ggm.synthesize(g, lat, lon, h)
    assert np.abs(T - d["T"]).max() < 1e-3 * np.abs(d["T"]).max()
    assert np.abs(dT - d["dTdr"]).max() < 2e-3 * np.abs(d["dTdr"]).max()


def test_consistent_gravity_gives_zero_residual():
    """Observations manufactured from the same field give residual ~0 (units and plumbing)."""
    g, f = _field()
    rng = np.random.default_rng(5)
    lat = rng.uniform(35.5, 39.5, 30); lon = rng.uniform(251.0, 257.0, 30); H = rng.uniform(1500, 3500, 30)
    zeta = zeta_reference(f, lat, lon, H); h = H + zeta
    T, dT = f.eval(lat, lon, h)
    from pinngeoid.residuals import _geocentric_r
    r = _geocentric_r(lat, h)
    g_obs_t = (_gamma_h(lat, H) + (-dT - 2 * T / r)) / C.MGAL
    res, h_used = terrestrial_residual(f, lat, lon, H, g_obs_t)
    assert np.abs(res).max() < 1e-6 and np.allclose(h_used, h)
    ha = rng.uniform(4000, 6000, 30)
    _, dTa = f.eval(lat, lon, ha)
    g_obs_a = (_gamma_h(lat, ha) + (-dTa)) / C.MGAL
    assert np.abs(airborne_residual(f, lat, lon, ha, g_obs_a)).max() < 1e-6


def test_field_roundtrip(tmp_path):
    g, f = _field()
    f.save(tmp_path / "f.npz"); f2 = RefbField.load(tmp_path / "f.npz")
    a = f.eval([37.0], [253.0], [3000.0]); b = f2.eval([37.0], [253.0], [3000.0])
    assert np.allclose(a, b) and f2.tide_system == g.tide_system
