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


class _FakeRtm:
    """Constant effects: anomaly 2 mGal, disturbance 3 mGal, zeta 1 cm."""
    def gravity(self, lat, lon, h, kind="disturbance", height="ellipsoidal"):
        self.last = (np.array(h), kind, height)
        return np.full(np.shape(h), (2.0 if kind == "anomaly" else 3.0) * C.MGAL)

    def station_height(self, lat, lon, H):
        return np.asarray(H, float) + 1.0

    def zeta(self, lat, lon, h):
        return np.full(np.shape(h), 0.01)


def test_rtm_is_subtracted_from_residuals_and_restored():
    from pinngeoid.residuals import rtm_zeta_restore
    g, f = _field()
    lat = np.array([37.0, 38.0]); lon = np.array([253.0, 254.0]); H = np.array([2000.0, 2500.0])
    obs = np.array([979000.0, 979100.0])
    r0, _ = terrestrial_residual(f, lat, lon, H, obs)
    r1, _ = terrestrial_residual(f, lat, lon, H, obs, rtm=_FakeRtm())
    assert np.allclose(r0 - r1, 2.0)
    ha = np.array([5000.0, 5200.0])
    a0 = airborne_residual(f, lat, lon, ha, obs)
    a1 = airborne_residual(f, lat, lon, ha, obs, rtm=_FakeRtm())
    assert np.allclose(a0 - a1, 3.0)
    assert np.allclose(rtm_zeta_restore(_FakeRtm(), lat, lon, H), 0.01)
    assert np.allclose(rtm_zeta_restore(None, lat, lon, H), 0.0)


def test_rtm_gets_the_surveyed_orthometric_height_of_terrestrial_stations():
    """A station stands ON the DEM, which is orthometric. Converting h_ell back with a constant geoid height put
    stations metres inside or above the terrain and gave a position-dependent bias of the terrestrial residuals."""
    g, f = _field()
    lat = np.array([37.0, 38.0]); lon = np.array([253.0, 254.0]); H = np.array([2000.0, 2500.0])
    rtm = _FakeRtm()
    terrestrial_residual(f, lat, lon, H, np.array([979000.0, 979100.0]), rtm=rtm)
    h_used, kind, height = rtm.last
    assert kind == "anomaly" and height == "orthometric" and np.allclose(h_used, H + 1.0)   # via rtm.station_height


def test_survey_groups_number_large_surveys_by_size_and_mark_the_rest():
    from pinngeoid.surveys import assign_groups
    sv = np.array([7] * 5 + [3] * 3 + [9] * 1 + [-1] * 2)
    terr = np.array([True] * 9 + [False] * 2)
    out = np.zeros(11, bool); out[0] = True                      # an outlier does not count towards survey size
    g = assign_groups(sv, terr, out, min_points=3)
    assert list(g) == [0, 0, 0, 0, 0, 1, 1, 1, -1, -2, -2]       # survey 7 keeps 4 points, survey 3 has 3, survey 9 is small
