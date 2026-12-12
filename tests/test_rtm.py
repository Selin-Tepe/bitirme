import numpy as np
import pytest

from pinngeoid import rtm
from pinngeoid.rtm import RtmConfig, RtmModel, _block, _prism


def test_prism_matches_point_mass_far_away():
    # unit cube of density rho, centre 5 km east and 2 km below the point
    a, rho = 100.0, 2670.0
    cx, cz = 5000.0, 2000.0
    gz, v = _prism(cx - a / 2, cx + a / 2, -a / 2, a / 2, cz - a / 2, cz + a / 2)
    m = rho * a ** 3
    r = np.hypot(cx, cz)
    assert rtm.G_NEWTON * rho * gz == pytest.approx(rtm.G_NEWTON * m * cz / r ** 3, rel=1e-3)
    assert rtm.G_NEWTON * rho * v == pytest.approx(rtm.G_NEWTON * m / r, rel=1e-3)


def test_signs_mass_below_point_pulls_down():
    gz_h, v_h = _block(300.0, 0.0, 90.0, 90.0, 200.0, +50.0, 2670.0, 0.0)
    gz_v, v_v = _block(300.0, 0.0, 90.0, 90.0, 200.0, -50.0, 2670.0, 0.0)
    assert gz_h > 0 and v_h > 0
    assert gz_v < 0 and v_v < 0
    assert gz_h == pytest.approx(-gz_v, rel=0.05)


def test_point_mass_branch_matches_prism():
    # block 1 km away (> 6 block sizes -> point mass), thick 10 m, point 200 m above the reference
    gz, v = _block(1000.0, 0.0, 90.0, 90.0, 200.0, 10.0, 2670.0, 0.0)
    g_e, v_e = _prism(1000 - 45, 1000 + 45, -45, 45, 190.0, 200.0)
    assert gz == pytest.approx(rtm.G_NEWTON * 2670.0 * g_e, rel=1e-2)
    assert v == pytest.approx(rtm.G_NEWTON * 2670.0 * v_e, rel=1e-2)


def _synthetic(n2=8, seed=0):
    rng = np.random.default_rng(seed)
    n = 20 * n2 + 1
    ii, jj = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    z = 1500 + 150 * np.sin(ii / 17.0) * np.cos(jj / 23.0) + 20 * rng.standard_normal((n, n))
    return z.astype(np.float32)


def test_multiscale_tiling_matches_brute_force_fine_prisms():
    cfg = RtmConfig(ref_window_arcmin=1.0, r_near_m=1000.0, r_mid_m=3500.0, r_far_m=30000.0)
    z = _synthetic()
    m = RtmModel(z, 37.0, 253.0, 1 / 1200.0, cfg)
    lat = np.array([37.0 + 0.03, 37.0 + 0.06]); lon = np.array([253.0 + 0.04, 253.0 + 0.02])
    h = np.array([1700.0, 3000.0])
    gz, v = m.effects(lat, lon, h, height="orthometric")
    t0, r0 = m._arr[0], m._arr[1]
    deg_m = rtm.R_EARTH * np.pi / 180
    for p in range(2):
        gz_b = v_b = 0.0
        for i in range(t0.shape[0]):
            for j in range(t0.shape[1]):
                clat, clon = m.lat0 + i * m.d, m.lon0 + j * m.d
                dy = (clat - lat[p]) * deg_m
                dx = (clon - lon[p]) * deg_m * np.cos(np.radians(clat))
                s = np.hypot(dx, dy)
                g_, v_ = _block(dx, dy, m.d * deg_m * np.cos(np.radians(clat)), m.d * deg_m,
                                h[p] - r0[i, j], t0[i, j], cfg.rho, s * s / (2 * rtm.R_EARTH))
                gz_b += g_; v_b += v_
        assert gz[p] == pytest.approx(gz_b, rel=0.02, abs=2e-7)   # 0.02 mGal absolute floor
        assert v[p] == pytest.approx(v_b, rel=0.02, abs=1e-3)


def test_anomaly_kind_and_zeta_consistent():
    z = _synthetic()
    m = RtmModel(z, 37.0, 253.0, 1 / 1200.0, RtmConfig(ref_window_arcmin=1.0, r_near_m=1000, r_mid_m=3500, r_far_m=30000))
    lat, lon, h = np.array([37.05]), np.array([253.05]), np.array([1500.0])
    gz, v = m.effects(lat, lon, h)
    assert m.gravity(lat, lon, h, "disturbance") == pytest.approx(gz)
    assert m.gravity(lat, lon, h, "anomaly") == pytest.approx(gz - 2 * v / (rtm.R_EARTH + h + 18.0))
    assert m.zeta(lat, lon, h) == pytest.approx(v / 9.8, rel=0.01)
    with pytest.raises(ValueError):
        m.gravity(lat, lon, h, "bogus")


def test_point_below_flat_reference_surface_gets_continuation_correction():
    """Flat terrain = reference (no RTM prisms), point d below it: only the correction, 2 x (-2 pi G rho d)."""
    n = 20 * 40 + 1
    z = np.full((n, n), 1000.0, dtype=np.float32)
    m = RtmModel(z, 37.0, 253.0, 1 / 1200.0, RtmConfig(ref_window_arcmin=5.0, r_near_m=1000, r_mid_m=4000, r_far_m=10000))
    c = 400 / 1200.0
    gz, _ = m.effects([37.0 + c], [253.0 + c], [950.0], height="orthometric")
    expected = -4 * np.pi * rtm.G_NEWTON * rtm.RHO_CRUST * 50.0
    assert gz[0] == pytest.approx(expected, rel=0.03)
    gz_above, _ = m.effects([37.0 + c], [253.0 + c], [1050.0], height="orthometric")
    assert gz_above[0] == pytest.approx(0.0, abs=1e-9)


def test_distant_higher_reference_surface_adds_no_continuation_correction():
    """The continuation correction belongs to the reference mass ABOVE THE STATION (Forsberg 1984). With no
    residual terrain and the station on its own reference surface, higher ground far away must add nothing."""
    n = 20 * 40 + 1
    m = RtmModel(np.full((n, n), 1000.0, dtype=np.float32), 37.0, 253.0, 1 / 1200.0,
                 RtmConfig(ref_window_arcmin=5.0, r_near_m=1000, r_mid_m=4000, r_far_m=12000))
    t0, r0, t1, r1, t2, r2 = (a.copy() for a in m._arr)
    for ref, per_node in ((r0, 1), (r1, 5), (r2, 20)):          # plateau at 3000 m east of node column 500 (~7 km away)
        ref[:, 500 // per_node:] = 3000.0
    m._arr = (t0, r0, t1, r1, t2, r2)
    c = 400 / 1200.0
    gz, _ = m.effects([37.0 + c], [253.0 + c], [1000.0], height="orthometric")
    assert gz[0] == pytest.approx(0.0, abs=1e-7)                # 0.01 mGal


def test_continuation_plate_does_not_leak_into_potential():
    """Regression: the continuation correction must not add the (radius-dependent, metre-scale) plate potential."""
    n = 20 * 40 + 1
    z = np.full((n, n), 1000.0, dtype=np.float32)
    c = 400 / 1200.0
    vs = []
    for rf in (6000, 10000):
        m = RtmModel(z, 37.0, 253.0, 1 / 1200.0, RtmConfig(ref_window_arcmin=5.0, r_near_m=1000, r_mid_m=4000, r_far_m=rf))
        _, v = m.effects([37.0 + c], [253.0 + c], [950.0], height="orthometric")
        vs.append(v[0])
    assert abs(vs[0]) < 0.5 and abs(vs[1]) < 0.5       # m^2/s^2 (~5 cm); was tens before the fix


def test_station_height_never_puts_a_station_inside_the_terrain_model():
    d = 1.0 / 1200.0
    z = np.tile(np.linspace(1000.0, 1100.0, 201, dtype=np.float32), (201, 1))     # slopes up towards the east
    m = RtmModel(z, 37.0, 253.0, d)
    lat = np.array([37.05, 37.05]); lon = np.array([253.0 + 100.5 * d, 253.0 + 100.5 * d])
    ground = 1000.0 + 0.5 * 100.5
    h = m.station_height(lat, lon, np.array([ground - 7.0, ground + 7.0]))
    assert np.allclose(h, [ground, ground + 7.0], atol=0.01)
