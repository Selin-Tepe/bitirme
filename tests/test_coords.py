import numpy as np
from pinngeoid.coords import geodetic_to_ecef, ecef_to_geodetic, wrap_lon, Normaliser
from pinngeoid import conventions as C

def test_roundtrip_mm():
    rng = np.random.default_rng(1)
    lat = rng.uniform(35, 40, 2000); lon = rng.uniform(250, 258, 2000); h = rng.uniform(1000, 8000, 2000)
    x, y, z = geodetic_to_ecef(lat, lon, h)
    la, lo, hh = ecef_to_geodetic(x, y, z)
    x2, y2, z2 = geodetic_to_ecef(la, lo, hh)
    assert max(np.abs(x - x2).max(), np.abs(y - y2).max(), np.abs(z - z2).max()) < 1e-6
    assert np.abs(hh - h).max() < 1e-6

def test_known_point():
    x, y, z = geodetic_to_ecef(0.0, 0.0, 0.0)
    assert abs(x - C.A) < 1e-9 and abs(y) < 1e-9 and abs(z) < 1e-9
    x, y, z = geodetic_to_ecef(90.0, 0.0, 0.0)
    assert abs(z - C.B) < 1e-6

def test_wrap_lon():
    assert abs(wrap_lon(-105.0) - 255.0) < 1e-12
    assert abs(wrap_lon(255.0, "-180-180") + 105.0) < 1e-12

def test_normaliser_maps_into_unit_box():
    x, y, z = geodetic_to_ecef(np.array([35.0, 40.0]), np.array([250.0, 258.0]), np.array([1000.0, 5000.0]))
    n = Normaliser.from_points(x, y, z)
    for v, c, h in ((x, n.centre[0], n.half[0]), (y, n.centre[1], n.half[1]), (z, n.centre[2], n.half[2])):
        assert np.all(np.abs((v - c) / h) <= 1.0)

def test_normal_gravity_values():
    assert abs(C.normal_gravity(0.0) - C.GAMMA_E) < 1e-9
    assert abs(C.normal_gravity(90.0) - C.GAMMA_P) < 1e-7
    g = C.normal_gravity_at_height(38.0, 0.0)
    assert abs(g - C.normal_gravity(38.0)) < 1e-12
    assert 0.29e-5 < (C.normal_gravity(38.0) - C.normal_gravity_at_height(38.0, 1000.0)) / 1000.0 < 0.32e-5  # ~3.08 mGal/km

def test_tide_identity_and_unverified_conversion_refuses():
    import pytest
    assert np.all(C.tide_correction_zeta(np.array([36.0, 39.0]), "zero-tide", "zero-tide") == 0.0)
    with pytest.raises(NotImplementedError):
        C.tide_correction_zeta(38.0, "tide-free", "zero-tide")
    with pytest.raises(ValueError):
        C.tide_correction_zeta(38.0, "foo", "zero-tide")
