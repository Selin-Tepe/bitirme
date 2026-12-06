import numpy as np
import pytest
from scipy.special import lpmv, factorial
from pinngeoid import conventions as C
from pinngeoid import ggm
from pinngeoid.coords import geodetic_to_ecef


def pbar_ref(n, m, t):
    """Fully normalised (4pi) associated Legendre function via scipy (Condon-Shortley phase removed)."""
    k = 1.0 if m == 0 else 2.0
    norm = np.sqrt(k * (2 * n + 1) * factorial(n - m) / factorial(n + m))
    return norm * (-1.0) ** m * lpmv(m, n, t)


def test_legendre_matches_scipy_and_addition_theorem():
    colat = np.radians([50.0, 52.5, 55.0])
    nmax = 40
    rows = dict(ggm._legendre_rows(colat, nmax))
    for n in (0, 1, 2, 5, 17, 40):
        for m in range(0, n + 1, max(1, n // 4)):
            assert np.allclose(rows[n][:, m], pbar_ref(n, m, np.cos(colat)), rtol=1e-9, atol=1e-12), (n, m)
    s = ggm.legendre_check_sum(colat[1], nmax)
    assert np.allclose(s, 2 * np.arange(nmax + 1) + 1, rtol=1e-10)


def test_grs80_zonals():
    J = ggm.grs80_zonal_J(4)
    assert abs(J[0] - 1.08263e-3) < 1e-12
    assert abs(J[1] - (-2.37091222e-6)) < 1e-10
    assert abs(J[2] - 6.08347e-9) < 1e-12


def _model(nmax, seed=0, gm=None, a=None):
    rng = np.random.default_rng(seed)
    c = np.zeros((nmax + 1, nmax + 1)); s = np.zeros_like(c)
    for n in range(2, nmax + 1):
        c[n, :n + 1] = rng.normal(0, 1e-6 / n ** 2, n + 1)
        s[n, 1:n + 1] = rng.normal(0, 1e-6 / n ** 2, n)
    return ggm.Gfc("synthetic", gm or C.GM, a or C.A, nmax, "tide-free", c, s)


def test_synthesis_matches_direct_sum():
    nmax = 25
    g = _model(nmax)
    g.cnm[0, 0] = C.GM / g.gm                    # so the monopole difference vanishes
    rng = np.random.default_rng(1)
    lat = rng.uniform(35, 40, 6); lon = rng.uniform(250, 258, 6); h = rng.uniform(1500, 4000, 6)
    out = ggm.synthesize(g, lat, lon, h)
    x, y, z = geodetic_to_ecef(lat, lon, h); r = np.sqrt(x * x + y * y + z * z)
    colat = np.arccos(z / r); lam = np.arctan2(y, x)
    dc, ds = ggm.disturbing_coefficients(g)
    T = np.zeros(6); dT = np.zeros(6)
    for n in range(0, nmax + 1):
        for m in range(0, n + 1):
            p = pbar_ref(n, m, np.cos(colat))
            ang = dc[n, m] * np.cos(m * lam) + ds[n, m] * np.sin(m * lam)
            T += C.GM / r * (C.A / r) ** n * ang * p
            dT += -C.GM / r ** 2 * (n + 1) * (C.A / r) ** n * ang * p
    assert np.allclose(out["T"], T, rtol=1e-9, atol=1e-9)
    assert np.allclose(out["dTdr"], dT, rtol=1e-9, atol=1e-15)


def test_zonal_term_analytic():
    g = _model(4); g.cnm[:] = 0; g.snm[:] = 0; g.cnm[0, 0] = C.GM / g.gm
    J = ggm.grs80_zonal_J(4)
    g.cnm[2, 0] = -J[0] / np.sqrt(5) + 1e-6          # GRS80 C20 plus 1e-6 anomaly
    g.cnm[4, 0] = -J[1] / np.sqrt(9)
    out = ggm.synthesize(g, [37.0], [253.0], [2000.0])
    x, y, z = geodetic_to_ecef(np.array([37.0]), np.array([253.0]), np.array([2000.0]))
    r = np.sqrt(x * x + y * y + z * z); tc = z / r
    expect = C.GM / r * (C.A / r) ** 2 * 1e-6 * np.sqrt(5.0) * (3 * tc ** 2 - 1) / 2
    assert np.allclose(out["T"], expect, rtol=1e-9)


def test_gfc_reader(tmp_path):
    p = tmp_path / "m.gfc"
    p.write_text("""product_type  gravity_field
modelname     testmodel
earth_gravity_constant 3.986004415E+14
radius        6.3781363E+06
max_degree    3
norm          fully_normalized
tide_system   tide_free
end_of_head ===
gfc    0    0  1.0  0.0  0 0
gfc    2    0 -4.8416E-04 0.0 0 0
gfc    2    1 1.0E-09 -2.0E-09 0 0
gfc    3    3 7.0E-07 1.4E-06 0 0
""")
    g = ggm.read_gfc(p)
    assert g.nmax == 3 and g.tide_system == "tide-free" and abs(g.gm - 3.986004415e14) < 1
    assert g.cnm[2, 1] == 1.0e-9 and g.snm[3, 3] == 1.4e-6


def test_refuses_when_legendre_underflows():
    g = _model(2190)
    with pytest.raises(ValueError):
        ggm.harmonic_sums(np.radians([5.0]), np.array([6.37e6]), g.cnm, g.snm, g.radius)


def test_grid_synthesis_equals_point_synthesis():
    g = _model(30, seed=4)
    lats = np.linspace(35.5, 39.5, 5); lons = np.linspace(251.0, 257.0, 7)
    T, dT = ggm.synthesize_grid(g, lats, lons, 2500.0)
    la, lo = np.meshgrid(lats, lons, indexing="ij")
    pts = ggm.synthesize(g, la.ravel(), lo.ravel(), 2500.0)
    assert np.allclose(T.ravel(), pts["T"], rtol=1e-10, atol=1e-10)
    assert np.allclose(dT.ravel(), pts["dTdr"], rtol=1e-10, atol=1e-16)


def test_read_gfc_sets_missing_monopole_to_one(tmp_path):
    from pinngeoid.ggm import read_gfc
    p = tmp_path / "m.gfc"
    p.write_text("modelname t\nearth_gravity_constant 3.986004415e+14\nradius 6.378136300e+06\nmax_degree 2\n"
                 "norm fully_normalized\ntide_system zero_tide\nend_of_head ====\n"
                 "gfc 0 0 0.0D+00 0.0D+00\ngfc 2 0 -4.84169455272D-04 0.0D+00\n", encoding="utf-8")
    g = read_gfc(p)
    assert g.cnm[0, 0] == 1.0
    assert g.cnm[2, 0] == -4.84169455272e-04
