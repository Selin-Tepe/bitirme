import numpy as np

from pinngeoid import coords, rbf


def _obs(n, rng, h, kind):
    lat = rng.uniform(37.0, 39.0, n); lon = rng.uniform(253.0, 256.0, n)
    return lat, lon, np.full(n, h), np.full(n, kind == "terrestrial")


def test_design_matrix_matches_finite_difference_of_the_potential():
    src = rbf.ecef(np.array([38.0]), np.array([254.0]), np.array([-20000.0]))
    lat, lon, h = np.array([38.1]), np.array([254.2]), np.array([2000.0])
    x = rbf.ecef(lat, lon, h)
    r = np.linalg.norm(x, axis=1); rhat = x / r[:, None]
    t = lambda p: rbf.potential_matrix(p, src)[0, 0]
    dtdr = (t(x + 1.0 * rhat) - t(x - 1.0 * rhat)) / 2.0
    a_dist = rbf.gravity_matrix(x, src, np.array([False]))[0, 0]
    a_anom = rbf.gravity_matrix(x, src, np.array([True]))[0, 0]
    np.testing.assert_allclose(a_dist, -dtdr, rtol=1e-5)
    np.testing.assert_allclose(a_anom, -dtdr - 2 * t(x) / r[0], rtol=1e-5)


def test_recovers_potential_of_deep_masses_and_a_terrestrial_bias():
    rng = np.random.default_rng(0)
    true_src = rbf.ecef(rng.uniform(37.5, 38.5, 6), rng.uniform(253.7, 255.3, 6), np.full(6, -30000.0))
    c_true = rng.normal(0, 3e4, 6)                                   # T of about 1 m^2/s^2
    lt, ot, ht, tt = _obs(900, rng, 2000.0, "terrestrial")
    la, oa, ha, ta = _obs(500, rng, 6000.0, "airborne")
    lat, lon, h, terr = (np.concatenate(v) for v in ((lt, la), (ot, oa), (ht, ha), (tt, ta)))
    x = rbf.ecef(lat, lon, h)
    y = rbf.gravity_matrix(x, true_src, terr) @ c_true + 3e-5 * terr   # 3 mGal bias on terrestrial data
    src = rbf.source_grid((37.0, 39.0), (253.0, 256.0), spacing=0.2, margin=0.2, depth=30000.0)
    coef, bias = rbf.solve(x, terr, y, src, lam_rel=1e-8)
    assert abs(bias - 3e-5) < 3e-6
    q = rbf.ecef(np.full(20, 38.0), np.linspace(253.8, 255.2, 20), np.full(20, 2000.0))
    t_hat, t_ref = rbf.potential_matrix(q, src) @ coef, rbf.potential_matrix(q, true_src) @ c_true
    assert np.std(t_hat - t_ref) < 0.1 * np.std(t_ref)
