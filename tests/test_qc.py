import numpy as np
from pinngeoid.qc import local_outliers


def test_flags_isolated_spikes_but_not_smooth_large_signal():
    rng = np.random.default_rng(0)
    n = 30000
    lat = rng.uniform(35, 40, n); lon = rng.uniform(250, 258, n)
    v = 50 * np.sin(lat) * np.cos(lon) + rng.normal(0, 1.0, n)      # large but smooth, noise 1
    spikes = rng.choice(n, 15, replace=False)
    v[spikes] += rng.choice([-1, 1], 15) * 60
    f = local_outliers(lat, lon, v)
    assert f[spikes].mean() > 0.9                                      # nearly all spikes caught
    assert f.sum() < 15 + 0.003 * n                                     # few false positives
