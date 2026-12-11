import numpy as np
import torch

from pinngeoid import conventions as C
from pinngeoid.models.mlp import PotentialNet
from pinngeoid.predictors import NetPredictor


class _Field:
    tide_system = "zero_tide"

    def eval(self, lat, lon, h):
        t = 40.0 + 0.001 * np.asarray(h) + 0.5 * (np.asarray(lat) - 37)       # arbitrary smooth T_REFB [m^2/s^2]
        return t, None


def test_zero_output_net_reproduces_reference_only_zeta():
    """A T=0 network must give exactly (T_REFB / gamma) + RTM: the restore path adds nothing of its own."""
    centre = np.array([-1.2e6, -4.8e6, 3.9e6])
    net = PotentialNet(np.zeros(3), [4e5] * 3, fourier_sigma=2.0, output_scale=10.0, seed=3).double()
    lat, lon, h = np.array([36.5, 38.2]), np.array([251.0, 255.5]), np.array([1800.0, 2600.0])
    rtm = lambda la, lo, hh: np.array([0.01, -0.02])
    got = NetPredictor(net, centre, _Field(), rtm_zeta=rtm).zeta(lat, lon, h)
    want = _Field().eval(lat, lon, h)[0] / C.normal_gravity_at_height(lat, h) + rtm(lat, lon, h)
    assert np.allclose(got, want, atol=1e-12)
