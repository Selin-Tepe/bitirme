import numpy as np
import pytest
import torch
from pinngeoid import conventions as C
from pinngeoid.coords import geodetic_to_ecef
from pinngeoid.physics import potential_derivatives, gravity_terms
from pinngeoid.models.mlp import PotentialNet

torch.set_default_dtype(torch.float64)


class PointMass(torch.nn.Module):
    def __init__(self, x0=(0.0, 0.0, 0.0)):
        super().__init__()
        self.register_buffer("x0", torch.tensor(x0))
    def forward(self, x):
        return (C.GM / (x - self.x0).norm(dim=1)).unsqueeze(1)


def _points(n=50):
    rng = np.random.default_rng(0)
    lat = rng.uniform(35, 40, n); lon = rng.uniform(250, 258, n); h = rng.uniform(1500, 6000, n)
    return torch.tensor(np.column_stack(geodetic_to_ecef(lat, lon, h)))


def test_point_mass_laplacian_zero_and_analytic_gravity():
    xyz = _points()
    t, g, lap = potential_derivatives(PointMass(), xyz)
    scale = C.GM / xyz.norm(dim=1) ** 3                   # size of each second-derivative term
    assert torch.all(lap.abs() < 1e-9 * scale)
    dist, anom = gravity_terms(t, g, xyz)
    r = xyz.norm(dim=1)
    # T = GM/r: dT/dr = -GM/r^2, so disturbance = +GM/r^2 and anomaly = GM/r^2 - 2GM/r^2 = -GM/r^2
    assert torch.allclose(dist, C.GM / r ** 2, rtol=1e-10)
    assert torch.allclose(anom, -C.GM / r ** 2, rtol=1e-10)


def test_offset_point_mass_also_harmonic():
    xyz = _points()
    x0 = (xyz.mean(dim=0) - 2.0e5)           # source well inside the Earth, away from the origin
    t, g, lap = potential_derivatives(PointMass(tuple(x0.tolist())), xyz)
    d = (xyz - x0).norm(dim=1)
    assert torch.all(lap.abs() < 1e-9 * C.GM / d ** 3)


@pytest.mark.parametrize("sigma", [None, 2.0])
def test_net_laplacian_matches_finite_differences(sigma):
    torch.manual_seed(0)
    xyz = _points(8)
    centre, span = xyz.mean(dim=0), (xyz.max(dim=0).values - xyz.min(dim=0).values) / 2 * 1.2
    net = PotentialNet(centre, span, hidden=32, layers=3, fourier_sigma=sigma, fourier_features=16,
                       output_scale=1.0)
    _, _, lap = potential_derivatives(net, xyz)
    h = 50.0 * 1.0                                  # metres; central second differences
    fd = torch.zeros(len(xyz))
    with torch.no_grad():
        f0 = net(xyz).reshape(-1)
        for i in range(3):
            e = torch.zeros(3); e[i] = h
            fd += (net(xyz + e).reshape(-1) - 2 * f0 + net(xyz - e).reshape(-1)) / h ** 2
    assert torch.allclose(lap.detach(), fd, rtol=1e-3, atol=1e-6 * lap.abs().max().item())


def test_relu_rejected():
    with pytest.raises(ValueError):
        PotentialNet(torch.zeros(3), torch.ones(3), activation="relu")
