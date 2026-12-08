"""Architecture A (plain MLP) and C (fixed random Fourier features + the same MLP).

Input is physical ECEF [m]. A fixed, non-learned affine map to roughly [-1, 1] is the first
layer. Output is the residual disturbing potential in physical units [m^2 s^-2] (output_scale).
"""
import copy
import math

import torch
from torch import nn

_ACT = {"tanh": nn.Tanh, "silu": nn.SiLU}


class PotentialNet(nn.Module):
    def __init__(self, centre, span, hidden=128, layers=4, activation="tanh",
                 fourier_sigma=None, fourier_features=64, output_scale=1.0, seed=0,
                 feat_shape=None, feat_box=None, abs_centre=None):
        super().__init__()
        if activation not in _ACT:
            raise ValueError(f"activation must be one of {sorted(_ACT)}: second derivatives of ReLU vanish")
        self.register_buffer("centre", torch.as_tensor(centre, dtype=torch.get_default_dtype()))
        self.register_buffer("span", torch.as_tensor(span, dtype=torch.get_default_dtype()))
        self.output_scale = float(output_scale)
        in_dim = 3
        # optional smooth local feature fields (terrain, local gravity mean) sampled differentiably at the
        # point's (lat, lon): fully consistent with autograd. feat_box = (lat0, lat1, lon0, lon1) in degrees.
        self.n_feat = 0
        if feat_shape is not None:
            self.register_buffer("feat_grid", torch.zeros(*feat_shape))
            self.register_buffer("feat_box", torch.as_tensor(feat_box, dtype=torch.float64))
            self.register_buffer("abs_centre", torch.as_tensor(abs_centre, dtype=torch.float64))
            self.n_feat = int(feat_shape[0])
            in_dim += self.n_feat
        if fourier_sigma is not None:
            gen = torch.Generator().manual_seed(seed)
            b = torch.randn(3, fourier_features, generator=gen) * float(fourier_sigma)
            self.register_buffer("B", b.to(torch.get_default_dtype()))
            in_dim = 2 * fourier_features + self.n_feat
        else:
            self.B = None
        dims = [in_dim] + [hidden] * layers
        mods = []
        for a, b_ in zip(dims[:-1], dims[1:]):
            mods += [nn.Linear(a, b_), _ACT[activation]()]
        mods.append(nn.Linear(dims[-1], 1))
        self.net = nn.Sequential(*mods)
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)
        # T = 0 at the start without shrinking the weights: subtract a frozen copy of the initial network.
        # (A random initial T has smooth, decimetre-to-metre height-anomaly components that gravity data,
        # which only constrain gradients of T, never remove.)
        self.net0 = copy.deepcopy(self.net)
        for q in self.net0.parameters():
            q.requires_grad_(False)

    def _features(self, xyz):
        a = xyz.double() + self.abs_centre
        r = a.norm(dim=1)
        lat_c = torch.asin(a[:, 2] / r)
        lat = torch.rad2deg(lat_c + 0.00669438 * torch.sin(lat_c) * torch.cos(lat_c))   # geocentric -> geodetic
        lon = torch.rad2deg(torch.atan2(a[:, 1], a[:, 0])) % 360.0
        H, W = self.feat_grid.shape[1:]
        fy = ((lat - self.feat_box[0]) / (self.feat_box[1] - self.feat_box[0]) * (H - 1)).clamp(0, H - 1 - 1e-6)
        fx = ((lon - self.feat_box[2]) / (self.feat_box[3] - self.feat_box[2]) * (W - 1)).clamp(0, W - 1 - 1e-6)
        i0 = fy.detach().floor().long(); j0 = fx.detach().floor().long()
        wy = (fy - i0).to(self.feat_grid.dtype)[:, None]; wx = (fx - j0).to(self.feat_grid.dtype)[:, None]
        G = self.feat_grid.permute(1, 2, 0)                      # [H, W, C]; manual bilinear (grid_sample has no double backward)
        return ((1 - wy) * (1 - wx) * G[i0, j0] + (1 - wy) * wx * G[i0, j0 + 1]
                + wy * (1 - wx) * G[i0 + 1, j0] + wy * wx * G[i0 + 1, j0 + 1])

    def forward(self, xyz):
        u = (xyz - self.centre) / self.span
        extra = self._features(xyz) if self.n_feat else None
        if self.B is not None:
            p = 2.0 * math.pi * (u @ self.B)
            u = torch.cat([torch.sin(p), torch.cos(p)], dim=1)
        if extra is not None:
            u = torch.cat([u, extra], dim=1)
        return self.output_scale * (self.net(u) - self.net0(u))
