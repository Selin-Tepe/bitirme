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
                 fourier_sigma=None, fourier_features=64, output_scale=1.0, seed=0):
        super().__init__()
        if activation not in _ACT:
            raise ValueError(f"activation must be one of {sorted(_ACT)}: second derivatives of ReLU vanish")
        self.register_buffer("centre", torch.as_tensor(centre, dtype=torch.get_default_dtype()))
        self.register_buffer("span", torch.as_tensor(span, dtype=torch.get_default_dtype()))
        self.output_scale = float(output_scale)
        in_dim = 3
        if fourier_sigma is not None:
            gen = torch.Generator().manual_seed(seed)
            b = torch.randn(3, fourier_features, generator=gen) * float(fourier_sigma)
            self.register_buffer("B", b.to(torch.get_default_dtype()))
            in_dim = 2 * fourier_features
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

    def forward(self, xyz):
        u = (xyz - self.centre) / self.span
        if self.B is not None:
            p = 2.0 * math.pi * (u @ self.B)
            u = torch.cat([torch.sin(p), torch.cos(p)], dim=1)
        return self.output_scale * (self.net(u) - self.net0(u))
