"""Point-mass radial basis functions: a residual potential that satisfies Laplace's equation EXACTLY.

T(x) = sum_k c_k / |x - s_k|, sources s_k buried below the terrain. Fitting residual gravity is a linear
regularised least-squares problem (closely related to least-squares collocation). This is a classical method,
used here as a hard-constraint counterpart of the PINN. An optional unregularised constant absorbs a bias of
the terrestrial anomalies, which would otherwise be explained by a spurious level of T through -2T/r.
"""
import numpy as np

from . import coords


def ecef(lat, lon, h):
    return np.column_stack(coords.geodetic_to_ecef(lat, lon, h))


def source_grid(lat, lon, spacing, margin, depth, surface=None):
    """Sources on a lat/lon grid, `depth` metres below `surface(lat, lon)` (ellipsoidal height; default 0)."""
    la = np.arange(lat[0] - margin, lat[1] + margin + 1e-9, spacing)
    lo = np.arange(lon[0] - margin, lon[1] + margin + 1e-9, spacing)
    la, lo = (v.ravel() for v in np.meshgrid(la, lo, indexing="ij"))
    base = surface(la, lo) if surface is not None else 0.0
    return ecef(la, lo, base - depth)


def potential_matrix(x, src, xp=np):
    d = x[:, None, :] - src[None, :, :]
    return 1.0 / xp.sqrt((d * d).sum(2))


def gravity_matrix(x, src, terr, xp=np):
    """Rows: gravity disturbance -dT/dr, or anomaly -dT/dr - 2T/r where `terr` is true."""
    d = x[:, None, :] - src[None, :, :]
    inv = 1.0 / xp.sqrt((d * d).sum(2))
    r = xp.sqrt((x * x).sum(1))
    radial = (d * (x / r[:, None])[:, None, :]).sum(2)
    return radial * inv ** 3 - terr[:, None] * (2.0 / r[:, None]) * inv


def solve(x, terr, y, src, lam_rel, fit_bias=True):
    """Ridge solution. lam_rel is relative to the mean diagonal of the normal matrix. Returns (coef, bias)."""
    a = gravity_matrix(x, src, terr)
    if fit_bias:
        a = np.column_stack([a, terr.astype(float) * 1e-9])     # scaled to the size of the other columns
    n = a.T @ a
    m = src.shape[0]
    lam = lam_rel * np.trace(n[:m, :m]) / m
    n[np.arange(m), np.arange(m)] += lam
    c = np.linalg.solve(n, a.T @ y)
    return (c[:m], c[m] * 1e-9) if fit_bias else (c, 0.0)
