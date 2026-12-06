"""Geodetic <-> ECEF conversion (GRS80) and the fixed input normalisation of the network."""
import numpy as np

from . import conventions as C


def geodetic_to_ecef(lat_deg, lon_deg, h):
    lat, lon = np.radians(lat_deg), np.radians(lon_deg)
    n = C.A / np.sqrt(1.0 - C.E2 * np.sin(lat) ** 2)
    x = (n + h) * np.cos(lat) * np.cos(lon)
    y = (n + h) * np.cos(lat) * np.sin(lon)
    z = (n * (1.0 - C.E2) + h) * np.sin(lat)
    return x, y, z


def ecef_to_geodetic(x, y, z, iters=8):
    """Iterative inversion; converges to well below 1 mm in a few steps for h << a."""
    x, y, z = (np.asarray(v, float) for v in (x, y, z))
    lon = np.arctan2(y, x)
    p = np.hypot(x, y)
    lat = np.arctan2(z, p * (1.0 - C.E2))
    for _ in range(iters):
        n = C.A / np.sqrt(1.0 - C.E2 * np.sin(lat) ** 2)
        h = p / np.cos(lat) - n
        lat = np.arctan2(z, p * (1.0 - C.E2 * n / (n + h)))
    n = C.A / np.sqrt(1.0 - C.E2 * np.sin(lat) ** 2)
    h = p / np.cos(lat) - n
    return np.degrees(lat), np.degrees(lon), h


def wrap_lon(lon_deg, convention="0-360"):
    lon = np.asarray(lon_deg, float)
    return np.mod(lon, 360.0) if convention == "0-360" else (lon + 180.0) % 360.0 - 180.0


class Normaliser:
    """Fixed affine map  x_norm = (x - centre) / half_range  from region bounds (not learned)."""

    def __init__(self, xyz_min, xyz_max):
        self.centre = 0.5 * (np.asarray(xyz_min, float) + np.asarray(xyz_max, float))
        self.half = 0.5 * (np.asarray(xyz_max, float) - np.asarray(xyz_min, float))

    @classmethod
    def from_points(cls, x, y, z, pad=0.05):
        mn = np.array([np.min(x), np.min(y), np.min(z)])
        mx = np.array([np.max(x), np.max(y), np.max(z)])
        span = mx - mn
        return cls(mn - pad * span, mx + pad * span)
