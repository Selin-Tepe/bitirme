"""Residual terrain model (RTM) effect on gravity and on the disturbing potential.

RTM masses are the prisms between the actual topography and a smooth reference surface (moving mean of the
DEM over ``ref_window_arcmin``, roughly the resolution of the reference field, EGM d/o 2190 ~ 5'). Prisms above
the reference surface have density +rho, prisms below it -rho.

Harmonic-continuation correction: at points below the reference surface (valleys, stations on the terrain) the REFB
synthesis is a downward continuation, so -4 pi G rho (Href - H), with Href at the station, is added (see effects).

Sign / unit conventions (all SI):
    V      potential of the RTM masses at the point  [m^2 s^-2]   (T_RTM = V, to be ADDED back at restore)
    gz     vertical attraction, positive downward    [m s^-2]     (gz = -dV/dr; a hill beside/below gives gz > 0)
    disturbance-type effect  (airborne points):   dg_RTM = gz
    anomaly-type effect      (terrestrial points): Dg_RTM = gz - 2 V / r      (same relation as Dg = -dT/dr - 2T/r)
    height-anomaly effect:   zeta_RTM = V / gamma

Residual observation = observed - REFB - RTM  (remove);  restore adds ``zeta_RTM`` back.

Method (numba, prange over points): three nested block sizes tile the area exactly: 1' blocks beyond ``r_mid_m``,
15'' blocks between ``r_near_m`` and ``r_mid_m``, original 3'' cells inside ``r_near_m`` (cell membership is decided
by the block centre distance), out to ``r_far_m``. Prisms are Nagy (2000) closed forms; blocks farther than
``POINT_MASS_FACTOR`` block sizes use a point mass. Earth curvature enters as the drop s^2/(2R) of each
block below the tangent plane of the computation point; the tilt of prism axes (s/R <= 0.01) is neglected.
Mass beyond the DEM edge is not modelled (truncation near the border of 35-40N, 250-258E).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numba import njit, prange
from scipy.ndimage import uniform_filter

from . import conventions as C

log = logging.getLogger(__name__)

G_NEWTON = 6.67430e-11        # [m^3 kg^-1 s^-2] (CODATA 2018)
RHO_CRUST = 2670.0            # [kg m^-3]
R_EARTH = 6371000.0           # mean radius for the planar-prism geometry [m]
POINT_MASS_FACTOR = 6.0       # block farther than this many block sizes -> point mass
EPS_M = 1e-6                  # coordinate guard against Nagy-formula singularities [m]
N_GEOID_DEFAULT_M = -18.0     # approx Colorado geoid height used only to turn h_ell into a DEM-compatible height


@dataclass(frozen=True)
class RtmConfig:
    rho: float = RHO_CRUST
    ref_window_arcmin: float = 7.5   # chosen on terrestrial-gravity residual std (5'..20' tried), not on GSVS17
    r_near_m: float = 3000.0
    r_mid_m: float = 15000.0
    r_far_m: float = 60000.0
    n_geoid_m: float = N_GEOID_DEFAULT_M


# ---------------------------------------------------------------- prism kernels
@njit(cache=True)
def _guard(v):
    if abs(v) < EPS_M:
        return EPS_M if v >= 0 else -EPS_M
    return v


@njit(cache=True)
def _prism(x1, x2, y1, y2, z1, z2):
    """Nagy prism with unit density: returns (gz, V) / G. z positive down, point at origin."""
    gz = 0.0
    v = 0.0
    for i in range(2):
        x = _guard(x1 if i == 0 else x2)
        for j in range(2):
            y = _guard(y1 if j == 0 else y2)
            for k in range(2):
                z = _guard(z1 if k == 0 else z2)
                r = np.sqrt(x * x + y * y + z * z)
                mu = -1.0 if (i + j + k) % 2 == 0 else 1.0     # corner sign; gz needs the opposite one (z down)
                gz -= mu * (x * np.log(max(y + r, 1e-300)) + y * np.log(max(x + r, 1e-300))
                            - z * np.arctan(x * y / (z * r)))
                v += mu * (x * y * np.log(max(z + r, 1e-300)) + y * z * np.log(max(x + r, 1e-300))
                           + z * x * np.log(max(y + r, 1e-300))
                           - 0.5 * x * x * np.arctan(y * z / (x * r))
                           - 0.5 * y * y * np.arctan(x * z / (y * r))
                           - 0.5 * z * z * np.arctan(x * y / (z * r)))
    return gz, v


@njit(cache=True)
def _slab(dx, dy, wx, wy, z1, z2, rho):
    """(gz, V) of a prism of density rho between depths z1 < z2 (point mass when far)."""
    s = np.sqrt(dx * dx + dy * dy)
    zc = 0.5 * (z1 + z2)
    dist = np.sqrt(s * s + zc * zc)
    if dist > POINT_MASS_FACTOR * max(wx, wy, z2 - z1):
        m = rho * (z2 - z1) * wx * wy
        return G_NEWTON * m * zc / dist ** 3, G_NEWTON * m / dist
    gz, v = _prism(dx - 0.5 * wx, dx + 0.5 * wx, dy - 0.5 * wy, dy + 0.5 * wy, z1, z2)
    return G_NEWTON * rho * gz, G_NEWTON * rho * v


@njit(cache=True)
def _block(dx, dy, wx, wy, zdown_ref, thick, rho, curv):
    """(gz, V) of one block. zdown_ref: depth of the reference surface below the point (+down) on the tangent plane.
    thick: signed thickness (topography - reference) [m]; curv: s^2/(2R) drop of the block below the tangent plane.

    Only the signed RTM prism between reference surface and topography. The harmonic-continuation correction is a
    property of the station, not of each block: see RtmModel.effects.
    """
    za = zdown_ref + curv                 # reference surface depth below the point's level (negative = above it)
    if thick == 0.0:
        return 0.0, 0.0
    zb = za - thick                       # topography surface (higher => smaller depth)
    sgn = 1.0 if thick > 0 else -1.0
    return _slab(dx, dy, wx, wy, min(za, zb), max(za, zb), sgn * rho)


@njit(cache=True)
def _cell_geom(plat, plon, clat, clon, deg_m):
    dy = (clat - plat) * deg_m
    dx = (clon - plon) * deg_m * np.cos(np.radians(clat))
    return dx, dy


@njit(cache=True, parallel=True)
def _kernel(plat, plon, hp, lat0, lon0, d0, t0, r0, t1, r1, t2, r2, rho, rn, rm, rf):
    """lat0/lon0: coordinates of node [0,0] of the 3'' grid (south-west), d0: spacing [deg].
    Level k arrays hold block means; block (I,J) of level 1 covers nodes 5I..5I+4, level 2 nodes 20I..20I+19."""
    n = plat.shape[0]
    gz_out = np.zeros(n)
    v_out = np.zeros(n)
    deg_m = R_EARTH * np.pi / 180.0
    d1 = 5 * d0
    d2 = 20 * d0
    n2i, n2j = t2.shape
    for p in prange(n):
        la, lo, h = plat[p], plon[p], hp[p]
        # index window on level 2 (block centre of block I is lat0 + (20 I + 9.5) d0)
        win_lat = int(rf / (deg_m * d2)) + 2
        win_lon = int(rf / (deg_m * d2 * np.cos(np.radians(la)))) + 2
        ic = int((la - lat0) / d2)
        jc = int((lo - lon0) / d2)
        gz = 0.0
        v = 0.0
        for I in range(max(ic - win_lat, 0), min(ic + win_lat + 1, n2i)):
            clat2 = lat0 + (20 * I + 9.5) * d0
            for J in range(max(jc - win_lon, 0), min(jc + win_lon + 1, n2j)):
                clon2 = lon0 + (20 * J + 9.5) * d0
                dx, dy = _cell_geom(la, lo, clat2, clon2, deg_m)
                s = np.sqrt(dx * dx + dy * dy)
                if s > rf:
                    continue
                if s >= rm:
                    g_, v_ = _block(dx, dy, d2 * deg_m * np.cos(np.radians(clat2)), d2 * deg_m,
                                    h - r2[I, J], t2[I, J], rho, s * s / (2 * R_EARTH))
                    gz += g_
                    v += v_
                    continue
                for i1 in range(4 * I, 4 * I + 4):
                    clat1 = lat0 + (5 * i1 + 2.0) * d0
                    for j1 in range(4 * J, 4 * J + 4):
                        clon1 = lon0 + (5 * j1 + 2.0) * d0
                        dx, dy = _cell_geom(la, lo, clat1, clon1, deg_m)
                        s = np.sqrt(dx * dx + dy * dy)
                        if s >= rn:
                            g_, v_ = _block(dx, dy, d1 * deg_m * np.cos(np.radians(clat1)), d1 * deg_m,
                                            h - r1[i1, j1], t1[i1, j1], rho, s * s / (2 * R_EARTH))
                            gz += g_
                            v += v_
                            continue
                        for i0 in range(5 * i1, 5 * i1 + 5):
                            clat0 = lat0 + i0 * d0
                            for j0 in range(5 * j1, 5 * j1 + 5):
                                clon0 = lon0 + j0 * d0
                                dx, dy = _cell_geom(la, lo, clat0, clon0, deg_m)
                                s = np.sqrt(dx * dx + dy * dy)
                                g_, v_ = _block(dx, dy, d0 * deg_m * np.cos(np.radians(clat0)), d0 * deg_m,
                                                h - r0[i0, j0], t0[i0, j0], rho, s * s / (2 * R_EARTH))
                                gz += g_
                                v += v_
        gz_out[p] = gz
        v_out[p] = v
    return gz_out, v_out


# ---------------------------------------------------------------- DEM handling
def read_dem_grd(path: str | Path) -> tuple[np.ndarray, float, float, float]:
    """Read the project's ASCII DEM (header: lat_min lat_max lon_min lon_max dlat dlon; rows north -> south).

    Returns (Z[south->north, west->east] float32 in m, lat_min, lon_min, spacing_deg). Node-registered grid.
    """
    with open(path, "rb", buffering=0) as f:
        head = f.readline().split()
        f.readline()
        z = np.fromfile(f, sep=" ", dtype=np.float32)
    lat_min, lat_max, lon_min, lon_max = (float(v) for v in head[:4])
    d = 1.0 / 1200.0          # header rounds to 0.00083333; the grid is exactly 3 arcsec
    nlat = int(round((lat_max - lat_min) / d)) + 1
    nlon = int(round((lon_max - lon_min) / d)) + 1
    if z.size != nlat * nlon:
        raise ValueError(f"DEM: {z.size} values, expected {nlat}x{nlon}")
    return z.reshape(nlat, nlon)[::-1].copy(), lat_min, lon_min, d


def _block_mean(a: np.ndarray, k: int) -> np.ndarray:
    ni, nj = a.shape[0] // k, a.shape[1] // k
    return a[: ni * k, : nj * k].reshape(ni, k, nj, k).mean(axis=(1, 3), dtype=np.float64).astype(np.float32)


class RtmModel:
    def __init__(self, z: np.ndarray, lat_min: float, lon_min: float, d: float, cfg: RtmConfig = RtmConfig()):
        self.cfg, self.lat0, self.lon0, self.d = cfg, lat_min, lon_min, d
        win = int(round(cfg.ref_window_arcmin * 60.0 / 3.0)) | 1          # odd number of 3'' cells
        ref = uniform_filter(z.astype(np.float32), size=win, mode="nearest")
        n2i, n2j = (z.shape[0] - 1) // 20, (z.shape[1] - 1) // 20            # whole 1' blocks (drop the last node row/col)
        ni, nj = 20 * n2i, 20 * n2j
        t0 = (z - ref)[:ni, :nj]
        r0 = ref[:ni, :nj]
        self._arr = (np.ascontiguousarray(t0), np.ascontiguousarray(r0),
                     _block_mean(t0, 5), _block_mean(r0, 5), _block_mean(t0, 20), _block_mean(r0, 20))
        self.z_std_m = float(t0.std())
        log.info("RTM built: %dx%d cells, residual height std %.1f m", ni, nj, self.z_std_m)

    @classmethod
    def from_dem(cls, path: str | Path, cfg: RtmConfig = RtmConfig()) -> "RtmModel":
        z, lat_min, lon_min, d = read_dem_grd(path)
        return cls(z, lat_min, lon_min, d, cfg)

    def _heights(self, h, height):
        h = np.asarray(h, float)
        if height == "ellipsoidal":
            return h - self.cfg.n_geoid_m
        if height == "orthometric":
            return h
        raise ValueError("height must be 'ellipsoidal' or 'orthometric'")

    def station_height(self, lat, lon, H) -> np.ndarray:
        """Orthometric height at which to evaluate a station standing on the ground: the surveyed H, but never
        below the DEM (bilinear) at its position, which would bury the station inside the model masses."""
        t0, r0 = self._arr[0], self._arr[1]
        x = (np.atleast_1d(np.asarray(lat, float)) - self.lat0) / self.d
        y = (np.mod(np.atleast_1d(np.asarray(lon, float)), 360.0) - self.lon0) / self.d
        i = np.clip(np.floor(x).astype(int), 0, t0.shape[0] - 2); j = np.clip(np.floor(y).astype(int), 0, t0.shape[1] - 2)
        u = np.clip(x - i, 0.0, 1.0); v = np.clip(y - j, 0.0, 1.0)
        z = lambda a, b: t0[a, b].astype(float) + r0[a, b]
        ground = ((1 - u) * (1 - v) * z(i, j) + u * (1 - v) * z(i + 1, j)
                  + (1 - u) * v * z(i, j + 1) + u * v * z(i + 1, j + 1))
        return np.maximum(np.asarray(H, float), ground)

    def effects(self, lat, lon, h, height: str = "ellipsoidal") -> tuple[np.ndarray, np.ndarray]:
        """Return (gz [m s^-2], V [m^2 s^-2]) at the points. lon may be 0..360 or -180..180."""
        lat = np.atleast_1d(np.asarray(lat, float))
        lon = np.mod(np.atleast_1d(np.asarray(lon, float)), 360.0)
        hp = np.atleast_1d(self._heights(h, height))
        if not (lat.shape == lon.shape == hp.shape):
            raise ValueError("lat, lon, h must have the same shape")
        c = self.cfg
        t0, r0, t1, r1, t2, r2 = self._arr
        gz, v = _kernel(lat, lon, hp, self.lat0, self.lon0, self.d, t0, r0, t1, r1, t2, r2,
                        c.rho, c.r_near_m, c.r_mid_m, c.r_far_m)
        # Harmonic-continuation correction (Forsberg 1984): a station below the reference surface AT ITS OWN
        # LOCATION gets twice the attraction of the reference plate above it, -4 pi G rho (Href - H).
        i = np.clip(np.round((lat - self.lat0) / self.d).astype(int), 0, r0.shape[0] - 1)
        j = np.clip(np.round((lon - self.lon0) / self.d).astype(int), 0, r0.shape[1] - 1)
        d = np.maximum(r0[i, j] - hp, 0.0)
        gz = gz - 4.0 * np.pi * G_NEWTON * c.rho * d
        # Matching potential term: integrating the gravity correction from the station up to the reference surface
        # (where it vanishes), dV/dh = -gz  =>  dV = -2 pi G rho d^2. It is ~2.6 cm of zeta at d = 500 m and ~6.6 cm at
        # d = 800 m (deep valleys under a smooth reference surface), so it is NOT negligible at GSVS17 mountain stations.
        v = v - 2.0 * np.pi * G_NEWTON * c.rho * d * d
        return gz, v

    def gravity(self, lat, lon, h_ell, kind: str = "disturbance", height: str = "ellipsoidal") -> np.ndarray:
        """RTM effect on gravity [m s^-2]; kind 'disturbance' (airborne) or 'anomaly' (terrestrial)."""
        gz, v = self.effects(lat, lon, h_ell, height)
        if kind == "disturbance":
            return gz
        if kind == "anomaly":
            return gz - 2.0 * v / (R_EARTH + self._heights(h_ell, height))
        raise ValueError("kind must be 'disturbance' or 'anomaly'")

    def potential(self, lat, lon, h_ell, height: str = "ellipsoidal") -> np.ndarray:
        """RTM effect on the disturbing potential T [m^2 s^-2]."""
        return self.effects(lat, lon, h_ell, height)[1]

    def zeta(self, lat, lon, h_ell, height: str = "ellipsoidal") -> np.ndarray:
        """RTM effect on the height anomaly [m] = V / gamma (added back at restore)."""
        v = self.potential(lat, lon, h_ell, height)
        return v / C.normal_gravity_at_height(np.asarray(lat, float), np.asarray(self._heights(h_ell, height), float))
