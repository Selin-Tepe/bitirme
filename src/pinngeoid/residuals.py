"""'Remove' step: REFB field cache with 3-D interpolation, and residual gravity observations.

Terrestrial points give the gravity anomaly (Molodensky: g_P - gamma at the telluroid, height h - zeta),
airborne points give the gravity disturbance (g_P - gamma_P at the same point). All values in mGal.

The terrestrial file only has orthometric heights; the ellipsoidal height is approximated as
h = H + zeta_REFB. The error (decimetres) changes gamma by < 0.05 mGal; it is an approximation
recorded in the output, not hidden.
"""
import numpy as np
from scipy.interpolate import RegularGridInterpolator

from . import conventions as C
from . import ggm


class RefbField:
    """T and dT/dr of the reference model on (height, lat, lon) levels, interpolated trilinearly."""

    def __init__(self, heights, lats, lons, T, dT, tide_system):
        self.heights, self.lats, self.lons = (np.asarray(v, float) for v in (heights, lats, lons))
        self.tide_system = tide_system
        kw = dict(bounds_error=True)
        self._T = RegularGridInterpolator((self.heights, self.lats, self.lons), T, **kw)
        self._dT = RegularGridInterpolator((self.heights, self.lats, self.lons), dT, **kw)
        self._raw = (T, dT)

    @classmethod
    def build(cls, g, lats, lons, heights, nmax=None):
        T = np.empty((len(heights), len(lats), len(lons))); dT = np.empty_like(T)
        for i, h in enumerate(heights):
            T[i], dT[i] = ggm.synthesize_grid(g, lats, lons, h, nmax=nmax)
        return cls(heights, lats, lons, T, dT, g.tide_system)

    def save(self, path):
        np.savez_compressed(path, heights=self.heights, lats=self.lats, lons=self.lons,
                            T=self._raw[0], dT=self._raw[1], tide_system=self.tide_system)

    @classmethod
    def load(cls, path):
        z = np.load(path, allow_pickle=False)
        return cls(z["heights"], z["lats"], z["lons"], z["T"], z["dT"], str(z["tide_system"]))

    def eval(self, lat, lon, h):
        lon = np.asarray(lon, float)
        if self.lons.min() >= 0:                       # field stored in 0..360, readers wrap to -180..180
            lon = np.mod(lon, 360.0)
        pts = np.column_stack([np.asarray(h, float), np.asarray(lat, float), lon])
        return self._T(pts), self._dT(pts)


def _gamma_h(lat, h):
    return C.normal_gravity_at_height(lat, h)


def zeta_reference(field, lat, lon, H):
    """Bruns height anomaly of the reference field at the point (orthometric H used as first height)."""
    T, _ = field.eval(lat, lon, H)
    return T / _gamma_h(lat, np.asarray(H, float))


def terrestrial_residual(field, lat, lon, H, g_mgal, rtm=None):
    """Residual gravity anomaly [mGal] = observed anomaly - reference anomaly [- RTM anomaly effect].

    ``rtm``: optional :class:`pinngeoid.rtm.RtmModel`; its anomaly-type effect at the telluroid height is removed.
    Also returns the ellipsoidal height used."""
    lat, lon, H = (np.asarray(v, float) for v in (lat, lon, H))
    zeta = zeta_reference(field, lat, lon, H)
    h = H + zeta
    T, dTdr = field.eval(lat, lon, h)
    r = _geocentric_r(lat, h)
    ref_anom = (-dTdr - 2.0 * T / r) / C.MGAL
    gamma_telluroid = _gamma_h(lat, h - zeta)             # = gamma at H* ~ H
    obs_anom = np.asarray(g_mgal, float) - gamma_telluroid / C.MGAL
    res = obs_anom - ref_anom
    if rtm is not None:
        # the station stands on the (orthometric) DEM: use its surveyed height, not h_ell minus a constant geoid
        res = res - rtm.gravity(lat, lon, rtm.station_height(lat, lon, H), kind="anomaly", height="orthometric") / C.MGAL
    return res, h


def airborne_residual(field, lat, lon, h, g_mgal, rtm=None):
    """Residual gravity disturbance [mGal] = observed disturbance - reference disturbance [- RTM disturbance effect]."""
    lat, lon, h = (np.asarray(v, float) for v in (lat, lon, h))
    _, dTdr = field.eval(lat, lon, h)
    ref_dist = -dTdr / C.MGAL
    obs_dist = np.asarray(g_mgal, float) - _gamma_h(lat, h) / C.MGAL
    res = obs_dist - ref_dist
    if rtm is not None:
        res = res - rtm.gravity(lat, lon, h, kind="disturbance") / C.MGAL
    return res


def rtm_zeta_restore(rtm, lat, lon, h):
    """RTM height-anomaly term [m] to ADD back at the restore step (zero if no RTM was used)."""
    return np.zeros_like(np.asarray(h, float)) if rtm is None else rtm.zeta(lat, lon, h)


def _geocentric_r(lat, h):
    from .coords import geodetic_to_ecef
    x, y, z = geodetic_to_ecef(lat, np.zeros_like(lat), h)
    return np.sqrt(x * x + y * y + z * z)
