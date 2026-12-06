"""Spherical-harmonic synthesis of the disturbing potential T and its radial derivative from an
ICGEM `.gfc` global model (REFB). Pure numpy, no pyshtools.

Conventions
-----------
* fully normalised coefficients, geodetic (4*pi) normalisation, positions geocentric (r, colat, lon);
* T = V_model - U_normal where U_normal is represented by the GRS80 even zonal coefficients
  (the centrifugal terms of W and U cancel in T);
* tide system is taken from the file header and recorded on the result, never converted here.

Numerics: the fully-normalised Legendre functions are built by the standard column recursion
(Holmes & Featherstone 2002) in plain double precision. That is safe only while sin(colat)**nmax
stays far from underflow; `synthesize` checks this and refuses to run otherwise (Colorado: colat
50-55 deg, sin >= 0.76, 0.76**2190 ~ 1e-259).
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import conventions as C
from .coords import geodetic_to_ecef

J2_GRS80 = 108263e-8                       # dynamical form factor of the GRS80 ellipsoid


def grs80_zonal_J(n2max=4):
    """J_2n for the GRS80 level ellipsoid, n = 1..n2max (Heiskanen & Moritz 2-92)."""
    e2 = C.E2
    out = []
    for n in range(1, n2max + 1):
        out.append((-1) ** (n + 1) * 3.0 * e2 ** n / ((2 * n + 1) * (2 * n + 3))
                   * (1.0 - n + 5.0 * n * J2_GRS80 / e2))
    return np.array(out)


@dataclass
class Gfc:
    name: str
    gm: float
    radius: float
    nmax: int
    tide_system: str
    cnm: np.ndarray        # [nmax+1, nmax+1], index [n, m]
    snm: np.ndarray


def read_gfc(path, nmax=None):
    header, rows, in_data = {}, [], False
    with open(path, "r", errors="replace") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            if not in_data:
                if s.lower().startswith("end_of_head"):
                    in_data = True
                    continue
                parts = s.split(None, 1)
                if len(parts) == 2:
                    header[parts[0].lower()] = parts[1].strip()
            else:
                p = s.split()
                if p[0].lower() in ("gfc", "gfct"):
                    rows.append((int(p[1]), int(p[2]), float(p[3].replace("D", "E")), float(p[4].replace("D", "E"))))
    if not in_data or not rows:
        raise ValueError(f"{path}: not an ICGEM gfc file (no end_of_head / coefficient lines)")
    norm = header.get("norm", "fully_normalized").lower()
    if "fully" not in norm:
        raise ValueError(f"unsupported normalisation {norm!r}")
    n_file = max(r[0] for r in rows)
    n = n_file if nmax is None else min(nmax, n_file)
    c = np.zeros((n + 1, n + 1)); s_ = np.zeros((n + 1, n + 1))
    for (nn, mm, cc, ss) in rows:
        if nn <= n:
            c[nn, mm] = cc; s_[nn, mm] = ss
    if c[0, 0] == 0.0:
        # xGEOID17RefB (and other ICGEM files) list C00 = 0 meaning 'central term omitted'; the monopole is GM/r, i.e.
        # C00 = 1. Left at 0 the synthesis returns T = -GM/r (zeta ~ -6.4e6 m) on real data.
        c[0, 0] = 1.0
    return Gfc(name=header.get("modelname", "?"), gm=float(header["earth_gravity_constant"].replace("D", "E")),
               radius=float(header["radius"].replace("D", "E")), nmax=n,
               tide_system=header.get("tide_system", "unknown").replace("_", "-"), cnm=c, snm=s_)


def disturbing_coefficients(g: Gfc):
    """Delta C, S such that T = (GM_model/r) sum (a/r)^n (dC cos + dS sin) P  (GRS80 zonals removed)."""
    dc = g.cnm.copy()
    ds = g.snm.copy()
    dc[0, 0] -= C.GM / g.gm                                    # monopole mismatch (datum-like offset)
    J = grs80_zonal_J(4)
    for k, j2n in enumerate(J, start=1):
        n = 2 * k
        if n <= g.nmax:
            cbar = -j2n / np.sqrt(4 * k + 1)
            dc[n, 0] -= (C.GM / g.gm) * (C.A / g.radius) ** n * cbar
    return dc, ds


def legendre_check_sum(colat_rad, nmax):
    """Addition-theorem check helper: returns sum_m Pbar_nm^2 for each n (should equal 2n+1)."""
    out = np.zeros(nmax + 1)
    for n, p in _legendre_rows(np.atleast_1d(colat_rad), nmax):
        out[n] = (p[0] ** 2).sum()
    return out


def _legendre_rows(colat, nmax):
    """Yield (n, P_n[points, n+1]) for n = 0..nmax."""
    t, u = np.cos(colat), np.sin(colat)
    npts = len(colat)
    pmm = np.zeros((npts, nmax + 1))
    pmm[:, 0] = 1.0
    if nmax >= 1:
        pmm[:, 1] = np.sqrt(3.0) * u
    for m in range(2, nmax + 1):
        pmm[:, m] = np.sqrt((2.0 * m + 1.0) / (2.0 * m)) * u * pmm[:, m - 1]
    p1 = np.zeros((npts, nmax + 1)); p2 = np.zeros((npts, nmax + 1))
    m_all = np.arange(nmax + 1, dtype=float)
    for n in range(nmax + 1):
        cur = np.zeros((npts, nmax + 1))
        if n == 0:
            cur[:, 0] = 1.0
        elif n == 1:
            cur[:, 0] = np.sqrt(3.0) * t
            cur[:, 1] = pmm[:, 1]
        else:
            m = m_all[:n]
            a = np.sqrt((4.0 * n * n - 1.0) / (n * n - m * m))
            b = np.sqrt((2.0 * n + 1.0) * (n + m - 1.0) * (n - m - 1.0) / ((2.0 * n - 3.0) * (n * n - m * m)))
            cur[:, :n] = a * t[:, None] * p1[:, :n] - b * p2[:, :n]
            cur[:, n] = pmm[:, n]
        yield n, cur[:, :n + 1]
        p2, p1 = p1, cur


def harmonic_sums(colat_rad, r, dc, ds, a, nmax=None):
    """Per-order sums for T and dT/dr: returns (TA, TB, DA, DB), each [points, nmax+1].

    T      = (GM/r)    * sum_m [TA_m cos(m lon) + TB_m sin(m lon)]
    dT/dr  = -(GM/r^2) * sum_m [DA_m cos(m lon) + DB_m sin(m lon)]
    """
    nmax = dc.shape[0] - 1 if nmax is None else nmax
    colat_rad = np.asarray(colat_rad, float); r = np.asarray(r, float)
    if np.sin(colat_rad).min() ** nmax < 1e-280:
        raise ValueError("sin(colatitude)**nmax underflows: plain-double Legendre recursion is not safe here")
    npts = len(colat_rad)
    ta = np.zeros((npts, nmax + 1)); tb = np.zeros_like(ta); da = np.zeros_like(ta); db = np.zeros_like(ta)
    ratio = a / r
    k = np.ones(npts)
    for n, p in _legendre_rows(colat_rad, nmax):
        if n > 0:
            k = k * ratio
        c = dc[n, :n + 1]; s = ds[n, :n + 1]
        w = k[:, None] * p
        ta[:, :n + 1] += w * c; tb[:, :n + 1] += w * s
        da[:, :n + 1] += (n + 1.0) * w * c; db[:, :n + 1] += (n + 1.0) * w * s
    return ta, tb, da, db


def synthesize(g: Gfc, lat, lon, h, nmax=None, batch=2000):
    """Disturbing potential T [m^2/s^2], dT/dr [m/s^2] at geodetic points (lat, lon deg, h m).

    Positions are converted to geocentric (r, colat); returns dict with T, dTdr and r.
    """
    nmax = g.nmax if nmax is None else min(nmax, g.nmax)
    dc, ds = disturbing_coefficients(g)
    dc, ds = dc[:nmax + 1, :nmax + 1], ds[:nmax + 1, :nmax + 1]
    lat = np.atleast_1d(np.asarray(lat, float)); lon = np.atleast_1d(np.asarray(lon, float))
    h = np.broadcast_to(np.asarray(h, float), lat.shape)
    x, y, z = geodetic_to_ecef(lat, lon, h)
    r = np.sqrt(x * x + y * y + z * z)
    colat = np.arccos(z / r)
    lam = np.arctan2(y, x)
    m = np.arange(nmax + 1)
    T = np.empty(len(lat)); dT = np.empty(len(lat))
    for i in range(0, len(lat), batch):
        sl = slice(i, i + batch)
        ta, tb, da, db = harmonic_sums(colat[sl], r[sl], dc, ds, g.radius, nmax)
        cm, sm = np.cos(np.outer(lam[sl], m)), np.sin(np.outer(lam[sl], m))
        T[sl] = g.gm / r[sl] * (ta * cm + tb * sm).sum(axis=1)
        dT[sl] = -g.gm / r[sl] ** 2 * (da * cm + db * sm).sum(axis=1)
    return {"T": T, "dTdr": dT, "r": r, "tide_system": g.tide_system}


def synthesize_grid(g: Gfc, lats, lons, h, nmax=None, batch=250):
    """T and dT/dr on a regular lat/lon grid at constant ellipsoidal height h [m].

    Rings share r and colat, so the expensive Legendre sums are done once per latitude and the
    longitude dependence is a single matrix product. Returns arrays [nlat, nlon].
    """
    nmax = g.nmax if nmax is None else min(nmax, g.nmax)
    dc, ds = disturbing_coefficients(g)
    dc, ds = dc[:nmax + 1, :nmax + 1], ds[:nmax + 1, :nmax + 1]
    lats = np.asarray(lats, float); lons = np.asarray(lons, float)
    x, y, z = geodetic_to_ecef(lats, np.zeros_like(lats), np.full_like(lats, float(h)))
    r = np.sqrt(x * x + y * y + z * z)
    colat = np.arccos(z / r)
    # geodetic lon equals geocentric lon, so the lon dependence is the same for every ring
    m = np.arange(nmax + 1)
    cm, sm = np.cos(np.outer(np.radians(lons), m)), np.sin(np.outer(np.radians(lons), m))
    T = np.empty((len(lats), len(lons))); dT = np.empty_like(T)
    for i in range(0, len(lats), batch):
        sl = slice(i, i + batch)
        ta, tb, da, db = harmonic_sums(colat[sl], r[sl], dc, ds, g.radius, nmax)
        T[sl] = (g.gm / r[sl])[:, None] * (ta @ cm.T + tb @ sm.T)
        dT[sl] = (-g.gm / r[sl] ** 2)[:, None] * (da @ cm.T + db @ sm.T)
    return T, dT
