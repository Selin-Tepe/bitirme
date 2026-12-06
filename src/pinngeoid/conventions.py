"""All geodetic constants and tide-system conventions live here and nowhere else."""
import numpy as np

# GRS80 (defining constants)
A = 6378137.0                      # semi-major axis [m]
F = 1.0 / 298.257222101            # flattening
GM = 3.986005e14                   # [m^3 s^-2]
OMEGA = 7292115e-11                # [rad s^-1]
E2 = F * (2.0 - F)                 # first eccentricity squared
B = A * (1.0 - F)
GAMMA_E = 9.7803267715             # normal gravity at equator [m s^-2]
GAMMA_P = 9.8321863685             # normal gravity at the poles [m s^-2]
K_SOMIGLIANA = (B * GAMMA_P - A * GAMMA_E) / (A * GAMMA_E)
MGAL = 1e-5                        # 1 mGal in m s^-2

TIDE_SYSTEMS = ("tide-free", "mean-tide", "zero-tide")
_K2 = 0.3                          # nominal Love number used in the IERS/ISG conventions


def normal_gravity(lat_deg):
    """Somigliana formula on the ellipsoid [m s^-2]."""
    s2 = np.sin(np.radians(lat_deg)) ** 2
    return GAMMA_E * (1.0 + K_SOMIGLIANA * s2) / np.sqrt(1.0 - E2 * s2)


def normal_gravity_at_height(lat_deg, h):
    """Normal gravity at ellipsoidal height h [m] (first+second order free-air reduction)."""
    s2 = np.sin(np.radians(lat_deg)) ** 2
    m = OMEGA ** 2 * A ** 2 * B / GM
    g0 = normal_gravity(lat_deg)
    return g0 * (1.0 - 2.0 / A * (1.0 + F + m - 2.0 * F * s2) * h + 3.0 / A ** 2 * h ** 2)


def tide_correction_zeta(lat_deg, from_system, to_system):
    """Offset [m] to ADD to a height anomaly when changing tide system.

    NOT IMPLEMENTED for differing systems on purpose: the coefficients (permanent-tide term
    with Love numbers k, h) could not be verified from a primary source in this project, and a
    wrong constant would silently tilt every comparison. Same-system conversion is the identity.
    Implement here (and only here) from Makinen & Ihde (2008) / IERS Conventions 2010 sect. 7.1.1
    if the acceptance gate shows a latitude-dependent tilt between models and GSVS17.
    """
    for s in (from_system, to_system):
        if s not in TIDE_SYSTEMS:
            raise ValueError(f"unknown tide system {s!r}")
    if from_system == to_system:
        return np.zeros_like(np.asarray(lat_deg, float))
    raise NotImplementedError(
        f"tide conversion {from_system} -> {to_system} needs a verified formula; see docstring")
