"""Validation metrics of the Colorado experiment: mean-removed STD and baseline-slope RMS."""
import numpy as np


def std_after_mean_removal(diff):
    """STD of (model - GNSS/levelling) after removing the mean (datum offset). NaNs ignored."""
    d = np.asarray(diff, float)
    d = d[np.isfinite(d)]
    return float(np.std(d, ddof=1)), float(np.mean(d)), int(d.size)


def slope_rms(diff, dist_km, bins_km):
    """RMS of difference slopes (mm/km) per baseline-length bin.

    diff: model-minus-observation at the marks (m); dist_km: pairwise distances;
    returns list of (lo, hi, rms_mm_per_km, npairs). Pairs are built from all i<j.
    """
    diff = np.asarray(diff, float)
    n = len(diff)
    i, j = np.triu_indices(n, 1)
    dd = np.abs(diff[i] - diff[j]) * 1e3          # mm
    L = dist_km[i, j]
    out = []
    for lo, hi in zip(bins_km[:-1], bins_km[1:]):
        m = (L >= lo) & (L < hi) & np.isfinite(dd)
        if m.any():
            out.append((lo, hi, float(np.sqrt(np.mean((dd[m] / L[m]) ** 2))), int(m.sum())))
    return out


def haversine_matrix_km(lat, lon, R=6371.0):
    la, lo = np.radians(lat)[:, None], np.radians(lon)[:, None]
    dla, dlo = la - la.T, lo - lo.T
    a = np.sin(dla / 2) ** 2 + np.cos(la) * np.cos(la.T) * np.sin(dlo / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(a))
