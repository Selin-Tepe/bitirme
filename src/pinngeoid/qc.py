"""Robust spatial outlier flags for gravity residuals. Uses only the gravity data themselves
(never GSVS17): a point is flagged when it departs from the median of its nearest neighbours by more
than n_sigma robust standard deviations of those neighbours."""
import numpy as np
from scipy.spatial import cKDTree


def local_outliers(lat, lon, values, k=20, n_sigma=6.0, min_scale=None):
    """Boolean flags. Coordinates are scaled to kilometres (equirectangular) so neighbours are metric.

    min_scale (same unit as values) keeps the test from flagging points in locally very quiet areas where
    the neighbour MAD is tiny; default = 10 % of the global robust scale.
    """
    lat, lon, v = (np.asarray(a, float) for a in (lat, lon, values))
    x = np.column_stack([lat * 111.2, lon * 111.2 * np.cos(np.radians(lat))])
    glob = 1.4826 * np.median(np.abs(v - np.median(v)))
    floor = 0.1 * glob if min_scale is None else min_scale
    tree = cKDTree(x)
    _, nn = tree.query(x, k=min(k + 1, len(v)))
    nb = v[nn[:, 1:]]                                       # exclude the point itself
    med = np.median(nb, axis=1)
    mad = 1.4826 * np.median(np.abs(nb - med[:, None]), axis=1)
    return np.abs(v - med) > n_sigma * np.maximum(mad, floor)
