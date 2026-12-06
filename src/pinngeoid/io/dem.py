"""DEM in DTU/GRAVSOFT text format (Colorado_dem.grd): header 'lat0 lat1 lon0 lon1 dlat dlon', then rows
north -> south, west -> east, integer metres (orthometric). Coarsened to block maxima for collocation."""
import numpy as np
from scipy.interpolate import RegularGridInterpolator


def read_dem(path):
    with open(path, "r") as f:
        head = f.readline().split()
        lat0, lat1, lon0, lon1, dlat, dlon = (float(v) for v in head[:6])
        vals = np.fromstring(f.read(), dtype=np.float64, sep=" ")
    n_lat_nodes = int(round((lat1 - lat0) / dlat)) + 1
    n_lon_nodes = int(round((lon1 - lon0) / dlon)) + 1
    if vals.size == n_lat_nodes * n_lon_nodes:             # node-registered
        nlat, nlon = n_lat_nodes, n_lon_nodes
        lat, lon = np.linspace(lat0, lat1, nlat), np.linspace(lon0, lon1, nlon)
    elif vals.size == (n_lat_nodes - 1) * (n_lon_nodes - 1):   # cell-centre registered
        nlat, nlon = n_lat_nodes - 1, n_lon_nodes - 1
        lat = lat0 + dlat / 2 + dlat * np.arange(nlat)
        lon = lon0 + dlon / 2 + dlon * np.arange(nlon)
    else:
        raise ValueError(f"{path}: {vals.size} values fit neither a node nor a cell-centred grid")
    z = vals.reshape(nlat, nlon)[::-1]                       # file is north -> south; store south -> north
    return lat, lon, z


def coarsen_max(lat, lon, z, k):
    """Block maximum over k x k cells (edges trimmed)."""
    nl, no = (z.shape[0] // k) * k, (z.shape[1] // k) * k
    zb = z[:nl, :no].reshape(nl // k, k, no // k, k).max(axis=(1, 3))
    return lat[:nl].reshape(-1, k).mean(axis=1), lon[:no].reshape(-1, k).mean(axis=1), zb


class TerrainCeiling:
    """h_lo(lat, lon): coarse block-max terrain height (orthometric) -> lower bound for collocation."""

    def __init__(self, lat, lon, z):
        self._f = RegularGridInterpolator((lat, lon), z, bounds_error=False, fill_value=None)

    def __call__(self, lat, lon):
        return self._f(np.column_stack([lat, lon]))
