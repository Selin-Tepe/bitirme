"""Reader for ISG-format (International Service for the Geoid) grids, with bilinear sampling."""
from dataclasses import dataclass
import numpy as np
from scipy.interpolate import RegularGridInterpolator


@dataclass
class IsgGrid:
    lat: np.ndarray      # ascending, degrees
    lon: np.ndarray      # ascending, degrees (may be 0..360 or -180..180 as in file)
    values: np.ndarray   # shape (nlat, nlon), south -> north rows, NaN where nodata
    header: dict

    def sample(self, lat, lon):
        """Bilinear interpolation at points (degrees). Points outside the grid give NaN."""
        f = RegularGridInterpolator((self.lat, self.lon), self.values,
                                    bounds_error=False, fill_value=np.nan)
        lon = np.asarray(lon, float)
        if self.lon.min() >= 0:           # grid in 0..360
            lon = np.mod(lon, 360.0)
        return f(np.column_stack([np.asarray(lat, float), lon]))


def _num(s):
    return float(s.strip().split()[0])


def read_isg(path):
    header, rows, in_head = {}, [], False
    with open(path, "r", errors="replace") as f:
        for line in f:
            s = line.strip()
            if s.lower().startswith("begin_of_head"):
                in_head = True
                continue
            if s.lower().startswith("end_of_head"):
                in_head = False
                continue
            if in_head:
                if "=" in s:
                    k, v = s.split("=", 1)
                    header[k.strip().lower()] = v.strip()
            elif s:
                rows.append(s.split())
    nrows, ncols = int(_num(header["nrows"])), int(_num(header["ncols"]))
    data = np.array(rows, dtype=float)
    assert data.shape == (nrows, ncols), f"{path}: expected {(nrows, ncols)}, got {data.shape}"
    nodata = _num(header["nodata"])
    data[data == nodata] = np.nan
    lat_min, lat_max = _num(header["lat min"]), _num(header["lat max"])
    lon_min, lon_max = _num(header["lon min"]), _num(header["lon max"])
    lat = np.linspace(lat_min, lat_max, nrows)
    lon = np.linspace(lon_min, lon_max, ncols)
    return IsgGrid(lat=lat, lon=lon, values=data[::-1].copy(), header=header)  # file is N -> S
