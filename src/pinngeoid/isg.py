"""Reader for ISG-format (International Service for the Geoid) grids, with bilinear sampling.

Handles the real ISG files of the Colorado experiment: free-text licence preamble before
`begin_of_head`, header values written as `key : value` or `key = value`, and angles in
degrees-minutes-seconds (e.g. 36°00'00") when `coord units : dms`.
"""
import re
from dataclasses import dataclass

import numpy as np
from scipy.interpolate import RegularGridInterpolator

_KV = re.compile(r"^\s*([^:=]+?)\s*[:=]\s*(.*?)\s*$")
_DMS = re.compile(r"^\s*([+-]?)\s*(\d+)\s*°\s*(\d+)\s*'\s*([\d.]+)\s*\"?\s*$")


@dataclass
class IsgGrid:
    lat: np.ndarray      # ascending, degrees
    lon: np.ndarray      # ascending, degrees (as in file: may be 0..360)
    values: np.ndarray   # shape (nlat, nlon), south -> north rows, NaN where nodata
    header: dict

    def sample(self, lat, lon):
        """Bilinear interpolation at points (degrees).

        Points outside the grid, or in a cell touching a nodata node, give NaN.
        """
        f = RegularGridInterpolator((self.lat, self.lon), self.values,
                                    bounds_error=False, fill_value=np.nan)
        lon = np.asarray(lon, float)
        if self.lon.min() >= 0:           # grid in 0..360
            lon = np.mod(lon, 360.0)
        else:                             # grid in -180..180
            lon = (lon + 180.0) % 360.0 - 180.0
        return f(np.column_stack([np.asarray(lat, float), lon]))


def parse_angle(s):
    """'36°00'00"' -> 36.0 ; '-105°30'00"' -> -105.5 ; '36.5' -> 36.5"""
    m = _DMS.match(s)
    if m:
        sign = -1.0 if m.group(1) == "-" else 1.0
        return sign * (int(m.group(2)) + int(m.group(3)) / 60.0 + float(m.group(4)) / 3600.0)
    return float(s.split()[0])


def _num(s):
    return float(s.strip().split()[0])


def read_isg(path):
    header, rows = {}, []
    state = "pre"                         # pre -> head -> data
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            s = line.strip()
            low = s.lower()
            if state == "pre":
                if low.startswith("begin_of_head"):
                    state = "head"
                continue
            if state == "head":
                if low.startswith("end_of_head"):
                    state = "data"
                    continue
                m = _KV.match(s)
                if m:
                    header[m.group(1).strip().lower()] = m.group(2)
                continue
            if s:
                rows.append(s.split())
    if state != "data":
        raise ValueError(f"{path}: no complete ISG header found")
    nrows, ncols = int(_num(header["nrows"])), int(_num(header["ncols"]))
    data = np.array(rows, dtype=float)
    if data.shape != (nrows, ncols):
        raise ValueError(f"{path}: expected {(nrows, ncols)}, got {data.shape}")
    nodata = _num(header["nodata"])
    data[data == nodata] = np.nan
    lat = np.linspace(parse_angle(header["lat min"]), parse_angle(header["lat max"]), nrows)
    lon = np.linspace(parse_angle(header["lon min"]), parse_angle(header["lon max"]), ncols)
    order = header.get("data ordering", "N-to-S").upper()
    if order.startswith("N"):
        data = data[::-1]                 # file is N -> S; store S -> N
    return IsgGrid(lat=lat, lon=lon, values=data.copy(), header=header)
