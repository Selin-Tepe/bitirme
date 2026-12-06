"""Terrestrial gravity and GRAV-D airborne readers.

Both files contain *absolute* gravity (~979 000 mGal), not anomalies; the normal-gravity
reduction happens later in residuals.py. Longitudes are returned in 0..360 for both.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from ..coords import wrap_lon


def read_terrestrial(path):
    """Colorado_gravity_data.dat: lat lon h_orthometric g[mGal] survey_id year (whitespace)."""
    df = pd.read_csv(path, sep=r"\s+", header=None,
                     names=["lat", "lon", "h_ortho", "g_mgal", "survey", "year"], engine="python")
    df["lon"] = wrap_lon(df["lon"])
    df["kind"] = "terrestrial"
    _check(df, "terrestrial")
    return df


def read_gravd(path):
    """GRAVD_ms05_median_debiased_1hz.txt: block,line,time,lat,lon,h[m],g[mGal] (CSV, header)."""
    df = pd.read_csv(path, skipinitialspace=True)
    df.columns = ["block", "line", "time", "lat", "lon", "h_ell", "g_mgal"]
    df["lon"] = wrap_lon(df["lon"])
    df["kind"] = "airborne"
    _check(df, "airborne")
    return df


def _check(df, what):
    if not (34.0 <= df["lat"].min() and df["lat"].max() <= 41.0):
        raise ValueError(f"{what}: latitude outside 34..41 deg: {df['lat'].min()}..{df['lat'].max()}")
    if not (248.0 <= df["lon"].min() and df["lon"].max() <= 260.0):
        raise ValueError(f"{what}: longitude outside 248..260 deg")
    if not (9.7e5 < df["g_mgal"].median() < 9.85e5):
        raise ValueError(f"{what}: median g {df['g_mgal'].median():.1f} mGal is not absolute gravity")
