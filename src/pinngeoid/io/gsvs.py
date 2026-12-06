"""GSVS17 benchmark workbook (GSVS17_FieldData.xlsx, sheet 'GSVS17 Data', header in row 1).

Columns are read by position (verified on the real file by the project owner):
 0 SSN, 1 designation, 2 PID, 3 dist Durango [km], 4 dist Westcliffe? [km], 9 lat, 10 lon (0..360),
 11 h_ell [m], 12 H orthometric (NGS levelling corrections) [m], 13 H orthometric (Remmer refraction) [m],
 17 eta, 18 xi [arcsec], 19 gravity [Gal], 20 vertical gradient [mGal/m].

Observed quantities
-------------------
 N_obs    = h_ell - H_ortho               geoid height (no conversion needed)
 zeta_obs = N_obs - (N - zeta)            needs the Bouguer-anomaly term, see ortho_normal_separation()
"""
import numpy as np
import pandas as pd

from .. import conventions as C

N_STATIONS = 222   # SSN 1..223 with SSN 77 absent from the published workbook (checked 2026-12-06)
SEP_SIGN = +1.0     # N - zeta = SEP_SIGN * (dg_B / gamma) * H ; sign is checked against the model grids
BOUGUER_MGAL_PER_M = 0.1119   # 2*pi*G*rho with rho = 2670 kg/m^3


def ortho_normal_separation(lat, H, g_mgal, sign=SEP_SIGN):
    """Approximate N - zeta [m] from the simple Bouguer anomaly at the station (no terrain correction)."""
    lat, H, g_mgal = (np.asarray(v, float) for v in (lat, H, g_mgal))
    gamma_mgal = C.normal_gravity_at_height(lat, H) / C.MGAL
    free_air = g_mgal - gamma_mgal
    dg_b = free_air - BOUGUER_MGAL_PER_M * H
    return sign * dg_b / (gamma_mgal) * H


def read_gsvs17(path, ortho="ngs", sheet="GSVS17 Data", sign=SEP_SIGN):
    import openpyxl
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    ws = wb[sheet] if sheet in wb.sheetnames else wb.worksheets[0]
    rows = []
    for i, row in enumerate(ws.iter_rows(values_only=True)):
        if i == 0:
            continue
        if row is None or len(row) < 21 or not isinstance(row[9], (int, float)):
            continue
        rows.append(row[:21])
    cols = ["ssn", "designation", "pid", "dist_durango_km", "dist_other_km", "geod_interval", "azimuth",
            "dov_interval", "dov_az", "lat", "lon", "h_ell", "H_ngs", "H_remmer",
            "lat_dov", "lon_dov", "h_dov", "eta", "xi", "g_gal", "gradient_mgal_m"]
    df = pd.DataFrame(rows, columns=cols)
    df["H_ortho"] = df["H_ngs"] if ortho == "ngs" else df["H_remmer"]
    df["g_mgal"] = df["g_gal"] * 1000.0
    df["N_obs"] = df["h_ell"] - df["H_ortho"]
    df["sep_N_minus_zeta"] = ortho_normal_separation(df["lat"], df["H_ortho"], df["g_mgal"], sign)
    df["zeta_obs"] = df["N_obs"] - df["sep_N_minus_zeta"]
    df["cluster"] = "GSVS17"
    _check(df)
    return df


def _check(df):
    if len(df) != N_STATIONS:
        raise ValueError(f"GSVS17: expected {N_STATIONS} stations, found {len(df)}")
    if not (35.5 < df["lat"].min() and df["lat"].max() < 40.0 and 250.0 < df["lon"].min() and df["lon"].max() < 258.0):
        raise ValueError("GSVS17: coordinates outside the Colorado window")
    if not (9.78e5 < df["g_mgal"].median() < 9.80e5):
        raise ValueError("GSVS17: gravity column is not in Gal")
