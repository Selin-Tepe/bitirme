"""Historical GPS/levelling marks (Colorado_GPSBM_v2.2_08Feb18.txt).

Columns: index, latitude, longitude(0..360), igs08_geodetic_ht, navd88_orthometric_ht, pid, state, designation.
Observed quasi-geoid-like quantity: zeta_obs = h_ell - H_navd88 (datum offset ~0.87 m removed by metrics).
"""
import pandas as pd

from ..coords import wrap_lon


def read_gpsbm(path):
    df = pd.read_csv(path)
    df = df.rename(columns={"latitude": "lat", "longitude": "lon",
                            "igs08_geodetic_ht": "h_ell", "navd88_orthometric_ht": "H_navd88"})
    df["lon"] = wrap_lon(df["lon"])
    df["N_obs"] = df["h_ell"] - df["H_navd88"]     # orthometric (geoid-type) quantity
    df["zeta_obs"] = df["N_obs"]                    # legacy alias: NOT a true zeta (no N - zeta correction available)
    df["cluster"] = "GPSBM"
    if len(df) < 100 or df["zeta_obs"].isna().any():
        raise ValueError("GPSBM: unexpected number of marks or missing heights")
    return df[["cluster", "pid", "lat", "lon", "h_ell", "H_navd88", "N_obs", "zeta_obs"]]
