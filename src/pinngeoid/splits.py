"""Spatially honest splits. Random point-wise splits are forbidden: neighbouring gravity points are
strongly correlated and would leak validation information into training."""
import numpy as np
import pandas as pd


def block_ids(lat, lon, block_deg):
    la = np.floor(np.asarray(lat, float) / block_deg).astype(np.int64)
    lo = np.floor(np.asarray(lon, float) / block_deg).astype(np.int64)
    return la * 100000 + lo


def spatial_block_split(df: pd.DataFrame, block_deg=0.5, val_frac=0.2, seed=0, buffer=False):
    """Return (train_df, val_df). Whole blocks go to validation; with buffer=True the training points
    in the 8 neighbouring blocks of any validation block are dropped as well."""
    ids = block_ids(df["lat"], df["lon"], block_deg)
    uniq = np.unique(ids)
    rng = np.random.default_rng(seed)
    n_val = max(1, int(round(val_frac * len(uniq))))
    val_blocks = set(rng.choice(uniq, size=n_val, replace=False).tolist())
    is_val = np.array([b in val_blocks for b in ids])
    is_train = ~is_val
    if buffer:
        near = set()
        for b in val_blocks:
            la, lo = divmod(b, 100000)
            for da in (-1, 0, 1):
                for do in (-1, 0, 1):
                    near.add((la + da) * 100000 + (lo + do))
        is_train &= np.array([b not in near for b in ids])
    return df[is_train].reset_index(drop=True), df[is_val].reset_index(drop=True)


def subsample_terrestrial(df: pd.DataFrame, n, seed):
    """Keep every airborne row and a fixed random subset of n terrestrial rows (same subset for the
    same seed, so PINN and DDN see identical data)."""
    ter = df[df["kind"] == "terrestrial"]
    air = df[df["kind"] != "terrestrial"]
    if n >= len(ter):
        return df.reset_index(drop=True)
    pick = np.random.default_rng(seed).choice(len(ter), size=n, replace=False)
    return pd.concat([ter.iloc[np.sort(pick)], air], ignore_index=True)
