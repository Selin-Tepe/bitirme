import numpy as np
import pandas as pd
from pinngeoid.splits import spatial_block_split, subsample_terrestrial, block_ids


def _df(n=4000):
    rng = np.random.default_rng(0)
    return pd.DataFrame({"kind": np.where(rng.random(n) < 0.3, "airborne", "terrestrial"),
                         "lat": rng.uniform(35, 40, n), "lon": rng.uniform(250, 258, n)})


def test_blocks_are_disjoint_and_cover_everything():
    df = _df()
    tr, va = spatial_block_split(df, 0.5, 0.2, seed=1)
    assert len(tr) + len(va) == len(df)
    assert not (set(block_ids(tr["lat"], tr["lon"], 0.5)) & set(block_ids(va["lat"], va["lon"], 0.5)))
    assert 0.1 < len(va) / len(df) < 0.35


def test_buffer_removes_neighbours_and_is_deterministic():
    df = _df()
    a = spatial_block_split(df, 0.5, 0.2, seed=3, buffer=True)
    b = spatial_block_split(df, 0.5, 0.2, seed=3, buffer=True)
    assert a[0].equals(b[0]) and a[1].equals(b[1])
    tr, va = spatial_block_split(df, 0.5, 0.2, seed=3, buffer=False)
    assert len(a[0]) < len(tr)
    # min distance in blocks between train and val >= 2 with buffer
    bt, bv = block_ids(a[0]["lat"], a[0]["lon"], 0.5), block_ids(a[1]["lat"], a[1]["lon"], 0.5)
    la_t, lo_t = np.divmod(bt, 100000); la_v, lo_v = np.divmod(bv, 100000)
    d = np.maximum(np.abs(la_t[:, None] - la_v[None, :]), np.abs(lo_t[:, None] - lo_v[None, :]))
    assert d.min() >= 2


def test_subsample_only_terrestrial_and_same_for_same_seed():
    df = _df()
    s1 = subsample_terrestrial(df, 500, seed=7); s2 = subsample_terrestrial(df, 500, seed=7)
    s3 = subsample_terrestrial(df, 500, seed=8)
    assert (s1["kind"] == "terrestrial").sum() == 500
    assert (s1["kind"] == "airborne").sum() == (df["kind"] == "airborne").sum()
    assert s1.equals(s2) and not s1.equals(s3)
