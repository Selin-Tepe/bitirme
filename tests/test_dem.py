import numpy as np
from pinngeoid.io.dem import read_dem, coarsen_max, TerrainCeiling


def test_read_and_coarsen(tmp_path):
    lat0, lat1, lon0, lon1, d = 35.0, 35.1, 250.0, 250.2, 0.01
    nlat, nlon = 11, 21
    z = np.add.outer(np.arange(nlat)[::-1], np.arange(nlon)) * 10   # north row first in the file
    p = tmp_path / "d.grd"
    with open(p, "w") as f:
        f.write(f"{lat0} {lat1} {lon0} {lon1} {d} {d}\n")
        for row in z:
            f.write(" ".join(str(int(v)) for v in row) + "\n")
    lat, lon, zz = read_dem(p)
    assert zz.shape == (nlat, nlon) and lat[0] == 35.0 and abs(lat[-1] - 35.1) < 1e-12
    assert zz[0, 0] == 0 and zz[-1, -1] == (nlat - 1 + nlon - 1) * 10     # south row first
    la, lo, zb = coarsen_max(lat, lon, zz, 5)
    assert zb.shape == (2, 4) and zb[0, 0] == zz[:5, :5].max()
    ceil = TerrainCeiling(la, lo, zb)
    assert np.isfinite(ceil(np.array([35.04]), np.array([250.05]))).all()
