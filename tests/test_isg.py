import numpy as np
from pinngeoid.isg import read_isg

ISG = """begin_of_head ================================================
model name      : test
model type      : gravimetric
units           : meters
lat min         = 35.0
lat max         = 36.0
lon min         = 250.0
lon max         = 251.0
delta lat       = 1.0
delta lon       = 0.5
nrows           = 2
ncols           = 3
nodata          = -9999.0000
creation date   = 01/01/2026
end_of_head ======================================================
 10.0 11.0 12.0
 0.0 1.0 -9999.0000
"""

def test_read_and_sample(tmp_path):
    p = tmp_path / "t.isg"; p.write_text(ISG)
    g = read_isg(p)
    assert g.values.shape == (2, 3)
    assert g.values[0, 0] == 0.0 and g.values[1, 2] == 12.0   # south row first
    assert np.isnan(g.values[0, 2])
    assert abs(g.sample([36.0], [250.25])[0] - 10.5) < 1e-9
    assert np.isnan(g.sample([35.9], [250.9])[0])           # cell touching a nodata node -> NaN (conservative)
    assert abs(g.sample([35.5], [250.25])[0] - 5.5) < 1e-9   # NaN corner not touched
    assert np.isnan(g.sample([40.0], [250.5])[0])
