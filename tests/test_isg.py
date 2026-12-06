import numpy as np
import pytest
from pinngeoid.isg import read_isg, parse_angle

PRE = """These data are freely available under a Creative Commons Attribution 4.0 International Licence (CC BY 4.0)
The original data were provided by X: see http://doi.org/10.5880/isg.2020.005
"""

def isg_text(dms):
    f = (lambda a: a) if not dms else None
    if dms:
        la0, la1, lo0, lo1 = "35°00'00\"", "36°00'00\"", "250°00'00\"", "251°00'00\""
        units = "dms"
    else:
        la0, la1, lo0, lo1, units = "35.0", "36.0", "250.0", "251.0", "deg"
    return PRE + f"""
begin_of_head ================================================
model name     : test
data type      : quasi-geoid
data units     : meters
data ordering  : N-to-S, W-to-E
ref ellipsoid  : GRS80
tide system    : zero-tide
coord units    : {units}
lat min        = {la0}
lat max        = {la1}
lon min        = {lo0}
lon max        = {lo1}
nrows          = 2
ncols          = 3
nodata         = -9999.0000
end_of_head ======================================================
 10.0 11.0 12.0
 0.0 1.0 -9999.0000
"""

@pytest.mark.parametrize("dms", [False, True])
def test_read_and_sample(tmp_path, dms):
    p = tmp_path / "t.isg"; p.write_text(isg_text(dms), encoding="utf-8")
    g = read_isg(p)
    assert g.header["tide system"] == "zero-tide"
    assert g.values.shape == (2, 3)
    assert g.values[0, 0] == 0.0 and g.values[1, 2] == 12.0   # south row first
    assert np.isnan(g.values[0, 2])
    assert abs(g.sample([36.0], [250.25])[0] - 10.5) < 1e-9
    assert np.isnan(g.sample([35.9], [250.9])[0])           # cell touching nodata -> NaN
    assert abs(g.sample([35.5], [250.25])[0] - 5.5) < 1e-9
    assert np.isnan(g.sample([40.0], [250.5])[0])

def test_parse_angle():
    assert parse_angle("36°00'00\"") == 36.0
    assert abs(parse_angle("-105°30'00\"") + 105.5) < 1e-12
    assert abs(parse_angle("35°01'30.0\"") - (35 + 1/60 + 30/3600)) < 1e-12
    assert parse_angle("253.05") == 253.05

def test_preamble_not_parsed_as_data(tmp_path):
    p = tmp_path / "t.isg"; p.write_text(isg_text(True), encoding="utf-8")
    assert read_isg(p).values.shape == (2, 3)


def test_sample_accepts_either_longitude_convention(tmp_path):
    from pinngeoid.isg import IsgGrid
    g = IsgGrid(lat=np.array([35.0, 36.0]), lon=np.array([-110.0, -109.0]),
                values=np.array([[0.0, 1.0], [0.0, 1.0]]), header={})
    assert abs(g.sample([35.5], [-109.5])[0] - 0.5) < 1e-12
    assert abs(g.sample([35.5], [250.5])[0] - 0.5) < 1e-12      # same point written as 0..360
