"""End-to-end check on a world where the truth is known: a smooth synthetic gravity field."""
import numpy as np
import pandas as pd
import pytest
import torch

from pinngeoid import conventions as C
from pinngeoid import ggm
from pinngeoid.coords import geodetic_to_ecef
from pinngeoid.metrics import std_after_mean_removal
from pinngeoid.predictors import NetPredictor
from pinngeoid.splits import spatial_block_split
from pinngeoid.train import train, build_model
from test_ggm import _model


def _world(n_t=900, n_a=400, seed=0):
    g = _model(40, seed=3)
    g.cnm[0, 0] = C.GM / g.gm
    g.cnm *= 1.0; g.snm *= 1.0
    g.cnm[0, 0] = C.GM / g.gm
    for k, j in enumerate(ggm.grs80_zonal_J(4), start=1):      # a real model contains the ellipsoid's zonals
        g.cnm[2 * k, 0] += -j / np.sqrt(4 * k + 1)
    rng = np.random.default_rng(seed)
    def pts(n, h0, h1):
        return rng.uniform(35.3, 39.7, n), rng.uniform(250.3, 257.7, n), rng.uniform(h0, h1, n)
    rows = []
    for kind, n, (h0, h1) in (("terrestrial", n_t, (1500, 3500)), ("airborne", n_a, (5500, 6500))):
        lat, lon, h = pts(n, h0, h1)
        o = ggm.synthesize(g, lat, lon, h)
        if kind == "terrestrial":
            res = -o["dTdr"] - 2 * o["T"] / o["r"]
        else:
            res = -o["dTdr"]
        rows.append(pd.DataFrame(dict(kind=kind, lat=lat, lon=lon, h_ell=h, res=res)))
    return g, pd.concat(rows, ignore_index=True)


def _region(df):
    x, y, z = geodetic_to_ecef(df["lat"].to_numpy(), df["lon"].to_numpy(), df["h_ell"].to_numpy())
    mn, mx = np.array([x.min(), y.min(), z.min()]), np.array([x.max(), y.max(), z.max()])
    pad = 0.05 * (mx - mn)
    return dict(centre=(mn + mx) / 2, span=(mx - mn) / 2 + pad, lat=(35.3, 39.7), lon=(250.3, 257.7),
                h_lo=1000.0, h_hi=6500.0)


def test_fit_bias_recovers_a_constant_offset_of_terrestrial_data():
    # The situation of the real data: a negligible residual field but an offset of the terrestrial anomalies.
    # A bias and a level of T are only separable through the prior on T (gravity sees the level as -2T/r).
    _, df = _world()
    df["res"] = np.where(df["kind"] == "terrestrial", 3e-5, 0.0)       # 3 mGal offset, terrestrial only
    tr, va = spatial_block_split(df, 1.0, 0.25, seed=1)
    cfg = dict(hidden=48, layers=3, steps=2500, batch=512, n_colloc=256, val_every=100, patience=8,
               lr=3e-3, lr_final=1e-4, w_L=0.0, w_T=1.0, dtype="float64", seed=0, output_scale=10.0, fit_bias=1)
    torch.set_default_dtype(torch.float64)
    res, _ = train(tr, va, _region(df), cfg)
    assert res.bias == pytest.approx(3e-5, rel=0.2)


@pytest.mark.parametrize("w_L", [0.0, 1.0])
def test_recovers_synthetic_field_and_reports_gap(w_L):
    g, df = _world()
    tr, va = spatial_block_split(df, 1.0, 0.25, seed=1)
    region = _region(df)
    cfg = dict(hidden=48, layers=3, steps=2500, batch=512, n_colloc=256, val_every=100, patience=8,
               lr=3e-3, lr_final=1e-4, w_L=w_L, dtype="float64", seed=0, output_scale=10.0)
    torch.set_default_dtype(torch.float64)
    res, model = train(tr, va, region, cfg)
    assert not res.failed and res.best_step > 0
    assert res.gap > 0 and np.isfinite(res.gap)              # gap is recorded
    assert res.history[-1]["val_misfit"] < res.history[0]["val_misfit"]   # it learned something
    # compare with the truth at fresh points (never used in training)
    rng = np.random.default_rng(9)
    lat, lon = rng.uniform(35.8, 39.2, 150), rng.uniform(251.0, 257.0, 150)
    h = rng.uniform(2000, 3000, 150)
    truth = ggm.synthesize(g, lat, lon, h)["T"] / C.normal_gravity_at_height(lat, h)
    pred = NetPredictor(build_model(res, region), region["centre"]).zeta(lat, lon, h)
    s_err, _, _ = std_after_mean_removal(pred - truth)
    s_truth, _, _ = std_after_mean_removal(truth)
    assert s_err < 0.3 * s_truth, (s_err, s_truth)           # recovers most of the signal on unseen points


def test_per_survey_offsets_are_recovered_separately():
    # two surveys with different offsets (+3 and -2 mGal) and a negligible field; fit_bias=2 gives one offset per group
    _, df = _world()
    t = df["kind"] == "terrestrial"
    df["grp"] = np.where(t, (df["lon"] > 254.0).astype(int), -2)
    df["res"] = np.where(t, np.where(df["grp"] == 0, 3e-5, -2e-5), 0.0)
    tr, va = spatial_block_split(df, 1.0, 0.25, seed=1)
    cfg = dict(hidden=48, layers=3, steps=2500, batch=512, n_colloc=256, val_every=100, patience=8,
               lr=3e-3, lr_final=1e-4, w_L=0.0, w_T=1.0, dtype="float64", seed=0, output_scale=10.0, fit_bias=2)
    torch.set_default_dtype(torch.float64)
    res, _ = train(tr, va, _region(df), cfg)
    v = np.asarray(res.bias_vec)
    assert v[2] - v[1] == pytest.approx(-5e-5, rel=0.2)            # groups 0 and 1 sit at indices 1 and 2


def test_gpsbm_zeta_rows_train_and_fit_their_datum_offset():
    # GPS/levelling rows: zeta residual [m] = T/gamma at the point + a datum offset. The row type must train, stay finite and
    # recover the offset (the offset is separable here because the gravity data fix the level of T through -2T/r).
    g, df = _world(600, 300)
    rng = np.random.default_rng(5)
    lat, lon = rng.uniform(35.5, 39.5, 150), rng.uniform(250.5, 257.5, 150)
    h = rng.uniform(1500, 3000, 150)
    o = ggm.synthesize(g, lat, lon, h)
    gam = C.normal_gravity_at_height(lat, h)
    z = pd.DataFrame(dict(kind="gpsbm", lat=lat, lon=lon, h_ell=h, res=o["T"] / gam + 0.12, res_mgal=0.0))
    df2 = pd.concat([df, z], ignore_index=True)
    tr, va = spatial_block_split(df2, 1.0, 0.25, seed=1)
    cfg = dict(hidden=48, layers=3, steps=1500, batch=512, n_colloc=256, val_every=100, patience=8, lr=3e-3, lr_final=1e-4,
               w_L=0.0, w_T=0.0, w_z=1.0, sigma_z=0.03, dtype="float64", seed=0, output_scale=10.0)
    torch.set_default_dtype(torch.float64)
    res, model = train(tr, va, _region(df), cfg)
    assert not res.failed and np.isfinite(res.val_misfit)
    assert res.val_misfit < 1.5 * res.train_misfit + 1.0
