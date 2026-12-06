"""Acceptance gate: evaluate the classical grids with the SAME evaluate() that will score the networks.

For each model both grids are used where the observation type allows it:
  * GSVS17: geoid grid (G) vs N_obs = h - H_ortho (no conversion), quasi-geoid grid (Q) vs zeta_obs
  * GPS/levelling marks (orthometric NAVD88 heights only): G vs N_obs
All models are scored on the COMMON set of points that every grid covers. Prints a report, appends to
outputs/results.parquet and writes outputs/gate_report.txt (paste that file into the chat).

    python scripts/evaluate_classical.py
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pinngeoid.evaluate import append_results, common_support, evaluate   # noqa: E402
from pinngeoid.io.gpsbm import read_gpsbm                                   # noqa: E402
from pinngeoid.io.gsvs import read_gsvs17                                   # noqa: E402
from pinngeoid.predictors import GridPredictor                              # noqa: E402

out_lines = []


def say(s=""):
    print(s)
    out_lines.append(s)


def main():
    cfg = yaml.safe_load(open(ROOT / "configs" / "data_sources.yaml"))
    raw = ROOT / "data" / "raw"
    gsvs = read_gsvs17(raw / "GSVS17_FieldData.xlsx")
    gps = read_gpsbm(raw / Path(cfg["validation"]["historical_gps_leveling"]["url"]).name)
    models = {}
    for name, urls in cfg["comparison_models"].items():
        models[name] = {k: GridPredictor.from_file(raw / Path(urls[k]).name, k, f"{name}_{k}") for k in ("G", "Q")}

    say("=== tide systems / ellipsoids (from ISG headers) ===")
    for name, d in models.items():
        say(f"{name:12s} tide={d['Q'].tide_system:10s} ellipsoid={d['Q'].ellipsoid}")

    rows = []

    def run(label, val, quantity, kind):
        preds = [d[kind] for d in models.values()]
        mask = common_support([(p, "zeta" if kind == "Q" else "geoid") for p in preds], val)
        say(f"\n=== {label}: {quantity} ({kind} grids) | common points: {int(mask.sum())} of {len(val)} ===")
        for p in preds:
            r = evaluate(p, val, val["cluster"].iloc[0], quantity, subset=mask)
            say(f"{p.name:16s} STD {100*r['std_m']:6.2f} cm   mean {r['mean_m']:+8.4f} m   n={r['n']}")
            r["slope_rms_mm_per_km"] = str(r["slope_rms_mm_per_km"])
            r.update(arch="", seed=-1, n_points=-1)
            rows.append(r)
        return mask

    mg = run("GSVS17", gsvs, "geoid", "G")
    mq = run("GSVS17", gsvs, "zeta", "Q")
    run("GPS/levelling marks", gps, "geoid", "G")

    # Is the N - zeta separation formula right? Compare with what each model itself implies.
    say("\n=== check of N - zeta separation at GSVS17 (formula vs model-implied G - Q) ===")
    lat, lon, h = gsvs["lat"].to_numpy(), gsvs["lon"].to_numpy(), gsvs["h_ell"].to_numpy()
    f = gsvs["sep_N_minus_zeta"].to_numpy()
    for name, d in models.items():
        sep = d["G"].geoid(lat, lon, h) - d["Q"].zeta(lat, lon, h)
        ok = np.isfinite(sep)
        if ok.sum() > 10:
            sl = float(np.sum(sep[ok] * f[ok]) / np.sum(f[ok] ** 2))
            say(f"{name:12s} slope(model-implied vs formula) = {sl:+.3f}  rms diff = {100*np.std(sep[ok]-f[ok]):.2f} cm  (n={ok.sum()})")
    say("slope ~ +1: sign and size of the formula are right; ~ -1: flip SEP_SIGN in io/gsvs.py")

    say("\n=== model-to-model STD of (Q_i - Q_j) at GSVS17 common points, cm (mean removed) ===")
    names = list(models)
    vals = {n: models[n]["Q"].zeta(lat, lon, h) for n in names}
    for a in names:
        line = []
        for b in names:
            d = (vals[a] - vals[b])[mq]
            line.append(f"{100*np.std(d, ddof=1):6.2f}" if mq.sum() > 2 else "   n/a")
        say(f"{a:12s} " + " ".join(line))
    say("columns in the same order: " + ", ".join(names))
    say("A tide-free model (e.g. CGS) against zero-tide ones shows up here as a few-cm tilt.")

    df = append_results(ROOT / "outputs" / "results.parquet", rows)
    (ROOT / "outputs").mkdir(exist_ok=True)
    (ROOT / "outputs" / "gate_report.txt").write_text("\n".join(out_lines), encoding="utf-8")
    say(f"\nwrote outputs/gate_report.txt and {len(rows)} rows to outputs/results.parquet")


if __name__ == "__main__":
    main()
