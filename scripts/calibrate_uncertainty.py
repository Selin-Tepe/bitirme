"""Calibration of the PINN uncertainty map against GSVS17 residuals (Direction 3, cheap part).

Needs the per-station files written by train.py (outputs/runs/*/gsvs17_stations.csv) and outputs/uncertainty/uncertainty_grid.csv.
No model is selected or tuned: this only compares an already-computed uncertainty with already-scored residuals.

    python scripts/calibrate_uncertainty.py [--pattern 'PINN_A_nall_*ea6c4_pinn_s*'] [--out outputs/uncertainty_calibration.md]

Reported: z = residual / sigma (residual = model - observed zeta, mean removed as in the STD metric); coverage of |z|<1, <2;
std(z); rank correlation |residual| vs sigma; the scale factor k that makes std(z)=1. GSVS17's own error (~1.2 cm) is part of the
residual, so coverage is an UPPER-bound check of sigma, not a clean calibration.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.interpolate import RegularGridInterpolator

ROOT = Path(__file__).resolve().parents[1]


def calibration(resid_m, sigma_m):
    ok = np.isfinite(resid_m) & np.isfinite(sigma_m) & (sigma_m > 0)
    r, s = resid_m[ok] - np.mean(resid_m[ok]), sigma_m[ok]
    z = r / s
    return dict(n=int(ok.sum()), resid_std_cm=100 * r.std(), sigma_median_cm=100 * np.median(s), z_std=z.std(),
                cov1=float(np.mean(np.abs(z) < 1)), cov2=float(np.mean(np.abs(z) < 2)),
                rho=float(stats.spearmanr(np.abs(r), s).statistic), k=float(z.std()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pattern", default="PINN_A_nall_*ea6c4_pinn_s*")
    ap.add_argument("--grid", default=str(ROOT / "outputs/uncertainty/uncertainty_grid.csv"))
    ap.add_argument("--out", default=str(ROOT / "outputs/uncertainty_calibration.md"))
    a = ap.parse_args()
    g = pd.read_csv(a.grid)
    la, lo = np.sort(g.lat.unique()), np.sort(g.lon.unique())
    def field(c):
        v = g.pivot(index="lat", columns="lon", values=c).reindex(index=la, columns=lo).to_numpy()
        return RegularGridInterpolator((la, lo), v, bounds_error=False, fill_value=None)
    runs = sorted((ROOT / "outputs/runs").glob(a.pattern + "/gsvs17_stations.csv")) or sorted((ROOT / "outputs/runs").glob(a.pattern.rstrip("*") + "*/gsvs17_stations.csv"))
    if not runs:
        raise SystemExit(f"no gsvs17_stations.csv under outputs/runs matching {a.pattern} (written by train.py of this branch)")
    L = ["# Belirsizlik haritası kalibrasyonu (GSVS17 artıkları)", "",
         "z = (model − gözlem, ortalama çıkarılmış) / σ. Kapsama: |z|<1 beklenen ≈ 0,68; |z|<2 beklenen ≈ 0,95.", "",
         "| koşu | σ bileşeni | σ medyan (cm) | artık STD (cm) | std(z) | kapsama 1σ | kapsama 2σ | ρ(|artık|, σ) |", "|---|---|---|---|---|---|---|---|"]
    for f in runs:
        d = pd.read_csv(f)
        pts = np.c_[d.lat, np.mod(d.lon, 360.0)]
        for label, sig in (("s_total", field("s_total")(pts)), ("hypot(net, rtm)", np.hypot(field("s_net")(pts), field("s_rtm")(pts)))):
            c = calibration((d.zeta_pred - d.zeta_obs).to_numpy(), sig)
            L.append(f"| {f.parent.name[:48]} | {label} | {c['sigma_median_cm']:.2f} | {c['resid_std_cm']:.2f} | {c['z_std']:.2f} | {c['cov1']:.2f} | {c['cov2']:.2f} | {c['rho']:+.2f} |")
    L += ["", "Yorum için: std(z) < 1 ve kapsama beklenenin üstündeyse σ ihtiyatlıdır (referans formal hatası bölge için küresel ortalama); ρ yüksekse haritanın *mekânsal deseni* anlamlıdır."]
    Path(a.out).write_text("\n".join(L) + "\n", encoding="utf-8"); print("\n".join(L))


if __name__ == "__main__":
    main()
