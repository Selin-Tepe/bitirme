"""Summarise the Kaggle final matrix from outputs/results.parquet (no GSVS17 access, reads stored scores only).

    python scripts/summarize_matrix.py [--results outputs/results.parquet] [--out outputs/matrix_summary.md]

Tables: (1) sparse curve PINN vs DDN, mean +- std over seeds, paired per-seed difference; (2) Laplace-weight ablation;
(3) all-data headline (10 seeds). Paired difference = DDN - PINN on the same seed (same terrestrial subset): positive = PINN better.
"""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]


def paired(a, b):
    """a, b: Series indexed by seed. Returns mean diff (b - a), sd, n, p (paired t), seeds where a < b."""
    j = pd.concat([a, b], axis=1, keys=["a", "b"]).dropna()
    d = (j["b"] - j["a"]).to_numpy()
    p = stats.ttest_1samp(d, 0.0).pvalue if len(d) > 2 else float("nan")
    return d.mean(), d.std(ddof=1) if len(d) > 1 else float("nan"), len(d), p, int((d > 0).sum())


def fmt(x, nd=2):
    return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(ROOT / "outputs" / "results.parquet"))
    ap.add_argument("--out", default=str(ROOT / "outputs" / "matrix_summary.md"))
    a = ap.parse_args()
    try:
        r = pd.read_parquet(a.results)
    except Exception as e:                                   # damaged parquet: rebuild from the per-run metrics.json files
        import json
        print(f"{a.results} unreadable ({e!r}); rebuilding from runs/*/metrics.json")
        r = pd.DataFrame([json.load(open(f)) for f in sorted(Path(a.results).parent.glob("runs/*/metrics.json"))])
    if "std_cm" not in r or r["std_cm"].isna().all():            # train.py stores std_m [m]
        r["std_cm"] = 100 * r["std_m"]
    r = r[(r["status"] == "ok") & r["std_cm"].notna()].copy()
    if "tune" in r:
        r = r[~r["tune"].fillna(False).astype(bool)]
    L = ["# Final matrix özeti (GSVS17 ζ STD, cm)", ""]

    # (1) sparse
    m = r["model"].str.extract(r"FINALsp_(pinn|ddn)_n(\d+)_s(\d+)")
    sp = r[m[0].notna()].assign(mode_=m[0], n=m[1].astype(float), seed_=m[2].astype(float))
    L += ["## 1. Seyrek veri eğrisi (hold-out + erken durdurma, EIGEN-6C4+RTM)", "",
          "| n (karasal) | PINN | DDN | DDN − PINN (eşleşmiş, ± sd) | PINN daha iyi seed | p (eşleşmiş t) | seed |", "|---|---|---|---|---|---|---|"]
    for n, g in sp.groupby("n"):
        P = g[g.mode_ == "pinn"].set_index("seed_")["std_cm"]; D = g[g.mode_ == "ddn"].set_index("seed_")["std_cm"]
        md, sd, k, p, win = paired(P, D)
        L.append(f"| {int(n)} | {fmt(P.mean())} ± {fmt(P.std())} | {fmt(D.mean())} ± {fmt(D.std())} | {fmt(md)} ± {fmt(sd)} | {win}/{k} | {fmt(p, 3)} | {k} |")

    # (2) Laplace weight ablation
    w = r["model"].str.extract(r"FINALwl_pinn_wl([\d.e+]+)_n1000_s(\d+)")
    wl = r[w[0].notna()].assign(wl=w[0].astype(float), seed_=w[1].astype(float))
    ref = sp[sp.n == 1000]
    L += ["", "## 2. Laplace ağırlığı ablasyonu (n=1000; yalnız ablasyon, ayar seçimi için KULLANILMAZ)", "",
          "| w_L | STD (cm) | seed |", "|---|---|---|"]
    rows = [(0.0, ref[ref.mode_ == "ddn"]["std_cm"])] + [(k, g["std_cm"]) for k, g in wl.groupby("wl")] + [(1000.0, ref[ref.mode_ == "pinn"]["std_cm"])]
    for k, v in sorted(rows, key=lambda t: t[0]):
        if len(v):
            L.append(f"| {k:g}{' (DDN)' if k == 0 else ' (nihai PINN)' if k == 1000 else ''} | {fmt(v.mean())} ± {fmt(v.std())} | {len(v)} |")

    # (3) all-data headline
    ea = r[r["model"].str.contains("FINALea6c4_") & ~r["model"].str.contains("FINALea1080")].copy()
    ea["mode_"] = ea["model"].str.extract(r"^(PINN|DDN)")[0].str.lower()
    ea["seed_"] = ea["model"].str.extract(r"_s(\d+)_")[0].astype(float)
    ea = ea.drop_duplicates(["mode_", "seed_"])
    L += ["", "## 3. Tüm veriyle (FINAL_EA ayarı), seed sayısı arttırılmış", ""]
    if len(ea):
        P = ea[ea.mode_ == "pinn"].set_index("seed_")["std_cm"]; D = ea[ea.mode_ == "ddn"].set_index("seed_")["std_cm"]
        md, sd, k, p, win = paired(P, D)
        L += [f"- PINN {fmt(P.mean())} ± {fmt(P.std())} (n={len(P)}), DDN {fmt(D.mean())} ± {fmt(D.std())} (n={len(D)})",
              f"- DDN − PINN eşleşmiş fark {fmt(md)} ± {fmt(sd)} cm, PINN {win}/{k} seed'de daha iyi, p = {fmt(p, 3)}",
              "- Ağsız taban (EIGEN-6C4 + RTM): 2,20 cm (kayıttan, tek sayı)"]
    else:
        L.append("(FINAL_EA / FINAL_EA_SEEDS sonucu bulunamadı)")
    # (4) spatial leave-out
    b = r["model"].str.extract(r"FINALblk(\d+)_(pinn|ddn)_s(\d+)")
    bk = r[b[0].notna()].assign(band=b[0].astype(float), mode_=b[1], seed_=b[2].astype(float))
    L += ["", "## 4. Mekânsal blok dışarıda bırakma (banttaki TÜM gravite verisi çıkarıldı; GSVS17 istasyonları bant içi/dışı ayrı)", ""]
    if len(bk) and "std_in_cm" in bk:
        L += ["| bant (boylam) | n istasyon | ağsız (REFB+RTM) içi | PINN içi | DDN içi | PINN dışı | DDN dışı | seed |", "|---|---|---|---|---|---|---|---|"]
        for band, g in bk.groupby("band"):
            P, D = g[g.mode_ == "pinn"], g[g.mode_ == "ddn"]
            L.append(f"| {int(band)}–{int(band) + 1} | {int(g['n_in'].iloc[0])} | {fmt(g['base_in_cm'].mean())} | {fmt(P['std_in_cm'].mean())} ± {fmt(P['std_in_cm'].std())} | "
                     f"{fmt(D['std_in_cm'].mean())} ± {fmt(D['std_in_cm'].std())} | {fmt(P['std_out_cm'].mean())} | {fmt(D['std_out_cm'].mean())} | {len(P)} |")
        L.append("\nOkuma: bant içi STD, ağsız tabana yakınsa model dışarıda bırakılan bölgede 'tabana düşüyor' demektir (kötü değil); tabandan kötüyse veri olmayan yerde ağ bozuyor.")
    else:
        L.append("(FINAL_BLOCK sonucu bulunamadı)")

    # (5) label densification pilot
    y = r["model"].str.extract(r"FINALsyn(\d+)_(pinn|ddn)_s(\d+)")
    sy = r[y[0].notna()].assign(sp=y[0].astype(float), mode_=y[1], seed_=y[2].astype(float))
    L += ["", "## 5. Yön 2 pilotu: sentetik etiketle yoğunlaştırma (referans 1080 derece; etiket aralığı arcmin)", "",
          "Karşılaştırma (etiketsiz, kayıttan): PINN 4,97 ± 0,78, DDN 7,55 ± 0,85, harmonik 2,81; 2190 referans tabanı 2,20.", ""]
    if len(sy):
        L += ["| etiket aralığı | PINN | DDN | seed |", "|---|---|---|---|"]
        for sp, g in sy.groupby("sp"):
            P, D = g[g.mode_ == "pinn"]["std_cm"], g[g.mode_ == "ddn"]["std_cm"]
            L.append(f"| {int(sp)}' | {fmt(P.mean())} ± {fmt(P.std())} | {fmt(D.mean())} ± {fmt(D.std())} | {len(P)} |")
    else:
        L.append("(FINAL_SYN sonucu bulunamadı)")
    L += ["", "Not: Her satır GSVS17'de bir bakıştır; `docs/gsvs17_bakis_kaydi.md`'ye 'ayarsız matris, ayarlar FINAL_E ile aynı' diye tek satırla eklenir."]
    Path(a.out).write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
