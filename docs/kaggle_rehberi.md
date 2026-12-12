# Kaggle'da final matrisi (63 koşu, ≈ 1–2 saat GPU)

Amaç: tezin ana deneyi. Ayarlar **sabit** (FINAL_E, 10 Aralık; hiçbiri GSVS17'ye göre seçilmedi). Yeni ayar aranmaz.

| Aşama (`tune_sweep.py --stage …`) | Koşu | İçerik |
|---|---|---|
| `FINAL_SPARSE` | 40 | karasal nokta 500/1000/2000/4000 × 5 seed × PINN/DDN, hold-out + erken durdurma. Aynı seed, PINN ve DDN'e aynı alt kümeyi verir; havadan veri tam kalır |
| `FINAL_WL` | 9 | Laplace ağırlığı ablasyonu (w_L = 10/100/10000), n=1000, 3 seed. Yalnız ablasyon; ayar seçmek için kullanılmaz |
| `FINAL_EA_SEEDS` | 14 | tüm veriyle (FINAL_EA ile birebir aynı ayar) seed 3–9; seed 0–2 zaten var → toplam 10 seed |

## Senin yapacakların

**Adım 1: Dataset (bir kez).** Bilgisayarında `data/processed/e6c4/` klasörü ile `data/raw/GSVS17_FieldData.xlsx` var (10 Aralık koşularında kullandığın). Kaggle → Datasets → New Dataset, adı `pinn-geoid-data`, **Private**. Yüklenecekler (yaklaşık birkaç yüz MB):
```
processed/e6c4/observations.parquet
processed/e6c4/dem_ceiling.npz
processed/e6c4/refb_levels.npz
processed/e6c4/gsvs17_rtm_zeta.parquet
GSVS17_FieldData.xlsx
```
F–K aşamalarında zaten böyle bir dataset yüklediysen, içinde `e6c4` ve `GSVS17_FieldData.xlsx` varsa onu kullan; yoksa yenisini oluştur.

**Adım 2: Notebook.** Kaggle → New Notebook → File → Import Notebook → `kaggle/final_matrix.ipynb` (depodan indir: <https://github.com/Selin-Tepe/bitirme/blob/claude/project-thread-yk7s2c/kaggle/final_matrix.ipynb>). Sağ panelde:
- **Add Input** → `pinn-geoid-data`
- **Session options → Accelerator: GPU (T4 ×2 veya P100)**
- **Internet: On** (git clone ve pip için; telefon doğrulaması gerekir)

**Adım 3: Çalıştır.** Önce hücre 1–4'i tek tek çalıştır (kısa). Duman testi (hücre 4) hata vermezse hücre 5 (koşu listesi 40/9/14 göstermeli), sonra hücre 6 (gerçek koşu). Hücre 6 kapanırsa yeniden çalıştır: biten koşular atlanır. Uzun sürerse **Save Version → Save & Run All (Commit)** ile arka planda çalıştır, kapatabilirsin.

**Adım 4: Sonuçları indir.** Bittiğinde `matrix_results.zip` (Output sekmesinden) → depodaki `outputs/` içine aç (`results.parquet` birleştirmek için: eski dosyayı yedekle, yenisini ayrı klasöre aç ve bana ver; ben birleştiririm). `outputs/matrix_summary.md` tabloları hazır verir.

## Dürüstlük kuralları
- Her koşu GSVS17'de bir **bakış**tır. Bittiğinde `docs/gsvs17_bakis_kaydi.md`'ye tek satır: "37 | … | FINAL_SPARSE/WL/EA_SEEDS, ayarlar FINAL_E ile aynı, ayar seçilmedi | …".
- Sonuç PINN lehine ya da aleyhine çıksa da ayar değiştirilmez; aynen raporlanır.
- Seyrek veri kurulumunda `fit_bias=2` (anket başına ofset) FINAL_E ayarıdır; az noktayla tutarsız çıkarsa (ör. n=500'de eğitim başarısız) bu bir bulgudur, bana yaz, yeni ayar denemeden önce konuşalım.
- Yön 2 pilotu (sentetik etiket) bu notebook'ta yok; sonuçlar gelince eklenecek.
