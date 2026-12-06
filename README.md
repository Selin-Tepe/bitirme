# pinn-geoid-colorado

GEO4902E tasarım projesi: Colorado 1 cm jeoit deneyi bölgesinde fizik bilgili sinir ağı (PINN) ile (kuazi)jeoit modeli.
PINN, aynı ağın fizik kısıtsız hali (DDN) ve klasik modellerle (ITU LSMSA/LSMHA, CGS, NGS) GSVS17'de aynı kodla karşılaştırılır.

Plan ve takvim: `docs/bitirme2_plani.md`.

## Kurulum
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
# PyTorch: https://pytorch.org/get-started/locally/ (CUDA / MPS / CPU)
pytest
```

## Veri
```bash
python scripts/download_data.py            # hepsi, data/raw/ altına
python scripts/download_data.py --only validation
```
Kaynaklar `configs/data_sources.yaml` içinde (NGS ve ISG açık erişim sayfaları). `data/raw/` git'e eklenmez.

## Durum
- [x] ISG ızgara okuyucu + bilineer örnekleme (`src/pinngeoid/isg.py`)
- [x] Doğrulama metrikleri: ortalaması çıkarılmış STD, baz uzunluğuna göre eğim RMS (`metrics.py`)
- [x] Sabitler (`conventions.py`), ECEF dönüşümleri (`coords.py`), gravite ve GPS/nivelman okuyucuları (`io/`)
- [x] Fizik: Laplace ve temel denklem (`physics.py`), MLP / Fourier ağı (`models/mlp.py`), nokta kütle testleri
- [x] `Predictor` arayüzü, `GridPredictor`, `evaluate.py`, `results.parquet`
- [x] GSVS17 okuyucusu, REFB düzeyleri, `prepare.py`, `train.py`, `run_matrix.py` (Mac/MPS için: `docs/mac_calistirma.md`)
- [x] GSVS17 okuyucusu (`io/gsvs.py`): dosyada **222** istasyon var (SSN 1–223, 77 yok)
- [x] REFB küresel harmonik sentezi (`ggm.py`) ve artık Δg / δg (`residuals.py`)
- [x] RTM (`rtm.py`, 6 Aralık; 12 Aralık kesme kuralı artık gerekmiyor). Gerçek veride (`scripts/check_rtm.py`, 20 000 nokta) karasal artık std 14,78 → 5,50 mGal, hava artığı std 2,81 → 2,26 mGal. Referans yüzey penceresi 7,5′ (5′–20′ karasal gravite artığında denendi, GSVS17 kullanılmadı)
- [x] Klasik modellerin GSVS17 tablosu (`scripts/evaluate_classical.py`, 6 Aralık): ζ için CGS 1,75 · NGS 2,47 · ITU-LSMHA 2,94 · ITU-LSMSA 3,05 cm; N için CGS 1,97 · NGS 2,72 · LSMHA 3,31 · LSMSA 3,52 cm (n=222)
- [ ] PINN / DDN eğitimi

## İndirilen verilerden öğrenilenler (6 Aralık)
- ISG dosyaları: lisans metni başlıktan önce gelir; açılar **DMS** (`36°00'00"`), veri sırası N→S, ellipsoid GRS80, gel-git sistemi **zero-tide** (LSMSA). `isg.py` bunları işler.
- Karasal gravite dosyası mutlak gravite içeriyor (~979 220 mGal, serbest hava anomalisi değil); normal gravite çıkarılması gerekecek. Boylam 0–360.
- GPS/nivelman: boylam 0–360, IGS08 elipsoidal ve NAVD88 ortometrik yükseklik.
- GRAV-D: boylam −180..180, `h` metre, `g` mGal (mutlak).
- REFB: ICGEM `.gfc` biçiminde; pyshtools gerekmeden sentezlenecek.
- GSVS17: `.xlsx`; sütunlar `scripts/inspect_data.py` ile incelenecek.

## Bilinen belirsizlikler
- ISG başlığının `lat max`, `lon min/max`, `nrows`, `ncols`, `nodata` anahtarları gerçek dosyada henüz görülmedi (`scripts/inspect_data.py` ile bakılacak).
- Gel-git sistemi modeller arasında farklı olabilir (LSMSA zero-tide). Tüm modellerin sistemi başlıklardan okunup tabloya yazılacak.

## Gerçek veride bulunan hatalar (6 Aralık)
- GSVS17 dosyasında 222 istasyon var (223 değil).
- REFB `.gfc` dosyasında C00 = 0 yazılı (merkezi terim atlanmış). Sentez T = −GM/r (ζ ≈ −6,4·10⁶ m) veriyordu; `read_gfc` artık C00 = 1 yapıyor.
- RTM: REFB serisi referans yüzeyin altındaki noktalarda analitik devam ettirme olduğu için, referans yüzeyin üstündeki referans kütlenin çekiminin 2 katı eklenir (`rtm._block`). Bu olmadan karasal artık ile RTM korelasyonu −0,24, olunca +0,89–0,94.
- RTM ayrıca: sonuç bölge sınırında (DEM dışı kütle yok) eksik; hava gravitesi için DEM'in 258°E dışındaki noktalarda kesilir.
