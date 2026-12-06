# Mac'te çalıştırma (Apple Silicon, MPS)

Depo herkese açık, klonlamak için giriş gerekmez. Veri (`data/raw`) git'e girmez; mevcut klasördeki veriyi kopyala.

```bash
git clone https://github.com/Selin-Tepe/bitirme && cd bitirme
git checkout train-core            # birleştirildikten sonra gerek yok
cp -R ~/Downloads/bitirme-init-scaffold/data/raw data/raw     # indirdiğin veri
python3 -m venv .venv && source .venv/bin/activate
pip install numpy scipy pandas pyarrow matplotlib openpyxl pyyaml requests pytest numba
pip install torch
python -c "import torch; print(torch.__version__, torch.backends.mps.is_available())"
```
`pip install torch` Python 3.15 için paket bulamazsa (olası, 3.15 çok yeni) Python 3.13 kurup (`python.org`) venv'i onunla aç:
`/Library/Frameworks/Python.framework/Versions/3.13/bin/python3 -m venv .venv`.
Eğitim varsayılan olarak **CPU**'da çalışır. Apple GPU (MPS) torch 2.15 / macOS 14 / M3 ile ilk katmanda çöküyor ve bu çökme yakalanamıyor; yine de denemek istersen `--device mps` ver (float32). Ölçülen: 300 adım ≈ 14 sn CPU'da, yani 6000 adım ≈ 5 dk.

## 1. Hazırlık (bir kez, ~10–20 dk, ~2–4 GB bellek)
```bash
pytest -q                                   # testler (torch'lu testler dahil)
python scripts/prepare.py                   # REFB seviye önbelleği + artık gravite + arazi tavanı
```
Çıktıdaki artık gravite satırlarına bak: terrestrial ve airborne için std'ler birkaç ila birkaç on mGal olmalı.
RTM (arazi düzeltmesi) artık varsayılan olarak uygulanır (`--no-rtm` ile kapatılır; numba gerekir). Karasal artık std'nin RTM'siz ≈ 14,8 mGal'den ≈ 5,5 mGal'e inmesi beklenir (20 000 nokta örneğinde ölçüldü). Yalın sıçramalar `outlier` olarak işaretlenir ve eğitimde kullanılmaz. Yüzlerce mGal std ise yükseklik ya da birim hatası vardır: o çıktıyı bana yapıştır.

## 2. Kısa deneme (≈ 1 dk)
```bash
python scripts/train.py --mode pinn --arch A --n-terrestrial 500 --seed 0 --steps 300
```
Ölçülen süreyi (`wall`) bana yaz: tüm matrisi buna göre planlarım.

## 3. Gerçek koşular
```bash
python scripts/run_matrix.py --family arch          # PINN/DDN × A/C, tüm veri
python scripts/run_matrix.py --family sparse --arch A --dry-run   # 24 koşu, önce listeyi gör
```
Sonuçlar `outputs/results.parquet` ve `outputs/runs/<koşu>/` altına yazılır. GSVS17 her koşuda yalnızca
eğitim bittikten sonra bir kez okunur; eğitimde, erken durdurmada ya da ayarda kullanılmaz.
