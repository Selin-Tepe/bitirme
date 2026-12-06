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
- [ ] Gravite / GPS-nivelman / GSVS17 okuyucuları (dosya biçimleri indirilince doğrulanacak)
- [ ] REFB küresel harmonik sentezi ve artık Δg / δg
- [ ] RTM (12 Aralık kesme kuralı: çalışmazsa RTM'siz devam)
- [ ] Klasik modellerin GSVS17 tablosu
- [ ] PINN / DDN eğitimi

## Bilinen belirsizlikler
- ISG dosya başlığındaki anahtar adları ("lat min", "nrows" vb.) bir örnek dosyayla doğrulanmadı; testler sentetik başlıkla yazıldı. İlk gerçek dosyada `read_isg` çalıştırılıp başlık kontrol edilecek.
- Ellipsoid ve gel-git sistemi ISG sayfalarında belirtilmiyor; dosya başlıklarından okunup tabloya yazılacak.
