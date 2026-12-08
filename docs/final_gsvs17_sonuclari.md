# Final GSVS17 değerlendirmesi (8–9 Aralık 2026)

Kod: `5ce4c76`. Bilgisayar: Windows, RTX 3050 Ti (cuda), Python 3.12, torch 2.14.1+cu126.
Komut: `python scripts/tune_sweep.py --stage FINAL --workers 1 --device cuda`.
Ayarlar koşudan önce yalnız doğrulamaya göre sabitlendi. Sonuçlar görüldükten sonra hiçbir ayar değiştirilmedi.

**Önemli:** Bu, GSVS17'ye ilk bakış değildir. 6–7 Aralık geliştirme koşuları da GSVS17'de skorlandı (aşağıdaki tablo). Tezde "GSVS17 yalnız bir kez kullanıldı" yazılmamalı.

## Önceki GSVS17 sonuçları (ζ STD, 3 seed)

| Tarih ve ayar | PINN (cm) | DDN (cm) |
|---|---|---|
| 7 Ara sabah: Fourier ağ (C), w_L=1000, lr 3e-4, 0,5° blok, önsel yok (ortalama, 500–4000 nokta) | 3,35 – 3,92 | 8,0 – 11,6 |
| 7 Ara: düz ağ (A), 1,5° blok, önsel yok | 113 – 119 | 195 – 267 |
| 7 Ara: düz ağ (A), T önseli ikisinde de (α_T=10), commit 4312bec | 2,97 ± 0,14 | 3,42 ± 0,30 |

İlk satırın kaynağı `sparse_results_24.csv`. Son iki satır proje konuşmasındaki 7 Aralık raporundan alındı, bu koşuda yeniden üretilmedi.

## GSVS17 sonuçları (ζ, 222 istasyon)

| Model | STD (cm) | Ortalama fark (m) |
|---|---|---|
| CGS (FFTDB) | 1,75 | +0,87 (tide-free) |
| NGS (SHAWG) | 2,47 | +0,87 |
| REFB + RTM (ağ yok) | 2,92 | +0,10 |
| ITU LSMHA | 2,94 | +0,05 |
| ITU LSMSA | 3,05 | +0,04 |
| **DDN** (w_T=1, 3 seed) | **3,55 ± 0,58** (3,13 / 4,21 / 3,30) | +0,10 … +0,11 |
| REFB (yalnız) | 3,99 | +0,12 |
| **PINN** (önselsiz, 3 seed) | **34,72 ± 11,72** (23,16 / 34,41 / 46,59) | −7,6 … −9,1 |

Klasik modellerin geoit (N) değerleri ve GPS/nivelman karşılaştırması: `outputs/gate_report.txt`.

## Yorum

- DDN, REFB+RTM tabanını geçemiyor (üç seed de 2,92 cm'nin üzerinde). Ağın öğrendiği düzeltme bu hatta katkı sağlamıyor.
- PINN açık biçimde daha kötü. Ortalama farkın −8 m civarında olması, T'nin seviyesinin kaydığını gösteriyor.
- Bu kayma koşudan önce biliniyordu (`outputs/tune/rapor.md`, GPS/nivelman kontrolü): T önseli olmayan modellerde T metre düzeyinde kayıyor ve Laplace terimi bunu tek başına engellemiyor.
- Final ayarlarında T önseli yalnız DDN'de vardı. Bu yüzden tablo "PINN, DDN'den kötü" sonucunu yöntem olarak kanıtlamaz; önselli DDN ile önselsiz PINN'i karşılaştırır.

## Sınırlar

- Gel-git sistemi dönüşümü uygulanmadı.
- Klasik modellerin yayımlanmış STD değerleriyle birebir karşılaştırma bu koşuda yeniden yapılmadı.
- GPR tabloda yok (jeoit yüksekliği üretmiyor).
- GSVS17 hata haritaları henüz çizilmedi.
