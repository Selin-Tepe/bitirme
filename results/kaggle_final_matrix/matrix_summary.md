# Final matrix özeti (GSVS17 ζ STD, cm)

## 1. Seyrek veri eğrisi (hold-out + erken durdurma, EIGEN-6C4+RTM)

| n (karasal) | PINN | DDN | DDN − PINN (eşleşmiş, ± sd) | PINN daha iyi seed | p (eşleşmiş t) | seed |
|---|---|---|---|---|---|---|
| 500 | 2.30 ± 0.19 | 3.40 ± 0.87 | 1.10 ± 0.94 | 4/5 | 0.058 | 5 |
| 1000 | 2.27 ± 0.10 | 3.23 ± 0.64 | 0.96 ± 0.63 | 5/5 | 0.027 | 5 |
| 2000 | 2.20 ± 0.05 | 2.90 ± 0.70 | 0.70 ± 0.70 | 5/5 | 0.090 | 5 |
| 4000 | 2.18 ± 0.05 | 2.90 ± 0.77 | 0.73 ± 0.74 | 4/5 | 0.094 | 5 |

## 2. Laplace ağırlığı ablasyonu (n=1000; yalnız ablasyon, ayar seçimi için KULLANILMAZ)

| w_L | STD (cm) | seed |
|---|---|---|
| 0 (DDN) | 3.23 ± 0.64 | 5 |
| 10 | 2.24 ± 0.05 | 3 |
| 100 | 2.45 ± 0.23 | 3 |
| 1000 (nihai PINN) | 2.27 ± 0.10 | 5 |
| 10000 | 2.19 ± 0.03 | 3 |

## 3. Tüm veriyle (FINAL_EA ayarı), seed sayısı arttırılmış

- PINN 2.20 ± 0.02 (n=10), DDN 2.44 ± 0.14 (n=10)
- DDN − PINN eşleşmiş fark 0.24 ± 0.15 cm, PINN 10/10 seed'de daha iyi, p = 0.001
- Ağsız taban (EIGEN-6C4 + RTM): 2,20 cm (kayıttan, tek sayı)

## 4. Mekânsal blok dışarıda bırakma (banttaki TÜM gravite verisi çıkarıldı; GSVS17 istasyonları bant içi/dışı ayrı)

| bant (boylam) | n istasyon | ağsız (REFB+RTM) içi | PINN içi | DDN içi | PINN dışı | DDN dışı | seed |
|---|---|---|---|---|---|---|---|
| 252–253 | 58 | 1.59 | 1.55 ± 0.03 | 2.15 ± 0.73 | 2.41 | 3.17 | 3 |
| 253–254 | 86 | 2.10 | 2.17 ± 0.08 | 2.34 ± 0.58 | 1.89 | 2.49 | 3 |
| 254–255 | 78 | 1.97 | 2.06 ± 0.05 | 1.96 ± 0.29 | 2.08 | 2.67 | 3 |

Okuma: bant içi STD, ağsız tabana yakınsa model dışarıda bırakılan bölgede 'tabana düşüyor' demektir (kötü değil); tabandan kötüyse veri olmayan yerde ağ bozuyor.

## 5. Yön 2 pilotu: sentetik etiketle yoğunlaştırma (referans 1080 derece; etiket aralığı arcmin)

Karşılaştırma (etiketsiz, kayıttan): PINN 4,97 ± 0,78, DDN 7,55 ± 0,85, harmonik 2,81; 2190 referans tabanı 2,20.

| etiket aralığı | PINN | DDN | seed |
|---|---|---|---|
| 3' | 4.98 ± 0.74 | 9.30 ± 0.29 | 3 |
| 5' | 4.58 ± 0.55 | 8.98 ± 0.07 | 3 |
| 10' | 4.92 ± 0.93 | 8.03 ± 1.09 | 3 |

Not: Her satır GSVS17'de bir bakıştır; `docs/gsvs17_bakis_kaydi.md`'ye 'ayarsız matris, ayarlar FINAL_E ile aynı' diye tek satırla eklenir.
