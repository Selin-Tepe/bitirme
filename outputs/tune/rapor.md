# DDN ve PINN ayar taraması (yalnız doğrulama, 8 Aralık 2026, Mac)

## Kurulum
- Kod: `pc-tuning` 4312bec + yerel değişiklikler (`code_vs_4312bec.patch`). Değişiklikler commit edilmedi.
- Doğrulama: 1,5° uzamsal bloklar (%20), tek bölme. Eğitim ile doğrulama arasındaki en küçük uzaklık 0,85–0,94 km (tampon bölge yok).
- Ölçü: kazanç = 1 − doğrulama misfit'i / T=0 (REFB+RTM) misfit'i.
- Erken durdurma: her 20 adımda doğrulama, en az 2000, en çok 6000 adım.
- Yeni seçenek: ağırlık azaltma başlangıç ağırlıklarına doğru (T=0'a çeker). Dropout denenmedi.
- GSVS17 okunmadı.

## Aşama D: n=1000 (807 karasal hücre), seed 0, 24 koşu
| Yapı | DDN kazanç % | PINN kazanç % |
|---|---|---|
| Düz MLP | 15,4 | 14,3 |
| Düz MLP + T önseli (w_T=1) | 17,5 | 10,0 |
| Düz MLP, weight decay 1 / 10 | 14,8 / 13,2 | 14,2 / 13,1 |
| Düz MLP, küçük ağ (32×3) | 13,7 | 13,0 |
| Düz MLP, lr 1e-4 | 14,5 | 13,6 |
| Fourier (σ=2), tüm seçenekler | −5,4 … −2,4 | −1,0 … 0,5 |

## Aşama E: DDN (düz MLP + T önseli) ve PINN (düz MLP), 3 seed
| Karasal nokta | DDN % (ort. ± std) | PINN % (ort. ± std) |
|---|---|---|
| 437 | 15,3 ± 3,4 | 15,6 ± 0,4 |
| 807 | 18,8 ± 1,2 | 15,4 ± 1,2 |
| 1437 | 19,2 ± 1,8 | 15,9 ± 1,0 |
| 2472 | 19,4 ± 0,8 | 15,9 ± 0,7 |

DDN 12 eşli koşunun 11'inde önde. 437 noktada net fark yok.

## Sınırlar
- Doğrulama yalnız gravite ölçer. Gravite T'nin türevlerini kısıtlar; bu sonuç jeoit doğruluğunda DDN'in önde olduğunu göstermez.
- Aynı doğrulama kümesi hem erken durdurma hem yapı seçimi için kullanıldı. Sayılar iyimser olabilir.
- Tek uzamsal bölme: seed'ler arası std, bölme seçiminden gelen belirsizliği içermez.
- w_T yalnız 1 değeriyle denendi. PINN'de w_L=1000 sabit tutuldu.

## Dosyalar
`stageDE_results.csv`, `stageD.log`, `stageE.log`, `runs/`

## Jeoit kontrolü (GPS/nivelman, 480 nokta; Selin'in onayıyla)
GSVS17 dosyasından yalnız istasyon koordinatları okundu (30 km içindeki noktalar elendi). Ayrıntı: `gpsbm_check.txt`.

| Model | STD (cm) |
|---|---|
| REFB+RTM (taban) | 24,3 |
| DDN + T önseli, 12 koşu | 23,6 – 26,5 |
| PINN, önselsiz, 12 koşu | 26,0 – 297,0 |
| DDN, önselsiz (n=1000, seed 0) | 218,3 |
| PINN + T önseli (n=1000, seed 0) | 24,5 |

- Önselsiz modellerde T metre düzeyinde kayıyor. Kayma bu iki örnekte önselle kayboluyor; Laplace terimi tek başına engellemiyor.
- Yukarıdaki Aşama E karşılaştırması bu yüzden jeoit için adil değil: yalnız DDN'de önsel vardı.
- Önselli modeller tabandan ayırt edilemiyor. Bu kontrol (N ve ζ farkı, nivelman hatası) santimetre düzeyini çözemez.
