# Özet: hata arama ve doğruluk (8–9 Aralık 2026)

Tüm değerler GSVS17 ζ STD, cm, 222 istasyon. Ağlar için 3 seed ortalaması ± std.

## Bulunan ve düzeltilen hatalar
1. **RTM harmonik süreklilik düzeltmesi** blok başına uygulanıyordu; istasyona özgü olmalıydı (commit dda2d49). Yer verisi artığı std 6,24 → 5,80.
2. **RTM için istasyon yüksekliği** `h_ell − (−18 m)` ile çevriliyordu. Gerçek jeoit sabit değilden birkaç metre farklı olduğundan istasyonlar arazinin içinde kalıyor, doğu ovalarında bile +1,3 mGal'lik, konuma bağlı bir kayma doğuyordu (commit 221d8a2). Düzeltmeden sonra 1080 dereceli veride yalnız yer verisiyle çözümün hatası ~15 cm → ~7 cm (iç sınama), GSVS17'de RBF 8,69 → 3,24.
3. Yer gravitesine atmosfer düzeltmesi eklendi; RTM yoğunluğu 2400 kg/m³ (yer gravitesi artık std ile seçildi, GSVS17 ile değil).
4. Seviye kayması: T önseli ve yer ofseti (fit-bias) eklendi. Önselsiz PINN −8 m seviye kaymasıyla 34,7 cm çıkmıştı.

## Sonuçlar
| Model | STD |
|---|---|
| CGS / NGS / ITU LSMHA / ITU LSMSA | 1,75 / 2,47 / 2,94 / 3,05 |
| REFB (2190) / REFB+RTM | 3,99 / 2,93 |
| **PINN, 2190 referans, düzeltilmiş veri** | **3,09 ± 0,10** |
| DDN, aynı veri | 3,73 ± 0,22 |
| RBF (harmonik), 2190 referans | 5,46 |
| REFB (1080) / REFB+RTM | 7,08 / 5,80 |
| **RBF (harmonik), 1080 referans** | **3,24** |
| PINN / DDN, 1080, düz ağ | 5,83 ± 0,02 / 5,87 ± 0,10 |
| PINN / DDN, 1080, ayarlı (Fourier) | 5,52 ± 0,33 / 7,24 ± 0,82 |

## Makalelerle karşılaştırma
- Jiang, Tu ve Li 2026: PINN 2,1; DDN 2,9; CGS 2,0; NGS 2,4; 9 modelin ortalaması 2,6. Bizim PINN'imiz (3,09) onların PINN'inin 1 cm gerisinde. Onlar EIGEN-6C4'ü yalnız 1080 dereceye kadar çıkarıyor ve etiketleri 1081–2190 derece sentetik + RTM ile kuruyor; bizim ağlarımız 1080 referansında öğrenemedi.
- Wang ve ark. 2021: 14 grup, GSVS17'de 1,2–3,4 cm. PINN 3,09 bu aralığın içinde, ama ağsız REFB+RTM (2,93) da öyle.
- Klasik modellerle (1,75–3,05) PINN yakın, CGS'nin gerisinde.
- GSVS17'nin kendi doğruluğu ζ için ~1,2 cm.

## Dürüst yorum (tez için)
- 2190 referansta hiçbir ağ ağsız REFB+RTM'yi (2,93) geçmedi. Referans (xGEOID17RefB) GRAV-D'yi zaten içeriyor, öğrenilecek az şey kalıyor. Bunu "veri/fizik sorunu" diye yaz, GSVS17 üzerinde ayar yapma.
- PINN–DDN farkı 2190'da 0,64 cm, seed std'lerinden (0,10 ve 0,22) büyük: PINN daha iyi ve daha kararlı. 1080'de ayarlı ağlarda da PINN daha iyi (5,52 vs 7,24), ama ikisi de harmonik çözümün (3,24) ve ağsız tabanın (5,80) gerisinde ya da yanında.
- Gravite blok doğrulaması geoit kalitesine çok az duyarlı: RBF'nin doğrulama kazancı ~%5, geoit kazancı 5,80 → 3,24. Bu yüzden ağ ayarı için GSVS17'siz bir kıyas (tam referans modele karşı ızgara) kullandım; REFB 2190 ile veriler ilişkili olduğundan bu bağımsız doğru sayılmaz.
- Ağların 1080'de öğrenememesinin nedeni çözülemedi: serbest ağlar veriyi iyi uyduruyor ama veri dışında dalgalanıyor; Laplace terimi (PINN) bunu azaltıyor ama yetmiyor.

## Sınırlar
Gel-git dönüşümü uygulanmadı. Hata haritaları çizilmedi. Yayımlanmış klasik STD'lerle birebir kıyas yeniden yapılmadı. Her GSVS17 bakışı `docs/gsvs17_bakis_kaydi.md` içinde.
