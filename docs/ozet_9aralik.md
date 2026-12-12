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

## Sonraki gün eklemeleri (9 Aralık öğleden sonra)
- **Anket başına ofset:** yer gravitesinde anketlerin ortalama artığı ~1,4 mGal dağılıyor. Harmonik çözümde her büyük ankete (43 anket) ayrı sabit koyunca GSVS17 STD **2,83 cm** (1080 referans; ofsetsiz 3,24). Bu, ağsız 2190 referansın (2,93) altında. 2190 referansta 5,46 → 4,48, ağsız referansı geçmedi.
- Aynı ofsetler PINN/DDN'e de eklendi (`--fit-bias 2`): 2190'da PINN 3,08 ± 0,01, DDN 3,73 ± 0,29; 1080'de PINN 5,34 ± 0,38, DDN 7,33 ± 0,83. Ağlar bundan yararlanamadı.
- **Gel-git:** GSVS17 istasyonları enlemde yalnız 37,21–37,68°'de; permanent gel-git terimi bu hatta en çok birkaç mm eğim yaratır ve artıklarda enlem eğilimi yok. 1 cm'lik farkın nedeni bu değil. Formül uygulanmadı.
- Sonuç: gravite verisini en iyi kullanan yöntem harmonik (nokta kütle) çözüm; PINN, DDN'den tutarlı biçimde iyi (3,08 vs 3,73 ve 5,34 vs 7,33) ama harmonik çözümün gerisinde.

## PINN neden harmonik çözümün gerisinde? (kontrollü deney, GSVS17 ölçümü yok)
Bilinen cevap: tam referans modelin 1081–2190 derece kısmı. Aynı konumlarda yapay gravite üretildi, her yöntem aynı veriyle eğitildi, sonuç GSVS17 istasyon konumlarında ve bir ızgarada gerçeğe karşı ölçüldü (`scripts/diagnose_pinn.py`, sinyal std 6,85 cm).
1. **Hold-out boşlukları.** Harmonik çözüm ayarı çapraz doğrulamayla seçip tüm veriyle çözülüyor; ağlar %20 bloğu hiç görmüyor. Aynı çözücü %80 veriyle 6–15 cm hata veriyor, tüm veriyle 1,1 cm. Karşılaştırma bu yüzden adil değildi. Tüm veriyle yeniden eğitince PINN 5,34 → 4,51 cm (3 seed: 4,91 / 4,94 / 3,68), DDN 7,49.
2. **Ağın kapasitesi/eğitimi.** Gürültüsüz veride ve tüm veriyle bile en iyi PINN ayarı 4,8–5,3 cm hata veriyor (harmonik: 1,1 cm). Daha yüksek Fourier ölçeği, daha geniş ağ, daha uzun eğitim, L-BFGS, farklı öğrenme hızı, T önseli denendi; hiçbiri harmonik düzeye yaklaşmadı. DDN eğitim verisini neredeyse tam uyduruyor (kalan uyumsuzluk 0,03) ama veri olmayan yerde 7,5 cm hata veriyor: Laplace cezası gerekli. PINN'de ise Laplace cezası ile veri terimi çekişiyor ve eğitim uyumsuzluğu 0,3–0,8'de kalıyor.
3. **Neden:** harmonik çözüm Laplace koşulunu yapısı gereği sağlıyor ve doğrusal en küçük kareler olarak tam çözülüyor; PINN aynı alanı Adam ile ve yumuşak ceza ile arıyor. Birkaç km dalga boylu bir harmonik alan yükseklikle hızla söndüğü için bu eniyileme zor.
4. **Makalelerle uyum:** Jiang ve ark. 2026'da da PINN, DDN'den iyi (2,1 ve 2,9); biz de aynı yönü görüyoruz (4,51 ve 7,49; 3,08 ve 3,73). Onların ağı CNN+MLP ve etiketleri EIGEN-6C4'ün 1081–2190 derece sentetik değerleriyle yoğunlaştırıyor; bizde bu yok, bu da farkın makul bir kaynağı (ölçülmedi).
- **Öneri:** tezde harmonik (nokta kütle) çözümü klasik karşılaştırma olarak, PINN'i ise "yumuşak fizik kısıtlı ağ" olarak sun; PINN'in DDN'e üstünlüğü tutarlı ama harmonik çözümü geçmiyor. Sonraki adım: harmonik taban + PINN artığı (hibrit) veya sentetik etiketlerle yoğunlaştırma; ikisi de denenmedi.

## 10 Aralık gecesi: kök neden referans modeldi

**Teşhis (GSVS17 gözlemi kullanılmadan):** GSVS17 konumlarında bizim çözümümüz ile klasik modeller karşılaştırıldı. Kalan ±5 cm'lik uzun dalga hatası NGS ve ITU modellerinde de vardı, yalnız CGS'de yoktu; bunların ortak noktası xGEOID17RefB referansı. Karasal veriden yumuşak bir düzeltme klasik modellere uyumu artırdı (2,84 → 1,51 cm) ama GSVS17'yi değiştirmedi (2,93 → 2,88): sorun veri işleme değil referanstı. Gözlenen ζ tanımı (N–ζ dönüşümü) kesin Helmert/normal yükseklik dönüşümüyle mm düzeyinde aynı.

**Düzeltme:** referans EIGEN-6C4 (Jiang ve ark. 2026 ile aynı, ICGEM). RTM yoğunluğu (2400) ve penceresi (7,5') EIGEN-6C4 için yalnız gravite artıklarının saçılmasına göre yeniden kontrol edildi, yine en iyisi. Ayrıca RTM geri ekleme terimine potansiyelin harmonik düzeltmesi (−2πGρd²) ve GSVS17'de ölçülmüş yükseklik eklendi (fizik gereği; etkisi ±0,13 cm, referansa göre işareti değişiyor).

**Final tablo (GSVS17 ζ STD, cm; ağlar 3 seed ortalaması ± std):**

| Yöntem | xGEOID17RefB (eski) | EIGEN-6C4 (yeni) |
|---|---|---|
| Referans + RTM (ağ yok) | 2,93 (düzeltmeyle 3,06) | **2,20** |
| PINN | 3,08 ± 0,01 | **2,19 ± 0,01** (tüm veri) / 2,25 ± 0,03 (hold-out) |
| DDN | 3,73 ± 0,29 | 2,41 ± 0,08 (tüm veri) / 2,65 ± 0,61 (hold-out) |
| Harmonik çözüm | 4,48 (2190) / 2,83 (1080) | 2,55 (2190) / 2,81 (1080) |
| 1080 kurulumu (makaledeki gibi) | PINN 5,34 | PINN 4,97 ± 0,78, DDN 7,55 ± 0,85 |
| Klasik modeller | CGS 1,75; NGS 2,47; ITU LSMHA 2,94; LSMSA 3,05 | aynı |

**Yorum:** PINN ile ağsız taban arasındaki fark (0,01 cm) seed saçılmasından küçük: "belirgin fark yok". PINN, DDN'den tutarlı biçimde iyi (2,19 ve 2,41; fark seed std'lerinden büyük). Makaleyle: Jiang ve ark. PINN 2,1, DDN 2,9, CGS 2,0, NGS 2,4; bizim PINN 2,19 cm onların 0,1 cm yakınında, DDN 2,41 onlarınkinden iyi. Bizim klasik model değerlendirmemiz (CGS 1,75, NGS 2,47) onların raporuyla (2,0 / 2,4) uyumlu. Kalan fark: onlarda ağ referansın üstüne 1080 sonrası bandı da öğreniyor; bizde 1080 kurulumu (bakış 23–24) daha kötü çıktı.
**Sınırlar:** EIGEN-6C4 tide-free, diğer girdiler zero-tide; dönüşüm uygulanmadı (hat boyunca ~1 mm). GSVS17'ye 27 kez bakıldı; hepsi kayıtta, hiçbir ayar GSVS17'ye göre seçilmedi, ancak referans değişikliği kararı GSVS17 artık haritasındaki uzun dalga yapısının incelenmesiyle başladı (kayıtta belirtildi).

## 10 Aralık: klasik makine öğrenmesi yöntemleri (bakış 31–36)
EIGEN-6C4 + RTM ağsız tabanının (2,20 cm) üstüne artık düzeltmesi, GSVS17 ζ STD (cm):

| Yöntem | Gravite artığı (PINN/DDN ile aynı veri) | GPS/nivelman artığı (geometrik veri, ayrı sınıf) |
|---|---|---|
| Gradient boosting | 2,12 | 1,97 |
| SVR | 2,71 | 3,20 |
| GPR | 3,57 | 4,11 |
| PINN (3 seed, tüm veri) | 2,19 ± 0,01 | yok |
| DDN (3 seed, tüm veri) | 2,41 ± 0,08 | yok |

- Her iki yolda da eğitim verisindeki blok çapraz doğrulamanın en iyisi gradient boosting'di; GSVS17 sonucu da bununla uyumlu. Tabloda altı sonucun hepsi verilmeli, yalnız en iyisi seçilmemeli.
- Gravite yolunda boosting 2,12: tabandan farkı 0,08 cm, CV kazancı ~%1. Belirgin bir üstünlük sayılmamalı.
- GPS/nivelman yolundaki 1,97, ölçülen geometrik veriden öğrenir; saf gravimetrik modellerle (CGS 1,75, PINN) aynı kategoride değildir. 194 noktadan öğrenilen bir düzeltme yüzeyidir.

## 10 Aralık: CGS tarzı klasik zincir denemesi (bakış 28–30)
- Havadan veriden yumuşak düzeltme (bakış 28): 2,50 cm, kötü.
- Tam zincir (LSC ile aşağı süreklendirme ve 1' gridleme, uzun dalga EIGEN-6C4, 200–800. derece havadan, kısa dalga karasal + RTM): ağsız Stokes ile 2,18 cm, PINN ile 2,21 ± 0,02 cm. Taban 2,20: **belirgin iyileşme yok**.
- Aşağı süreklendirmede ters Poisson yinelemesi yerine harmonik kovaryanslı düzlemsel LSC kullanıldı. Karasal hold-out kazancı çok küçüktü (5,06 → 4,94 mGal); havadan verinin bağımsız karasal blok ortalamalarına katkısı da küçük (1,93 → 1,84 mGal).
- Bu, CGS'nin 1,75 cm'sinin yeniden üretimi değildir: onlarda Helmert yoğuşma ve değiştirilmiş Stokes çekirdeği var. Farkın hangi adımdan geldiği gösterilemedi.

## 9 Aralık akşamı: iyileştirme denemeleri (22:00 onayı)
- **Harmonik çözüm ayar taraması** (sözde gerçeğe karşı, GSVS17 ölçümü yok): en iyi ayar derinlik 8 km, w_air 1, λ 0,03, ≥100 noktalı anket. GSVS17'de bir kez ölçüldü: **3,09 cm** (13. satırdaki CV ile seçilen ayar 2,83 cm). Yani sözde gerçek ince ayar için güvenilir değil; **2,83 cm geçerli sonuç olarak kalıyor** (bakış 18).
- **Hibrit (harmonik + PINN artığı)**, 1080 referans, sözde gerçeğe karşı: yalnız harmonik 3,84 cm, hibrit 3,91–4,04 cm. Ağ ek bir şey katmıyor; GSVS17'de ölçülmedi. (`scripts/hybrid.py`)
- **Sonuç:** bu veri ve bu ağ yapısıyla PINN harmonik çözümü geçmiyor; denenmemiş kalan yol sentetik etiketle yoğunlaştırma (makaledeki gibi) ve hard-harmonik ağ yapısı. 2190 referansta en iyi PINN 3,08 cm, REFB+RTM tek başına 2,93 cm: orada ağın ek katkısı yok.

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
