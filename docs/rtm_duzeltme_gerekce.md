# RTM geri ekleme düzeltmesinin gerekçesi (10 Aralık 2026)

## Ne değişti
1. **Potansiyelin harmonik düzeltmesi.** İstasyon RTM referans yüzeyinin altında kaldığında (vadi tabanı, düzgünleştirilmiş referans yüzeyi üstte) RTM kütleleri istasyonun "içinde" kalır ve alan harmonik değildir. Gravite için Forsberg (1984) düzeltmesi zaten uygulanıyordu:
   δg = −4πGρ·d,  d = max(H_ref − H_P, 0)
   Potansiyel için eşleniği yoktu. dV/dh = −g_z bağıntısını istasyondan referans yüzeyine (d = 0, düzeltme sıfır) integre edince:
   δV = −∫₀^d 4πGρ·s ds = −2πGρ·d²,  δζ = δV/γ
   Büyüklük: ρ = 2400 kg/m³ için d = 500 m'de 2,6 cm; d = 800 m'de 6,6 cm. Kodda önceden "≈1 cm, ihmal" diye yazılmıştı; bu tahmin dağlık istasyonlar için yanlıştı.
2. **GSVS17 istasyon yüksekliği.** RTM ζ, h_ell + 18 m yaklaşımı yerine ölçülmüş H_ortho ile (DEM tabanı) hesaplanıyor. Bu, karasal gravite için 221d8a2 commit'inde yapılan düzeltmenin aynısı; iki terim artık aynı yükseklik kuralını kullanıyor.

## Kaynak
- Forsberg, R. (1984). A study of terrain reductions, density anomalies and geophysical inversion methods in gravity field modelling. OSU Report 355. Gravite terimi −4πGρ(H_ref − H) buradan.
- Potansiyel terimi −2πGρd² yukarıdaki integrasyonla elde edildi (sonsuz Bouguer plakası yaklaşımı). Literatürde aynı terimin yayımlanmış bir kaynağını bu oturumda doğrulayamadım; tezde türetim olarak verilmeli, kaynak gösterilecekse önce kontrol edilmeli.

## GSVS17 ile ilişkisi (açık beyan)
- Düzeltmeye, GSVS17 artık haritasında −106,8° (Wolf Creek geçidi) civarında görülen kısa bir sıçramayı incelerken bakıldı. Yani **inceleme bir GSVS17 bakışıyla tetiklendi**.
- Düzeltmenin kendisi serbest parametre içermez (ρ ve pencere önceden, gravite verisine göre seçilmişti) ve GSVS17'ye göre seçilmedi. Uygulamadan önce GSVS17 gözlemi kullanmadan klasik modellerle uyuma bakıldı (CGS 2,41 → 2,33; NGS 2,55 → 2,49; ITU 2,74–2,90 → 2,81–2,95, yani karışık).
- GSVS17 etkisi küçük ve işareti referansa bağlı: EIGEN-6C4 tabanında 2,33 → 2,20, xGEOID17RefB tabanında 2,93 → 3,06 (bakış 25–26). Bu nedenle **iyileşmenin asıl kaynağı referans modeli değişikliğidir (2,93 → 2,33), RTM düzeltmesi değil**; düzeltme fizik gereği tutuluyor ve etkisi tezde ±0,13 cm belirsizlikle verilmeli.
- Eğitim artıkları eski RTM ile hesaplandı; potansiyel teriminin karasal anomaliye etkisi 2δV/r ≈ 0,01 mGal, ihmal edilebilir.
