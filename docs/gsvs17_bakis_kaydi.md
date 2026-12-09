# GSVS17 bakış kaydı

Tezde raporlanacak: GSVS17'de skorlanan her yapılandırma burada tutulur.

| # | Tarih (TSİ) | Ne skorlandı | Sonuç (ζ STD) | Ayar nasıl seçildi |
|---|---|---|---|---|
| 1 | 6–7 Ara | Geliştirme koşuları: mimari A/C, seyrek veri (24 koşu), T önseli denemeleri | 2,3 cm – metre düzeyi | Kısmen doğrulama, kısmen GSVS17 görüldükten sonra |
| 2 | 8 Ara 23:55 | FINAL: DDN (önselli) ve PINN (önselsiz), 3'er seed; klasik modeller; REFB, REFB+RTM | DDN 3,55 ± 0,58; PINN 34,72 ± 11,72 | Yalnız doğrulama |
| 3 | 9 Ara 00:55–01:20 | FINAL_PRIOR: PINN önselli, 3 seed | 3,16 ± 0,03 (3,12 / 3,18 / 3,18) | 2. bakıştan SONRA karar verildi |
| 4 | 9 Ara 01:55 | RBF_v3b (nokta kütle, düzeltilmiş RTM, ρ=2200); REFB+RTM v2 ve v3 | RBF 6,40; REFB+RTM 2,92 (v2), 2,95 (v3) | RBF: 0,5° bloklu 5 katlı gravite doğrulaması |
| 5 | 9 Ara 02:00–02:15 | Düşük dereceli referans: REFB ve REFB+RTM, nmax 720 ve 1080 (ağ yok) | 720: 11,10 / 7,67; 1080: 7,08 / 5,80 | Sabit ayar (RTM penceresi 15' ve 10') |
| 6 | 9 Ara 02:15–02:40 | FINAL_V3: düzeltilmiş veri (ρ=2200), arazi girdisi + yersel sapma terimi, T önseli; 3'er seed | PINN 3,14 ± 0,02 (3,13 / 3,16 / 3,12); DDN 3,62 ± 0,40 (3,95 / 3,17 / 3,74) | Yalnız doğrulama (L aşaması) |
| 7 | 9 Ara 03:00 | RBF_n1080 ve RBF_n720 | 8,69 ve 8,90 | Gravite çapraz doğrulaması |
| 8 | 9 Ara 03:05–03:19 | FINAL_N: nmax 1080 verisiyle DDN ve PINN, 3'er seed | PINN 5,78 ± 0,10; DDN 5,98 ± 0,27 (ağsız 5,80) | Yalnız doğrulama (N aşaması, 0,5° blok) |
| 9 | 9 Ara 04:10–04:25 | İstasyon yüksekliği düzeltildikten sonra: REFB+RTM (v4, n1080v2) ve RBF (n1080v2, v4) | REFB+RTM 2,93 ve 5,80; RBF_n1080v2 3,24; RBF_v4 5,46 | RBF: gravite çapraz doğrulaması. RTM yoğunluğu 2400: yer gravitesi artık std |
| 10 | 9 Ara 04:15–04:58 | FINAL_V4 ve FINAL_N2: düzeltilmiş veriyle DDN ve PINN, 3'er seed | v4: PINN 3,09 ± 0,10 (3,02 / 3,20 / 3,04), DDN 3,73 ± 0,22 (3,49 / 3,77 / 3,92); n1080v2: PINN 5,83 ± 0,02, DDN 5,87 ± 0,10 | Önceki doğrulama seçimleri aynen |
| 11 | 9 Ara 11:07–11:25 | FINAL_P: nmax 1080 verisi, Fourier ölçeği 4, w_d=10, w_T=0,01, 3000 adım sabit; PINN (w_L=100) ve DDN (w_L=0), 3'er seed | PINN 5,52 ± 0,33 (5,76 / 5,66 / 5,13); DDN 7,24 ± 0,82 (8,10 / 7,14 / 6,49) | GSVS17'siz: tam referans modele (REFB 2190 + RTM) karşı ızgara, `scripts/tune_pseudo.py` |

| 12 | 9 Ara 12:30 | Tanı (model değil): REFB+RTM (v4) ζ artığının enleme, boylama ve gel-git terimi (3 sin²φ − 1) ile regresyonu | Enlem aralığı yalnız 37,21–37,68°; gel-git terimi eğimi −0,03 ± 0,26 (anlamsız), STD 2,92 → 2,92 | Hiçbir ayar seçilmedi; yalnız gel-git hipotezini sınamak için |
| 13 | 9 Ara 12:35 | RBF_survey_n1080v2: anket bazında ofsetli harmonik çözüm (43 anket) | 2,83 cm | Gravite çapraz doğrulaması (derinlik 5 km, w_air 10, λ 0,1); ofsetler yalnız gravite verisinden |
| 14 | 9 Ara 12:40 | RBF_survey_v4: aynısı, 2190 referans (derinlik 35 km, w_air 0,3, λ 30) | 4,48 cm (ofsetsiz 5,46); ağsız REFB+RTM 2,93 | v4 gravite çapraz doğrulaması |
| 15 | 9 Ara 13:00–14:30 | FINAL_S1080: nmax 1080, anket başına ofset (fit_bias=2), Fourier 4, w_d=10, w_T=0,01, 3000 adım; PINN (w_L=10) ve DDN, 3'er seed | PINN 5,34 ± 0,38 (5,66 / 5,44 / 4,91); DDN 7,33 ± 0,83 (8,13 / 7,39 / 6,47) | GSVS17'siz tam referansa karşı ızgara (`tune_pseudo.py` seti 5) |
| 16 | 9 Ara 14:00–14:40 | FINAL_S2190: nmax 2190, anket başına ofset, FINAL_V4 ayarı; PINN ve DDN, 3'er seed | PINN 3,08 ± 0,01 (3,08 / 3,08 / 3,10); DDN 3,73 ± 0,29 (3,95 / 3,39 / 3,83) | Önceki doğrulama seçimi aynen |
| 17 | 9 Ara 15:00–16:15 | FINAL_A1080: FINAL_S1080 ayarı, TÜM gravite verisiyle yeniden eğitim (hold-out yok, sabit 3000 adım); PINN ve DDN, 3'er seed | PINN 4,51 ± 0,72 (4,91 / 4,94 / 3,68); DDN 7,49 ± 0,03 | Ayar hold-out + ızgara kıyasıyla seçildi, sonra tüm veriyle yeniden eğitildi (harmonik çözümle aynı adil koşul) |
| 18 | 9 Ara 17:40 | RBF_survey2_n1080v2: harmonik çözüm, ayar tam referansa karşı ızgara taramasıyla seçildi (derinlik 8 km, w_air 1, λ 0,03, ≥100 noktalı 70 anket) | 3,09 cm (13. satırdaki, gravite CV ile seçilen ayar: 2,83) | Sözde gerçeğe karşı hata (3,68 vs 4,0) ama GSVS17'de kötüleşti: sözde gerçek ince ayar için güvenilir değil; 13. satırın ayarı önceden CV ile seçildiği için o geçerli kalır |
| 19 | 9 Ara 23:45 | LONGWAVE_v4_D20_lam0.01_one: REFB(2190)+RTM + derin kaynaklı (20 km) yumuşak harmonik düzeltme, tek karasal ofset, tüm veri. Ayar, GSVS17 konumlarında klasik 4 modelin ortalamasıyla uyuma göre seçildi (gözlem kullanılmadı) | 2,88 cm (taban REFB+RTM 2,93) | Klasik modellerle uyum 2,84 → 1,51 cm iyileşti ama GSVS17'de anlamlı değişim yok: kalan hata veri değil referans/uzun dalga kaynaklı |
| 20 | 10 Ara 00:45 | REFB_only / REFB_plus_RTM, referans EIGEN-6C4 (data/processed/e6c4, RTM ρ 2400, 7,5'), ağ yok | EIGEN-6C4 tek başına 3,50; + RTM **2,33 cm** (xGEOID17RefB ile 3,99 / 2,93) | Referans değişikliği, önce GSVS17 konumlarında klasik modellerle karşılaştırıldı (gözlem kullanılmadan); EIGEN-6C4 Jiang ve ark. 2026'nın referansı. Gelgit: EIGEN-6C4 tide-free, xGEOID17RefB zero-tide; dönüşüm uygulanmadı, hat boyunca etkisi ~1 mm eğim |
| 21 | 10 Ara 00:00–00:55 | FINAL_E: FINAL_S2190 ayarları değişmeden, referans EIGEN-6C4 (e6c4); PINN ve DDN, 3 seed | PINN 2,36 ± 0,04 (2,40 / 2,35 / 2,32); DDN 2,76 ± 0,57 (3,42 / 2,50 / 2,36) | Ayar değişikliği yok; ağlar tabandan (2,33) ayrışmıyor |
| 22 | 10 Ara 00:58 | RBF_survey_e6c4: harmonik çözüm (anket ofsetleri, v4 ile aynı CV ayarı), EIGEN-6C4 2190 | 2,55 cm | |
| 23 | 10 Ara 01:00 | RBF_survey_e1080: harmonik çözüm, EIGEN-6C4 1080'e kadar çıkarılmış (e1080, RTM ρ 2400, 10'), n1080v2 ile aynı ayar | 2,81 cm | 1080 kurulumu 2190 tabanından (2,33) kötü |
| 24 | 10 Ara 01:05–01:20 | FINAL_EA1080: FINAL_A1080 ayarları (tüm veri), e1080; PINN ve DDN, 3 seed | PINN 4,97 ± 0,78 (4,91 / 5,78 / 4,22); DDN 7,55 ± 0,85 | Ayar değişikliği yok |
Not: Yukarıdaki satırlar GSVS17'de skorlanan her yapılandırmadır. Ayrıca `closed_loop` ve `subset_loop` tanıları (scratchpad) ile `tune_pseudo.py` GSVS17 gözlem değerlerini hiç kullanmaz; yalnız istasyon konumları, REFB 2190 − REFB 1080 farkını ve RTM ζ'sını hesaplamak için kullanıldı. Bunlar skor sayılmaz.

Not (9 Ara akşam): `scripts/make_figures.py` daha önce ölçülmüş modellerin (REFB+RTM, PINN s0, DDN s0, 2190 referans) GSVS17 artıklarını hata haritası için yeniden çizer. Yeni model veya ayar seçimi yoktur; STD'ler 2,92 / 3,07 / 3,94 cm, kayıttaki değerlerle tutarlıdır, yeni bakış sayılmaz.
