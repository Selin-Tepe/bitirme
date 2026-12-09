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
