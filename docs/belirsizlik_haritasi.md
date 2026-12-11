# PINN quasigeoid belirsizlik haritası (10 Aralık 2026)

Üretim: `python scripts/uncertainty.py --device cuda` (yalnız çizim: `--replot`). Çıktılar `outputs/uncertainty/` içinde: `uncertainty_map.png`, `uncertainty_grid.csv`, `uncertainty_gpsbm.csv`. GSVS17 gözlemleri okunmadı.

## Bileşenler (bağımsız varsayılıp karesel toplandı)
| Bileşen | Nasıl hesaplandı | Medyan | %95 |
|---|---|---|---|
| Ağ (veri ve seed) | Final PINN ayarıyla 10 eğitim; her birinde 0,5° blokların onda biri çıkarıldı (delete-block jackknife) | 0,52 cm | 0,83 cm |
| RTM parametreleri | Yoğunluk 2200/2400/2670, referans penceresi 5/7,5/10 dakika | 0,47 cm | 2,22 cm |
| Referans model | EIGEN-6C4 katsayı hatalarının 2190 dereceye kadar toplamı; bölge için tek sayı (küresel ortalama) | 3,44 cm | |
| Toplam | | 3,52 cm | 4,15 cm |

## Yorum (tez için)
- Mekânsal yapıyı RTM bileşeni veriyor: belirsizlik dağlık kesimde yoğunlaşıyor (3000 m üstünde RTM medyanı 1,6 cm, 1600 m altında 0,2 cm). Yayımlanmış dört modelin birbirinden farkı da aynı yerlerde büyüyor (sıra korelasyonu: toplam için +0,52, yalnız ağ için +0,29).
- Ağ topluluğunun saçılması küçük (0,5 cm). Bunun nedeni ağın referansın üstüne az şey eklemesi (eğitim kaybı 0,95); ağın "emin" olması değil.
- Toplamın büyük kısmı sabit bir sayıdan, referans modelin formel hatasından geliyor. Bu küresel bir ortalama olduğu için iyi ölçülmüş bu bölgede büyük olasılıkla kötümser. Daha önce ölçülen 2,2 cm'lik GSVS17 farkı da bunu düşündürüyor (bu bir ayar için kullanılmadı).

## Kontrol
- Yayımlanmış dört modelin ortalamasıyla karşılaştırma (modellerin hepsinin kapsadığı %73'lük alan): PINN farkının std'si 2,96 cm. Noktaların %98'i 2 σ_toplam içinde; referans terimi olmadan yalnız %49'u içinde. Yani ağ ve RTM terimleri tek başına belirsizliği belirgin biçimde küçük gösterir.
- GPS/nivelman (194 nokta): artık std 6,0 cm, σ_toplam medyanı 3,6 cm; artık büyüklüğü ile σ arasında sıra korelasyonu 0,00. Bu noktaların kendi gürültüsü büyük olduğundan haritayı ne doğrulayabiliyor ne de çürütebiliyor.

## Sınırlar
- Harita istatistiksel olarak kalibre edilmiş bir güven aralığı değildir. Tüm üyelerde ortak veri hataları, gelgit sistemi ve yöntem hataları içinde yoktur.
- RTM duyarlılığı yalnız seçilen parametre aralığını yansıtır.
- Toplama, bileşenlerin bağımsız olduğunu varsayar.
