# Sonuçlar bölümü iskeleti (taslak, 13 Aralık)

Tüm sayılar `results/kaggle_final_matrix/` (105 koşu, GSVS17 ζ STD, cm, 222 istasyon). Ayarlar koşudan önce sabitti (FINAL_E, FINAL_EA, FINAL_EA1080); hiçbiri GSVS17'ye göre seçilmedi. GSVS17'ye toplam bakış sayısı `docs/gsvs17_bakis_kaydi.md` içinde.

## 4.1 Doğrulama ve ağsız taban
- Kaggle'da yeniden üretilen veriyle FINAL_EA tekrarı: PINN 2,19, DDN 2,41 → 10 Aralık sonuçlarıyla aynı. Yani hat tekrarlanabilir (tezde tek cümle + kapı tablosu).
- Taban (EIGEN-6C4 + RTM, ağ yok): 2,20 cm. Klasik modeller: CGS 1,75, NGS 2,47, ITU LSMHA 2,94, LSMSA 3,05.

## 4.2 PINN ve DDN, tüm veri (10 seed)
| Model | STD (cm) |
|---|---|
| PINN | 2,20 ± 0,02 |
| DDN | 2,44 ± 0,14 |
| Ağsız taban | 2,20 |
- Eşleşmiş fark DDN − PINN = 0,24 ± 0,15 cm, PINN 10/10 seed'de daha iyi (p = 0,001).
- **Yazılacak dürüst cümle:** PINN, DDN'den tutarlı biçimde iyi ve çok daha kararlı; ama ağsız tabandan ayrışmıyor (fark < seed std'si). PINN'in kazancı tabana göre değil DDN'e göre.

## 4.3 Seyrek veri eğrisi (Genişletilebilirlik kısıtı, birinci kanıt)
| n | PINN | DDN | eşleşmiş fark (DDN−PINN) | PINN daha iyi seed | p |
|---|---|---|---|---|---|
| 500 | 2,30 ± 0,19 | 3,40 ± 0,87 | 1,10 ± 0,94 | 4/5 | 0,058 |
| 1000 | 2,27 ± 0,10 | 3,23 ± 0,64 | 0,96 ± 0,63 | 5/5 | 0,027 |
| 2000 | 2,20 ± 0,05 | 2,90 ± 0,70 | 0,70 ± 0,70 | 5/5 | 0,090 |
| 4000 | 2,18 ± 0,05 | 2,90 ± 0,77 | 0,73 ± 0,74 | 4/5 | 0,094 |
- PINN her n'de ≈ 2,2 (taban düzeyi): veri azalınca bozulmuyor. DDN ise seed'e göre 2,0–4,6 arasında dağılıyor.
- Kanıt gücü: yön tutarlı, ama 5 seed ve dört karşılaştırma ile tek tek p-değerleri sınırda (0,03–0,09). "Belirgin üstün" yerine "tutarlı biçimde daha kararlı" yaz. Seed sayısı artırılırsa netleşir.
- Önemli yorum: PINN'in dayanıklılığı, ağın referansın üstüne az şey eklemesinden de gelir (taban zaten 2,20). Bu, "PINN seyrek veride yeni bilgi çıkarır" iddiası DEĞİL.
- Not: yalnız karasal gravite seyreltildi, havadan veri tam kaldı.

## 4.4 Laplace ağırlığı ablasyonu (n = 1000)
w_L = 0 (DDN) 3,23 ± 0,64; 10 → 2,24 ± 0,05; 100 → 2,45 ± 0,23; 1000 → 2,27 ± 0,10; 10000 → 2,19 ± 0,03 (3 seed, 1000'de 5 seed).
- Laplace terimi açıkken (w_L ≥ 10) sonuç DDN'den iyi; ağırlık arttıkça monoton bir iyileşme yok (100'deki yükselme seed saçılmasıyla uyumlu). Sonuç: fizik terimi var/yok farkı belirleyici, ağırlığın ince ayarı değil. Ayar seçimi için kullanılmadı.

## 4.5 Mekânsal blok dışarıda bırakma (Genişletilebilirlik, ikinci kanıt)
| Bant (boylam) | n | taban içi | PINN içi | DDN içi |
|---|---|---|---|---|
| 252–253 | 58 | 1,59 | 1,55 ± 0,03 | 2,15 ± 0,73 |
| 253–254 | 86 | 2,10 | 2,17 ± 0,08 | 2,34 ± 0,58 |
| 254–255 | 78 | 1,97 | 2,06 ± 0,05 | 1,96 ± 0,29 |
- Banttaki tüm gravite verisi çıkarıldığında PINN tabana oturuyor (±0,1 cm), DDN yine daha değişken. Bant dışı STD (PINN 1,9–2,4; DDN 2,5–3,2) PINN'de daha iyi. Ağ, verisiz bölgede bozulmuyor ama iyileştirme de üretmiyor.
- Yazılacak sınırlama: bu test aktarılabilirlik değil, bölge içi dışarıda bırakma testidir; "başka bölgeye aktarıldı" denmez.

## 4.6 Pilot: sentetik etiketle yoğunlaştırma (negatif sonuç)
1080 derece referansta, EIGEN-6C4'ün 1081–2190 bandından sentetik bozukluk etiketleri (10', 5', 3'): PINN 4,92 / 4,58 / 4,98, DDN 8,03 / 8,98 / 9,30; etiketsiz kurulum PINN 4,97, DDN 7,55. Etiketler 2,2 düzeyine getirmedi, DDN'i kötüleştirdi.
- Dürüst yorum: bu kurulum (FINAL_EA1080 ayarı, etiket ağırlığı w_d = 10, 3000 adım, tek ağırlık) Jiang ve ark.'nın yaklaşımını yeniden üretmiyor; sonuç "yöntem işe yaramaz" değil, "bu kurulumda yaramadı". Etiket üretimi 2190 alanının kendisini örnekliyor; ağın bunu öğrenememesi kapasite/optimizasyon sorunuyla uyumlu (bkz. sentetik gürültüsüz test, PINN 5,3 cm). Gelecek çalışma olarak yaz; etiket doğruluğunu ayrıca kontrol etmeden daha fazla yorum yapma.

## 4.7 Kısıt değerlendirmesi (Form Kısım D)
- **Uygulanabilirlik:** tek T4 GPU'da eğitim ≈ 1–4 dk (`wall_s`), STD ≈ 2,2 cm ≤ 3 cm hedef → sağlandı.
- **Genişletilebilirlik:** seyrek veri ve blok dışarıda bırakma testlerinde PINN taban düzeyinde kalıyor, DDN'den kararlı → kısmen sağlandı (başka bölge denenmedi).
- **Ekonomik:** GPU saati maliyeti ve gravite ölçme maliyeti kıyası henüz hesaplanmadı (süre verisi `wall_s` sütununda hazır).
