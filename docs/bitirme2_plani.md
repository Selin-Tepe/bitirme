# Bitirme 2 (GEO4902E) planı: karşılaştırmalı PINN jeoit ürünü

**Durum (6 Aralık 2026):** Bitirme 1 raporu (`8624916.docx`) teslim edildi ve değiştirilmeyecek. Bitirme 2'de iki iş var:
1. **Ürün:** Colorado bölgesi için bir PINN jeoit modeli kurmak ve onu başka yöntemlerle karşılaştırmak.
2. **Tez:** Bitirme 1 metnini temel alıp tutarsızlıkları gidererek yeni tezi yazmak. Bunun için önceki iki inceleme raporu, "yazarken düzeltilecekler" listesi olarak kullanılacak.

Önceki plan (`tez_duzeltme_plani.md`) Bitirme 1 raporunu düzeltmeye yönelikti. Bu dosya onun yerine geçiyor. Oradaki madde listesi ve sayı sözlüğü hâlâ geçerli ve aşağıda kullanılıyor.

**Alınan kararlar**
- Şablon sorusu (K-1) şimdilik ertelendi. Yazım aşamasında danışmana sorulacak.
- Kısıtlar (K-2): **Uygulanabilirlik + Genişletilebilirlik + Ekonomik**. Ekonomik kısıt eklendiği için formun Kısım C'sinde ("kısıtlarda değişiklik yapıldı mı?") bunu beyan et.
- Tasarım bileşeni (K-3): Bitirme 2'nin kendisi olacak. Yani ürün ve karşılaştırma.
- Müfredat (K-4): Tamamen çıkarılacak. "Gelecek çalışma" olarak da yazılmayacak.
- Mimari (K-5): Birlikte tasarlanacak. Seçenekler aşağıda, Bölüm 3'te.

---

## 1. Ürün tanımı

**Soru:** Fizik kısıtları (Laplace + temel denklem) eklenmiş bir sinir ağı, aynı ağın fizik kısıtsız haline ve klasik jeoit yöntemlerine göre Colorado'da ne kadar doğru, ne kadar hızlı ve veri seyrekleştiğinde ne kadar dayanıklı?

**Veri:** Tamamı açık erişimli. NGS ve ISG üzerinden kayıt istenmeden indirilebiliyor.
- Karasal gravite (3 MB), GRAV-D hava gravitesi (21 MB), küresel gravite modeli REFB (132 MB), SRTM DEM (35–40°N, 250–258°E), tarihsel GPS/nivelman ([NGS Colorado sayfası](https://geodesy.noaa.gov/GEOID/research/co-cm-experiment))
- GSVS17 doğrulama verisi ([NGS GSVS17](https://geodesy.noaa.gov/GEOID/GSVS17); [ISG](https://isgeoid.polimi.it/Projects/colorado_experiment.html))
- Katılımcıların 1′×1′ jeoit ve kuazijeoit ızgaraları, 15 model, hepsi "PUBLIC" ([ISG](https://isgeoid.polimi.it/Projects/colorado_experiment.html))

**Karşılaştırılacak modeller**

| Grup | Model | Neden |
|---|---|---|
| Senin modelin | **PINN** (Laplace + temel denklem kısıtlı) | Ürünün kendisi |
| Ablasyon | **DDN**: aynı ağ, fizik terimleri kapalı | Fiziğin katkısını ölçmek için; Jiang'ın karşılaştırmasının aynısı |
| Ablasyon (isteğe bağlı) | Yalnız Laplace / yalnız temel denklem | Hangi kısıtın neye yaradığını göstermek için |
| Klasik (hazır ızgara) | **ITU-GRG LSMSA** ve **LSMHA** (Işık et al. 2021) | İTÜ'nün kendi çözümü; jüri açısından en anlamlı karşılaştırma |
| Klasik (hazır ızgara) | **CGS (FFTDB)** | Colorado'nun en iyi modellerinden biri |
| Klasik (hazır ızgara) | **NGS (SHAWG)** | Resmi ABD modeli |
| Referans | Yalnız küresel model (REFB) | "Model hiçbir şey öğrenmeseydi" alt sınırı |

Klasik modelleri yeniden hesaplamana gerek yok. Hazır ızgaraları GSVS17 noktalarına enterpolasyonla taşıyıp **aynı doğrulama koduyla** değerlendirirsin. Böylece bütün sayılar kendi ölçümün olur ve Jiang'ın tablosunu kopyalamak zorunda kalmazsın. Bitirme 1'deki en büyük sorun buydu.

**Ürün çıktıları**
1. Kod deposu (Python/PyTorch): veri hazırlama, eğitim, değerlendirme, şekiller. README ile yeniden üretilebilir.
2. PINN jeoit ızgarası (1′, GeoTIFF/NetCDF).
3. Karşılaştırma tabloları ve şekilleri: GSVS17 STD, eğim RMS, seyrek veri eğrisi, PSD, süre/maliyet.
4. Tez.

---

## 2. Yöntem iskeleti

**Kaldır–hesapla–geri koy (remove–compute–restore).**
1. *Kaldır:* REFB'den uzun dalga boyu katkısını, DEM'den (RTM ile) kısa dalga boyu topoğrafya etkisini çıkar. Geriye artık Δg (karasal) ve artık δg (hava) kalır.
2. *Hesapla:* Ağ, artık bozucu potansiyel T_res(r, φ, λ)'yı öğrenir.
   - Veri kaybı: ağdan türetilen Δg ve δg ile ölçülen değerlerin farkı
   - Fizik kaybı: kollokasyon noktalarında ∇²T = 0 (yalnız kütle dışı: yüzey ve uçuş yüksekliği)
   - Temel denklem: Δg = −∂T/∂r − (2/r)T, δg = −∂T/∂r (küresel yaklaşım; türevler otomatik türev ile)
3. *Geri koy:* REFB ve RTM katkılarını geri ekle, Bruns ile N veya ζ'ya çevir.

**N mi ζ mi?** GSVS17 ve ISG ızgaraları ikisini de sunuyor. Ağ T'yi yüzeyde öğrendiğinden doğal çıktı **ζ (kuazijeoit)**. Öneri: ana karşılaştırmayı ζ ile yap, N'yi ek olarak ver. Bitirme 1'deki CGS 1,7/2,0 cm karışıklığı da böylece ortadan kalkar.

**Kayıp fonksiyonu:** Tek bir numaralı denklem. Sabit ölçek katsayıları (α) ile Kendall tipi öğrenilen ağırlıklar (log σ) ayrı ayrı açıklanacak. Müfredat yok. Ağırlıklar için w sembolü kullanılacak (ω açısal hız).

**Doğrulama protokolü** (Colorado deneyiyle aynı):
- GSVS17'nin 222 noktasında (SSN 1–223, 77 numara yayımlanan dosyada yok) ortalama çıkarılmış STD (ana ölçüt)
- Baz uzunluğuna göre eğim RMS'i
- Tarihsel GPS/nivelman noktalarında STD (ikincil)
- Farkların PSD'si (hangi dalga boyunda kazanç var?)
- Seyrek veri deneyi: 500 / 1000 / 2000 / 4000 eğitim noktası, her biri **en az 3 farklı rastgele tohumla**, ortalama ± sapma

---

## 3. Mimari seçenekleri (birlikte karar vereceğiz)

| | A. Koordinat MLP-PINN | B. Jiang tipi hibrit (CNN + MLP) | C. A + Fourier öznitelikleri |
|---|---|---|---|
| Girdi | (r, φ, λ), [−1, 1] aralığına ölçeklenmiş | Koordinatlar + noktanın çevresindeki 59×59 gravite/DEM yamaları | (r, φ, λ) → sin/cos Fourier öznitelikleri |
| Yapı | 4–6 katman × 128–256, tanh veya SiLU | 2 CNN (4 conv + 4 pool) + MLP 3×128, tanh | A ile aynı |
| Artısı | Basit, hızlı, türevler temiz. Tüm parametreleri sen belirlersin. | Jiang ile doğrudan karşılaştırılabilir. Yerel bağlamı görür. | Kısa dalga boylu artık sinyali (<~37 km) daha iyi öğrenir (spektral yanlılık) |
| Eksisi | Yerel ayrıntıyı öğrenmekte zorlanabilir | Jiang'ın yazmadığı ayrıntılar (16 birim, 19 girdi vb.) senin tahminin olur. Otomatik türev CNN özniteliklerini sabit sayar. Daha yavaş. | Fourier ölçeği (σ) ayarlanmalı |
| Süre | 1–2 gün kurulum | 4–6 gün | A'ya +1 gün |

**Önerim (teslim 31 Aralık olduğu için kesinleşti): A ile başla, C'ye geç. B kesildi, zaman kalırsa eklenir.**
- A, bütün veri hattını ve doğrulama kodunu çalışır hale getirir. Hızlı bir ilk sonuç verir.
- C, aynı koda küçük bir ekleme. Muhtemelen en iyi doğruluk/emek oranı.
- B, Jiang ile birebir karşılaştırma isteniyorsa değerli, ama belirsiz parametreleri senin seçtiğin açıkça yazılmalı.

Her durumda DDN, aynı mimarinin fizik terimleri kapatılmış hali olacak. Böylece karşılaştırma adil olur.

GPU erişimi var. Seyrek veri deneyleri ve ablasyon paralel koşturulabilir.

---

## 4. Tasarım kısıtları ve ölçütleri

| Kısıt | Ölçüt (önerilen, danışmanla netleştir) | Nasıl ölçülecek |
|---|---|---|
| **Uygulanabilirlik** | Tek tüketici GPU'sunda Colorado eğitimi ≤ 1 saat; GSVS17'de STD ≤ 3 cm | Gerçek eğitim süresi, GPU belleği ve STD **kendi ölçümün** |
| **Genişletilebilirlik** | (i) 500 noktada PINN, DDN'den belirgin iyi; (ii) aynı kod başka bir bölgeye yalnızca yapılandırma dosyası değiştirilerek uygulanabilir | Seyrek veri eğrisi. İsteğe bağlı: bölgeyi uzamsal bloklara ayırıp bir bloğu dışarıda bırakma testi. "Başka ülkeye aktarıldı" **denmeyecek**. |
| **Ekonomik** | Modelin toplam hesaplama maliyeti (GPU saati × birim fiyat, enerji) ile arazi gravite ölçmesi maliyetinin kıyası; tamamen açık veri ve açık yazılım | Ölçülen GPU saati; bulut fiyatı; literatürden ölçme maliyeti (kaynaklı) |

Her kısıt için tezde "sağlandı / kısmen / sağlanmadı" sonucu, ölçülen sayıyla birlikte verilecek.

---

## 5. Takvim (teslim: 31 Aralık 2026)

Teslime 25 gün var. GPU tarafında sorun yok, bu yüzden deneyleri paralel çalıştırabiliriz. Asıl darboğaz senin zamanın ve danışmanın okuma süresi. Bu yüzden **tez yazımı ilk haftadan başlıyor ve kodla paralel ilerliyor.**

| Dönem | Kod / deney | Tez | Bitti sayılması için |
|---|---|---|---|
| **7–10 Ara** | Verileri indir ve okut. REFB sentezi, artık Δg/δg. GSVS17 ve ISG ızgaralarını oku. | — | Artık veri haritaları; GSVS17'de "yalnız REFB" STD'si |
| **11–13 Ara** | Doğrulama kodu. ITU LSMSA/LSMHA, CGS ve NGS'yi GSVS17'de değerlendir. RTM'yi dene (bkz. kesme kuralı). | Bölüm 1–2'yi Bitirme 1'den düzelterek taşı (Bölüm 6) | Klasik modeller tablosu yayımlanan değerlerle tutuyor. **13 Ara: Bölüm 1–2 danışmana.** |
| **14–17 Ara** | Mimari A: PINN + DDN, kayıp ağırlıklarının ayarı | Bölüm 3 (yöntem) taslağı | İlk PINN ve DDN STD'leri |
| **18–20 Ara** | Mimari C (Fourier). En iyisi ana model olur. Seyrek veri deneylerini başlat (4 seviye × 3 tohum × PINN/DDN, GPU'larda paralel). | Bölüm 3 bitiyor | Ana modelin GSVS17 sonucu; deneyler kuyrukta |
| **21–24 Ara** | Seyrek veri sonuçları, PSD, eğim RMS, süre/maliyet ölçümleri, tüm şekiller | Bölüm 4 (sonuçlar) ve kısıt analizi | **24 Ara: tam taslak danışmana** |
| **25–28 Ara** | Yalnızca danışmanın istediği ek deneyler | Danışman düzeltmeleri, SUMMARY/ÖZET, kısaltma ve sembol listeleri | Danışman onayı |
| **29–31 Ara** | — | Biçim (ön sayfalar, otomatik içindekiler, denklem numaraları), form Kısım C ve D, son kontrol | **Teslim** |

**Kesilenler** (zaman kalırsa eklenir, kalmazsa tezde "yapılmadı" diye dürüstçe yazılır):
- Mimari B (Jiang tipi CNN hibrit)
- Tek tek kısıt ablasyonu (yalnız Laplace / yalnız temel denklem). GPU boşsa 18–20 Ara'da seyrek veri deneyleriyle birlikte kuyruğa eklenebilir, çünkü maliyeti yalnızca makine zamanı.
- Uzamsal blok dışarıda bırakma testi

**Kesme kuralı (RTM).** Kaldır–hesapla–geri koy adımında en riskli parça RTM. **12 Aralık akşamına kadar çalışmazsa RTM'siz** (yalnız REFB çıkarılarak) devam edilecek. Doğruluk biraz düşer, ama karşılaştırma adil kalır, çünkü bütün ağ modelleri aynı girdiyi kullanıyor. Bu durum tezde sınırlama olarak yazılır.

**Danışman riski.** 24 Aralık'taki taslak yılbaşı dönemine denk geliyor. Danışmana takvimi şimdiden haber vermek iyi olur: "13 Aralık'ta Bölüm 1–2, 24 Aralık'ta tam taslak."

---

## 6. Bitirme 1'den Bitirme 2 tezine taşırken düzeltilecekler

Bitirme 1'in Giriş ve Literatür bölümleri yeni tezde kullanılacak. Taşırken aşağıdakiler düzeltilecek. Ayrıntılar `tez_duzeltme_plani.md` ve iki inceleme raporunda.

**Artık kendi ölçümünle değişecek olanlar.** Bunları Jiang'dan alıntılamak yerine kendi sonucunu yaz, Jiang'ı yalnızca karşılaştırma için an.
- Tablo 3.2 ve "%12,5–27,6" ifadesi → kendi karşılaştırma tablon
- 1102 s, ~7 saat, "<1 ms", GPU belleği → kendi ölçümlerin
- Seyrek veri sonuçları → kendi deneyin
- Aktarılabilirlik iddiası → kendi Genişletilebilirlik testin

**Yine de düzeltilmesi gerekenler** (Jiang'ı anarken ya da literatürde)
- Colorado alanı ≈ 730 × 560 km ≈ 4,1 × 10⁵ km²
- 14 grup / Jiang'ın 9 modelli ortalaması / "~2 cm" ifadesi
- IAG 2015 cümlesi; Chrisnanto satırı (çıkar ya da düzelt)
- 2.1 notasyonu (V, W, U, T; Laplace yalnız kütle dışı); Tablo 3.1 (interior, softplus)
- Müfredat paragrafını ve 4.2'deki "curriculum" ifadesini tamamen sil
- "No methodology" ile "methodological foundations" çelişkisi artık kendiliğinden kalkıyor; yeni tezde yöntem senin
- Kaynakça: Kendall sırası, Martin & Schaub 2022b, Okazaki 2022, Erol and Erol, Kaloop/Samui, Wang 2021b (127), Sánchez (no. 33?), "Modeling", atıfsız kaynaklar
- Tablo 2.1/Şekil 2.2 özetleri: Okazaki, Zhu, Kiani Shahvandi, Izzo, Zhang, MRSE birimi, "tanh required", "first PINN geoid paper"
- Literatür eklemeleri: Işık et al. 2021 (artık karşılaştırmanın parçası), PINN-GM-III, Fourier features (mimari C kullanılırsa zorunlu), NTK, Butt et al. 2021; TG-20 yalnızca "Türkiye'ye uygulama" tartışmasında
- ÖZET terminolojisi (bozucu potansiyel, gravite anomalisi/bozukluğu, jeodezik), kısaltmalar, semboller listesi
- Biçim: denklem numaraları, gerçek grafikler (artık kendi matplotlib şekillerin), otomatik içindekiler, ön sayfalar, tarih, başlık tutarlılığı
- Önsöz'deki "geometric deep learning" teşekkürü

**Form (`8624917.docx`)**
- Kısım C: Ekonomik kısıtın eklendiğini ve iş planının uygulamaya göre değiştiğini yaz
- Kısım D: Tez bitince her kısıtın nasıl sağlandığını ölçülen sayılarla yaz

---

## 7. Hemen yapılacaklar

1. Danışmana takvimi bildir (13 Ara Bölüm 1–2, 24 Ara tam taslak).
2. Mimariye birlikte bakalım (Bölüm 3). Önerim A → C.
3. 1. hafta için Python ortamı ve veri indirme betiklerini hazırlayabilirim. İstersen kodu bir GitHub deposunda tutalım.
