# Aşırı öğrenme (overfitting) protokolü

Selin'in şartı: model kesinlikle aşırı öğrenmemeli. Kurallar, koddan önce sabitlendi:

1. **GSVS17 yalnız son sınav.** Eğitimde, hiperparametre seçiminde, erken durdurmada ve mimari karşılaştırmasında kullanılmaz. Bir koşuda ancak bitmiş modelin bir kez değerlendirilmesi için okunur.
2. **Ayar için ayrı doğrulama.** Hiperparametreler (ağırlıklar w, α, Fourier σ, ağ boyutu, öğrenme oranı) ve erken durdurma iki kaynaktan seçilir:
   - gravite gözlemlerinin **uzamsal bloklara** bölünmüş bir kısmı (rastgele nokta ayırma yasak: komşu noktalar sızıntı yapar);
   - tarihsel GPS/nivelman (GPSBM) noktalarından GSVS17 hattına yakın olanlar **çıkarıldıktan sonra** kalanlar.
3. **Erken durdurma** doğrulama kaybına göre; en iyi kontrol noktası kullanılır, son adım değil.
4. **Eğitim–doğrulama farkı raporlanır:** her koşu için eğitim kaybı, blok doğrulama kaybı, GPSBM STD'si ve aralarındaki fark `results.parquet` ve tezdeki tabloda yer alır. Fark büyüyorsa model küçültülür veya düzenlileştirilir; sonuç olduğu gibi yazılır.
5. **Seyrek veri deneyi:** alt kümeler tohuma göre sabit; PINN ve DDN aynı noktaları görür; 3 tohumun ortalaması ± sapması verilir, tek iyi koşu seçilmez.
6. **Aşırı kapasite kontrolü:** ağ parametre sayısı eğitim noktası sayısıyla birlikte raporlanır; 500 noktalı koşuda küçük ağ da denenir.
7. **Fizik kısıtı bir düzenlileştirici olarak** kollokasyon noktalarında (yüzey ile uçuş yüksekliği arası, her birkaç yüz adımda yeniden çekilir) uygulanır; sabit nokta kümesine uyum engellenir.
