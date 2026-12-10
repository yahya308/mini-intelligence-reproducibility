# E05 — Görev türü ve zorlukla model seçimi

## Deney öncesinde belirlenen protokol

Ana hipotez, aynı kategori içindeki sorular için zorluğu tahmin etmenin daha başarılı bir aday model seçmeye yardım edeceğidir. En baştaki 423 token ile ilk 211 ve son 212 tokenın birleşimini karşılaştırıyoruz. 423 tokena sığan sorularda iki görünüm aynı tokenları içerir. Zorluğu sorarken kategori sorusuyla aynı sorgu bütçesi kullanılır. Aday modellerin yanıtları benchmark'tan gelir.

| Kol | Sorgunun görünümü | Model seçimi |
|---|---|---|
| A | Baş | Kategori, E04-A tekrarı |
| B | Baş | Kategori × zorluk |
| C | Baş + son | Kategori |
| D, ana yöntem | Baş + son | Kategori × zorluk |

Her dış bölmede 8 kategori ve 3 zorluk düzeyi için model başına başarı ortalamaları eğitim sorgularından öğrenilir. Bir hücrede 30'dan az eğitim örneği varsa kategori ortalaması uygulanır. Diğer hücrelerde kategori ortalamasına verilecek ağırlık 0, 30, 100, 300 veya sonsuz sözde gözlem arasından seçilir. Sonsuz değer kategori tablosuna dönüştürür. Her görünüm için seçim, yalnızca dış eğitim sorularında, aynı promptları birlikte tutan beş katlı çapraz doğrulamayla yapılır. Hedef, üç seçenek sırasının ortalama sorgu başarısıdır. Eşitlikte kategori ortalamasına daha çok ağırlık verilir.

Birincil karşılaştırma D ile A arasındaki Sample-Avg farkıdır. B−A ve D−C, aynı metinle zorluk sorusunun katkısını ölçer. C−A ve D−B metin seçiminin etkisini ölçer. Beş resmî %70/%30 bölmede veri kümesi ortalamaları, her bölmede eşleştirilmiş %95 bootstrap aralıkları, değişen seçimlerde kazanılan ve kaybedilen cevaplar da raporlanır. Üç seçenek sırasından gelen cevap puanları sorgu düzeyinde ortalanır. Bölmeler örtüşür.

**Karşılaştırma yöntemleri.** Her iki metin görünümünde TF-IDF ve sabit 32 komşu kullanılır. İkincil bir deneyde, baş+son kNN model puanları ile Laya'nın tablo puanları ağırlıklı ortalanır. Biri kategori tablosu, diğeri kategori × zorluk tablosu kullanan iki sürüm karşılaştırılır. İkincisi için kategoriye doğru düzeltme 30 sözde gözlemde sabittir ve aynı düşük destek kuralı uygulanır. kNN ağırlığı 0, 0,25, 0,50, 0,75 ve 1 arasından yalnız eğitim içi beş katlı doğrulamayla seçilir. Eşitlikte daha yüksek kNN ağırlığı seçilir. Böylece zorluk bilgisinin basit metin benzerliğine ek katkısı da değerlendirilebilir.

**Veri kümesi dışı kontrol.** LiveCodeBench'in 1.055 sorgusu topluca ayrılır. Diğer 14 veri kümesinde öğrenilen model seçimleri bu sorgulara uygulanır. Bu ek deney, kolay kod soruları ve yarışma problemleri arasındaki aktarımı inceler. Tek bir veri kümesinde ölçülen sonuç kendi başına genel aktarım kanıtı oluşturmaz.
