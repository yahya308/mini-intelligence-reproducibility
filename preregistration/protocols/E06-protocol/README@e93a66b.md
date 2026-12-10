# E06 — Sorgudan aday model başarısını öğrenme

## Deney öncesi protokol

E06, Laya'nın İngilizce kodlayıcısını kullanarak tek bir sorgudan 20 aday model için ayrı ayrı doğru cevap olasılığı tahmin eder. Eğitim hedefi benchmark'taki 20 ikili cevap puanıdır. Bir soruyu birden fazla model doğru cevaplayabilir. Model adları, adayların cevapları, görev türü, veri kümesi adı ve zorluk etiketi yönlendiricinin girdisine eklenmez.

| Koşul | Eğitilen parametreler |
|---|---|
| E06-A | Dondurulmuş Laya kodlayıcısının son CLS temsili üzerinde 20 çıkışlı bir tahmin katmanı |
| E06-B | Aynı tahmin katmanı ve Laya'nın son dönüştürücü bloğundaki MLP çıkış projeksiyonuna eklenen düşük-ranklı LoRA ağırlıkları |

İki koşul aynı Laya revizyonunu (`7b928d828b7b0e022f929d9bd2e44165aa270148`), tokenizer'ı ve sorgu görünümünü kullanır. 423 tokendan uzun sorularda ilk 211 ve son 212 token korunur. Baş ve son için özel tokenlar ayrıca eklenir. Başarı tahmin katmanı LayerNorm, 128 birimli doğrusal katman, GELU, 0,1 dropout ve 20 çıkıştan oluşur. B için LoRA rank 8 ve alpha 16'dır. Her iki koşulun kayıp fonksiyonu logits üzerinden 20 ikili çapraz entropinin ortalamasıdır.

**Eğitim ve karar.** Beş resmî E05 test bölmesi aynen kullanılır. Her dış eğitim kümesinde tam prompta göre gruplanmış yaklaşık %85 eğitim ve %15 doğrulama bölünür. AdamW ile en fazla 16 epoch, batch 128, başlık öğrenme oranı 0,001, LoRA öğrenme oranı 0,0003 ve weight decay 0,01 kullanılır. En düşük doğrulama kaybını veren ilk epoch seçilir. Sorguya en yüksek olasılığı veren aday seçilir. Ayrıca seçilen adayın tahmini ile eğitim kısmındaki en başarılı tek modelin tahmini arasındaki fark küçükse bu tek modele dönen bir sürüm ölçülür. Eşik 0, 0,01, 0,025, 0,05, 0,10, 0,20 ve sonsuz arasından doğrulama kümesindeki yönlendirilmiş doğruluğa göre seçilir. Eşitlikte daha yüksek eşik seçilir. Testten sonra yeniden ayar yapılmaz.

**Öncelikli kıyas.** Kısmi fine-tuning'in katkısı beş resmî bölmede, eşiksiz B ile eşiksiz A'nın sorgu başına eşleştirilmiş başarı farkıdır. Başarı, seçilen adayın kayıtlı cevabının doğruluğudur. Dört sürüm (A, B, eşikli A, eşikli B) için sorgu ve veri kümesi ortalamaları, kNN, E05 hibriti ve en iyi tek modelle karşılaştırma raporlanır. Önceden görülen E05 referansları sırasıyla %69,31 (baş-kNN) ve %69,73 (baş+son hibrit) Sample-Avg'dir. Eşikli sürümler için esas soru yeni veri kümelerinde oluşan kayıptır. Eşleştirilmiş %95 bootstrap aralıkları her bölme için ayrı hesaplanır; bölmeler örtüşür.

**Aktarım.** İlk kontrolde LiveCodeBench'in tamamı ayrılır ve kalan 14 veri kümesi kullanılır. İkinci kontrolde ilk 15 veri kümesinin dışında kalan ARC-Challenge (`arcc`) hedeflenir. ARC, yerel havuzda 20 adayın sonuç dosyaları bulunduğu teyit edilerek, bu sonuçlara bakılmadan seçilmiştir. ARC'nin soru veya cevaplarıyla eğitim, doğrulama, eşik seçimi ya da checkpoint seçimi yapılmaz. Aynı tam prompt iki tarafa düşerse eğitimden çıkarılır. Bu iki kontrol ayrı raporlanır.
