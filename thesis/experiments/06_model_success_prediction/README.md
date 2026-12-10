# E06 — Sorgudan aday model başarısını öğrenme

## Kısa sonuç

- **Birincil karşılaştırma (önceden belirlendi): kısmi fine-tuning katkı
  vermedi.** Eşiksiz B, Sample-Avg'de %70,10, eşiksiz A %70,08 aldı. Fark
  +0,02 puan. Eşleştirilmiş %95 güven aralığı beş bölmenin hiçbirinde sıfırı
  dışarıda bırakmadı. Dataset-Avg farkı +0,08 puan; aralık yalnız seed 42'de
  sıfırın altında kaldı (−0,66 puan).
- **20 modelin başarısını doğrudan tahmin etmek, şimdiye kadarki en yüksek
  ortalamaları verdi:** A %70,08 / %71,27, B %70,10 / %71,35 (Sample-Avg /
  Dataset-Avg). E05 hibritine (kNN + kategori × zorluk, %69,73) göre fark A'da
  +0,35, B'de +0,37 puan; aralık yalnız 2024'te sıfırın üstünde. kNN · baş'a
  (%69,31) göre +0,77 ve +0,79 puan; aralık yalnız 3407'de sıfırın üstünde.
  Best Single'a (Qwen3-8B, %66,72) göre +3,36 ve +3,38 puan; beş bölmenin
  beşinde anlamlı.
- **Best Single'a geri dönüş eşiği** resmî bölmelerde ortalamayı düşürdü:
  eşikli A %69,94 (−0,14 puan), eşikli B %69,91 (−0,19 puan). Farklar hiçbir
  bölmede anlamlı değil.
- **LiveCodeBench aktarımı yine çöktü.** A %38,58, B %36,49, Best Single
  %67,68. Eşik A'yı %45,40'a çıkardı (+6,82 puan, anlamlı), ama Best
  Single'ın 22,27 puan altında bıraktı. Bu kümede B, A'dan 2,09 puan düşük
  (anlamlı).
- **ARC-Challenge** tavana yakın: Best Single %93,77, bütün yöntemler
  %93,52–%93,94 arasında; hiçbir fark anlamlı değil. Bu küme yönlendiricileri
  ayırt etmiyor.
- **Yayın:** B kolunun ARC dışarıda tutularak eğitilen checkpoint'i "Mini
  Intelligence" adıyla Apache-2.0 lisansıyla yayımlandı
  ([depo](https://github.com/yahya308/Mini-Intelligence),
  [v1.0.0](https://github.com/yahya308/Mini-Intelligence/releases/tag/v1.0.0)).
  Paket, deneyin batch düzeninde kayıtlı ARC olasılıklarını en fazla 3,6e-07
  farkla yeniden üretti.

## Amaç

E05'in en yüksek Sample-Avg değeri kNN + kategori × zorluk karışımındaydı:
%69,73 (Dataset-Avg %70,48). TF-IDF kNN · baş (%69,31) bütün Laya tablo
kollarını geçti. Karışımın içinde zorluk bilgisinin ek katkısı yalnız +0,04
puandı. Laya'ya sorulan kaba kategori ve zorluk soruları, sözcük benzerliğinin
yakaladığı ayrımları yakalayamadı.
[E05 raporu](../05_difficulty_routing/README.md)

E03–E05 yönlendiricileri her sorgu için bir etiket (tür, zorluk) üretip
eğitimden öğrenilen bir model tablosuna baktı. Oysa benchmark, her sorgu için
20 modelin her birinin doğru cevap verip vermediğini kaydeder. Seed 42 eğitim
kümesinin 8.031 sorgusunun 6.985'inde birden fazla model, 307'sinde tek model
doğru cevap verdi; 739'unda hiçbir model doğru cevap vermedi (E05
[ek analiz F](../05_difficulty_routing/results/posthoc_tables.md)). Tek bir
"en iyi model" etiketi bu bilginin çoğunu atar.

E06 bu yüzden her aday modelin doğru cevap verme olasılığını sorgudan
doğrudan öğrenir (çok etiketli öğrenme, 20 çıkış). İki soru sorulur:

- Laya'nın dondurulmuş kodlayıcısının temsili 20 modelin başarısını tahmin
  etmeye yeter mi (A)?
- Kodlayıcının küçük bir kısmını da eğitmek (kısmi fine-tuning) tahmini
  iyileştirir mi (B)?

E05'te LiveCodeBench tamamen ayrılınca öğrenilen bütün yönlendiriciler Best
Single'ın (%67,68) çok altına düştü. E06 bu yüzden doğrulamada seçilen bir
Best Single'a geri dönüş eşiğini ve iki aktarım kontrolünü de ölçer:
LiveCodeBench ve hiç kullanılmamış ARC-Challenge. Plan K17 kararıyla
kaydedildi ([deney günlüğü](../../EXPERIMENTS.md)).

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

## Protokol değişikliği — 19 Kasım 2026, özellik çıkarımı ve eğitimden önce

Yukarıdaki protokol `e93a66b` commit'indeki haliyle bırakıldı. Bu bölüm, özellik çıkarımı ve eğitim başlamadan önce yapılan değişikliği ve protokolün belirtmediği uygulama seçimlerini kaydeder.

**Laya sürümü.** Kullanıcının isteği üzerine iki koşul da protokoldeki `7b928d828b7b0e022f929d9bd2e44165aa270148` revizyonu yerine Laya'nın GitHub sürümü 0.4.37 (`d1282e791d71e92f24f816ff3836e4fd1c2ded4a`) ve İngilizce model revizyonu `e333cb7c823cd1787276228260f56d02fbf5180b` ile çalıştırıldı. İki revizyonda kullanılan beş model dosyası (ağırlıklar, kodlayıcı yapılandırması, tokenizer dosyaları ve ajan yapılandırması) bayt bayt aynıdır. SHA-256 özetleri ve kurulum komutları [çalışma günlüğünde](CALISMA_GUNLUGU.md).

**Ortamlar.** E06'nın yeni ortamı (`.venv`, Laya 0.4.37), E05'in eski ortamının (`../LLMRouterBench/.venv`, Laya 0.3.20) `site-packages` klasörünü `.venv/Lib/site-packages/thesis-cuda.pth` kaydıyla yükler. PyTorch, CUDA ve diğer ortak kütüphaneler bu yolla eski ortamdan gelir. E05 hibritinin ARC'ye yeniden uygulanması (`compare_e05_arc.py`) E05'in yöntemini kullandığı için eski ortamda ve E05'in Laya revizyonuyla çalışır. İki ortamın paket listeleri `results/env_new_pip_freeze.txt` ve `results/env_old_pip_freeze.txt` dosyalarındadır.

**Protokolün belirtmediği uygulama seçimleri.**

- Kodlayıcı CUDA'da bf16 autocast ile çalışır. Son dönüştürücü bloğun MLP'si fp32 hesaplanır.
- CLS temsili ModernBERT'in son normalizasyon katmanından (`final_norm`) sonra alınır.
- B'deki LoRA yalnız CLS konumunda hesaplanır. Son MLP konum bazında çalıştığı ve yönlendirici yalnız CLS'yi kullandığı için sonuç, bütün tokenlara uygulanan LoRA ile aynıdır.
- LoRA'nın A matrisi Kaiming-uniform, B matrisi sıfırla başlatılır. LoRA dropout kullanılmaz.
- Weight decay (0,01) LayerNorm ve bias parametreleri dahil bütün eğitilen parametrelere uygulanır.
- İç %85/%15 bölmenin tohumu dış bölmenin tohumudur. İki aktarım bölmesinde bu tohum 42'dir. Mini-batch sırası aynı tohumla karıştırılır. Başlangıç ağırlıkları ve dropout için PyTorch tohumu her bölmede ve iki koşulda 42'dir.
- Eşikli sürümün döndüğü tek model, %85'lik eğitim kısmında ortalama başarısı en yüksek modeldir. Yedi bölmenin hepsinde bu model Qwen3-8B'dir.
- Aynı baş+son görünümüne sahip sorgular özellik çıkarımında bir kez kodlanır ve sonuç bu sorguların hepsine kopyalanır.
- Resmî bölmelerde aynı tam prompt hem eğitimde hem testte bulunursa kod hata verip durur. Böyle bir prompt yoktur.

## Kurulum

- **Veri.** LLMRouterBench performans ayarının 15 veri kümesi ve 11.481
  sorgusu E05 ile aynıdır. Aktarım kontrolü için ARC-Challenge'ın (`arcc`)
  1.172 sorguluk test bölümü eklendi; toplam 12.653 kayıt. ARC kayıtları 20
  adayın sonuç dosyalarından okunur. Kayıt kimlikleri ve prompt metinleri 20
  dosyada aynı olmak zorundadır, aksi halde kod durur (`data.arc_frame`). Her
  kayıtta 20 ikili sonuç (doğru/yanlış) vardır. Yeni LLM cevabı üretilmez.
- **Aday modeller.** E05'teki 20 model, aynı sırayla.
- **Resmî bölmeler.** E05'in beş `split_by_dataset_then_prompt` bölmesi
  (tohumlar 42, 999, 2024, 2025, 3407). Dış eğitimde 8.031–8.033, testte
  3.448–3.450 sorgu; beş bölmede toplam 17.247 test sorgusu. ARC resmî
  bölmelerde yer almaz.
- **Laya.** GitHub sürümü 0.4.37 (`d1282e7`), İngilizce model revizyonu
  `e333cb7`. Ağırlık dosyası E05'in `7b928d8` revizyonuyla bayt bayt aynıdır
  (SHA-256 `891102d3…`). Kodlayıcı ModernBERT-large'dır: 28 katman, 1.024
  boyutlu gizli durum.
- **Donanım ve yazılım.** NVIDIA GeForce RTX 4070 Laptop GPU (8.188 MiB
  VRAM), Python 3.12.10, torch 2.14.0+cu130, transformers 5.17.0, numpy
  2.5.3, pandas 2.2.3, scikit-learn 1.9.1. İki Python ortamı vardır (bkz.
  protokol değişikliği): E06'nın yeni ortamı (`.venv`, Laya 0.4.37) ve E05'in
  eski ortamı (`../LLMRouterBench/.venv`, Laya 0.3.20).

## Yöntem

### Sorgu görünümü

E05'in baş+son görünümü aynen kullanılır (`05_difficulty_routing/input_design.py`,
`query_views`). Sorgudaki `[MASK]` tokenı boşlukla değiştirilir. 423
tokendan uzun sorgularda ilk 211 ve son 212 token tutulur. Kodlayıcının
girdisi `[CLS]`, görünüm ve `[SEP]` tokenlarıdır. Laya'nın talimat ve seçenek
metinleri kullanılmaz; kodlayıcı yalnız sorguyu görür. Veri kümesi adı, görev
türü ve model adları girdiye eklenmez.

| | Değer |
|---|---:|
| Kayıt | 12.653 |
| 423 tokendan uzun sorgu | 4.004 |
| Ayrı kodlayıcı girdisi | 12.639 |

Aynı görünüme sahip kayıtlar bir kez kodlanır ve sonuç hepsine kopyalanır.
4.004 sayısı, E05'te 11.481 sorgu için bulunan sayıyla aynıdır. Yani ARC
sorgularının hiçbiri 423 tokendan uzun değildir.

### Özellik çıkarımı (`extract.py`, yeni ortam, GPU)

- Laya 0.4.37 `laya.load(..., fast=False)` ile yüklenir. Kodlayıcı CUDA'da
  bf16 autocast ile çalışır; son katmanın (indeks 27) MLP'si fp32
  hesaplanır.
- Ayrı girdiler uzunluğa göre sıralanır ve 8'lik batch'lerle, dolgu (padding)
  ile kodlanır.
- Her girdi için iki vektör saklanır:
  - **Havuzlanmış CLS:** kodlayıcının son normalizasyonundan (`final_norm`)
    sonraki CLS vektörü (1.024 boyut). A bunu kullanır.
  - **Son MLP'den önceki CLS:** son bloğun dikkat kısmından çıkan, son MLP'ye
    girmeden önceki CLS vektörü (1.024 boyut). B bunu kullanır.
- **Kontrol:** Son MLP ve `final_norm`, ikinci vektörden fp32'de yeniden
  hesaplanır ve kodlayıcının kendi çıktısıyla karşılaştırılır. 12.639
  girdinin hepsinde en büyük mutlak fark 5,72e-06, ortalama mutlak fark
  9,63e-08, en küçük kosinüs benzerliği 0,9999996'dır
  ([`features_info.json`](results/features_info.json)). Fark belirlenen
  sınırları aşarsa betik durur.
- Önbellek (`.cache/features_headtail.npz`) Git'e girmez. SHA-256 özeti
  (`fe31ec8c…`) `features_info.json`'dadır ve `train.py` bu özeti denetler.

### A ve B kolları (`model.py`)

- **Başarı tahmin katmanı (iki kolda aynı):** LayerNorm (1.024), doğrusal
  katman (1.024 → 128), GELU, dropout 0,1, doğrusal katman (128 → 20). Her
  çıkış bir adayın logit değeridir; olasılık sigmoid ile bulunur.
- **A (dondurulmuş kodlayıcı):** havuzlanmış CLS → tahmin katmanı. 135.828
  eğitilen parametre.
- **B (kısmi fine-tuning):** son MLP'nin çıkış projeksiyonuna (`Wo`,
  2.624 → 1.024) rank 8, alpha 16 olan bir LoRA güncellemesi eklenir:
  $\Delta = W_B W_A z \cdot (16/8)$. Burada $z$, son MLP'nin kapılı ara
  çıktısıdır (CLS konumunda). $z$ ve $W_o z$ + artık bağlantı, önbellekteki
  vektörden bir kez hesaplanır. Eğitimde $\Delta$ eklenir ve sonuç dondurulmuş
  `final_norm`'dan geçer. Son MLP konum bazında çalıştığı ve yönlendirici
  yalnız CLS'yi okuduğu için bu, bütün tokenlara uygulanan birleştirilmemiş
  LoRA ile aynı CLS çıktısını ve gradyanları verir. Bunu
  `test_training.py`'deki
  `test_adapter_matches_actual_weight_update_and_gradients` testi denetler.
  $W_A$ Kaiming-uniform, $W_B$ sıfırla başlar; LoRA'nın katkısı başlangıçta
  sıfırdır. 165.012 eğitilen parametre; bunun 29.184'ü LoRA matrisleridir
  (8 × (2.624 + 1.024)).
- Eğitimde önbellekten yeniden hesaplanan havuzlanmış vektör, kayıtlı
  vektörden en fazla 5,72e-06 farklıdır
  ([`training_info.json`](results/training_info.json),
  `frozen_pooled_replay_max_abs`).

### Eğitim ve epoch seçimi (`train.py`, yeni ortam, GPU)

- **İç bölme:** Her dış eğitim kümesinde ayrı tam promptlar karıştırılır ve
  %15'i doğrulamaya ayrılır. Aynı prompt'a sahip kayıtlar aynı tarafta kalır.
  Tohum dış bölmenin tohumudur; iki aktarım bölmesinde 42'dir.
- **Kayıp:** 20 çıkışın ikili çapraz entropisinin ortalaması
  (`BCEWithLogitsLoss`).
- **Optimizasyon:** AdamW. Tahmin katmanının öğrenme oranı 0,001, LoRA'nınki
  0,0003. Weight decay 0,01, bütün eğitilen parametrelere uygulanır. Batch
  128, en fazla 16 epoch.
- **Tekrarlanabilirlik:** Başlangıç ağırlıkları ve dropout için PyTorch tohumu
  42'dir. Mini-batch sırası bölme tohumuyla karıştırılır. A ve B aynı batch
  sırasını ve dropout dizisini kullanır. Deterministik algoritmalar açıktır;
  fp32 matris çarpımında TF32 kullanılmaz (`highest`).
- **Epoch seçimi:** Doğrulama kaybı en düşük epoch'un ağırlıkları geri
  yüklenir; eşitlikte ilk epoch seçilir.
- **Ham yönlendirme:** Tahmini başarı olasılığı en yüksek aday seçilir.

### Eşikli sürüm: Best Single'a geri dönüş

- Geri dönüş modeli, %85'lik eğitim kısmında ortalama başarısı en yüksek
  modeldir. Yedi bölmenin hepsinde bu model Qwen3-8B'dir.
- En yüksek tahmin ile Qwen3-8B'nin tahmini arasındaki fark eşikten küçükse
  Qwen3-8B seçilir: $p_{\text{en yüksek}} - p_{\text{Qwen3-8B}} < t$.
- $t$ adayları: ∞ (her zaman geri dön), 0,2, 0,1, 0,05, 0,025, 0,01 ve 0.
  $t = 0$ hiç geri dönmez, yani ham yönlendirmeyle aynıdır.
- $t$, doğrulama kümesinde doğru yönlendirilen sorgu sayısına göre seçilir.
  Eşitlikte daha yüksek eşik seçilir.
- "Eşik tetiklendi" sayısı, farkın eşikten küçük olduğu sorgulardır. Ham seçim
  zaten Qwen3-8B ise model değişmez. Bu yüzden tetiklenme sayısı, modeli
  değişen sorgu sayısından büyüktür.

### Aktarım kontrolleri

| Kontrol | Dış eğitim | %85 eğitim / %15 doğrulama | Test |
|---|---|---:|---:|
| LiveCodeBench | Kalan 14 veri kümesi, 10.426 sorgu | 8.862 / 1.564 | 1.055 |
| ARC-Challenge | 15 veri kümesinin tamamı, 11.481 sorgu | 9.759 / 1.722 | 1.172 |

- Her kontrolde A, B ve eşikler yeniden eğitilir ve seçilir. Resmî bölmelerin
  checkpoint'leri kullanılmaz.
- ARC'nin soru veya cevapları eğitimde, doğrulamada, epoch seçiminde ya da
  eşik seçiminde kullanılmadı.
- Test kümesindeki bir prompt'la aynı olan eğitim kayıtları çıkarılır
  (`data.build_splits`). İki kontrolde de çıkarılan kayıt yoktur (10.426 =
  11.481 − 1.055; ARC'de dış eğitim 11.481).

### Karşılaştırma yöntemleri ve kaynakları

| Yöntem | Resmî bölmeler | LiveCodeBench | ARC-Challenge |
|---|---|---|---|
| Best Single · dış eğitim | E06'da hesaplandı; E05'in kaydıyla aynı olduğu denetlendi | E06'da hesaplandı; E05'in kaydıyla aynı olduğu denetlendi | E06'da hesaplandı |
| Best Single · %85 eğitim kısmı (geri dönüş modeli) | E06 | E06 | E06 |
| E05 kNN · baş | E05 `knn_scores.csv` | E05 koduyla E06'da yeniden hesaplandı | E05 koduyla E06'da yeniden hesaplandı |
| E05 kNN · baş+son | E05 `knn_scores.csv` | E05 `transfer_scores.csv.gz` | E05 koduyla E06'da yeniden hesaplandı |
| E05 hibrit (kNN + kategori × zorluk, baş+son) | E05 `hybrid_scores.csv.gz` | E05 `transfer_scores.csv.gz` | `compare_e05_arc.py` ile yeniden uygulandı |

Bu kaynaklar [`summary.json`](results/summary.json) dosyasında
`reference_sources` altında da yazılıdır.

- "Yeniden hesaplandı" ve "yeniden uygulandı" işaretli değerler E05'in
  sonucu değildir. E05'in kodu (`knn_baseline.select_models` ve E05'in
  `evaluate_secondary.py` fonksiyonları) değiştirilmeden, E06'nın aktarım
  eğitim kümesiyle çalıştırıldı. E05'in LiveCodeBench aktarımında kNN · baş
  yoktu.
- `evaluate.py`, okunan E05 ortalamalarının yayımlanan değerlerle aynı
  olduğunu denetler (kNN · baş %69,3106, hibrit %69,7301).
- **E05 hibritinin ARC'ye uygulanması** (`compare_e05_arc.py`, eski ortam).
  Üç aşama sırayla çalışır:
  1. `fit`: Hibrit, 15 veri kümesinin 11.481 sorgusunda öğrenildi. E05'in
     kayıtlı Laya etiketleri ve E05'in beş katlı gruplu iç doğrulaması (tohum
     42) kullanıldı. Kategori × zorluk tablosunda kategori ortalamasına çekme
     30'dur. kNN ağırlığı $w$ = 1; 0,75; 0,5; 0,25; 0 için iç doğrulama
     başarısı %69,37; %70,09; %69,79; %69,65; %68,73 çıktı; $w = 0,75$ seçildi
     ([`arc_e05_fit.json`](results/arc_e05_fit.json)).
  2. `signals`: E05'in kategori ve zorluk soruları ARC sorgularına üç
     seçenek sırasıyla soruldu (Laya 0.3.20, revizyon `7b928d8`, fast path,
     CUDA).
  3. `score`: Her ARC sorgusunun puanı, üç sıranın seçtiği modellerin
     ortalamasıdır: %93,66.
  - Her aşama kendi kaydını [`arc_e05_run_info.json`](results/arc_e05_run_info.json)
    dosyasına yazar: Git durumu, gerçekten yüklenen Laya sürümü ve model
    revizyonu, tokenizer özeti, kaynak ve çıktı özetleri.
- E05'in LiveCodeBench hibriti E05'te $w = 0,25$ seçmişti.

### Değerlendirme (`evaluate.py`, yeni ortam, CPU)

- **Sample-Avg** sorgulara, **Dataset-Avg** veri kümelerine eşit ağırlık
  verir (E05 ile aynı). Resmî sonuçlar beş bölmenin ortalamasıdır. SS, beş
  bölme arasındaki standart sapmadır (ddof = 0, E05 ile aynı).
- **Eşleştirilmiş bootstrap:** Her bölmede 2.000 örneklem, tohum 0, sorgu
  düzeyinde yeniden örnekleme. Dataset-Avg aralıklarında sorgular her veri
  kümesinin içinde yeniden örneklenir. "GA > 0" ve "GA < 0", aralığın sıfırı
  dışarıda bıraktığı bölmelerdir.
- **Olasılık kalitesi:** Brier skoru ve log kaybı, test sorgularının 20
  adayının tahmini başarı olasılıkları ile gerçek 0/1 sonuçları üzerinden
  ortalanır.
- **Kontroller:** Kayıtlı yönlendirmeler, kayıtlı olasılıklar ve seçilen
  eşiklerle yeniden üretilir. Her puan 20 modelin sonuç matrisiyle
  karşılaştırılır. Geri dönüş modelinin %85'lik eğitim kısmının en iyi modeli
  olduğu denetlenir. Uyuşmazlıkta betik durur.
- **Birim testleri:** `test_training.py` (5 test: LoRA eşdeğerliği,
  doğrulama gruplarının ayrıklığı, eşik seçimi ve eşitlik kuralı, en iyi
  epoch'un geri yüklenmesi, 14 checkpoint'in CPU'da yeniden yüklenmesi) ve
  `test_evaluation.py` (5 test: aktarım eğitiminden aynı metnin çıkarılması,
  yönlendirme sırası ve geçersiz satırlar, eşleştirilmiş bootstrap, eşiğin
  tetiklenmesi ile model değişiminin ayrımı, olasılıkların 20 sonuçla
  eşleşmesi). İkisi de geçti ([`logs/`](logs/)).

### Plandan sapmalar ve kayıt notları

- **Laya revizyonu.** İki kol protokoldeki `7b928d8` yerine `e333cb7` ve Laya
  0.4.37 ile çalıştı. Ağırlıklar bayt bayt aynıdır. Gerekçe ve özetler
  "Protokol değişikliği" bölümünde ve
  [çalışma günlüğünde](CALISMA_GUNLUGU.md) (adım 5–7).
- **Kayıt sırası.** Bütün zamanlar 19.11.2026, UTC+3.
  - Protokol: `e93a66b` (09:15). Laya güncellemesi ve yeni ortam, tam
    özellik çıkarımından önce yapıldı (günlük adım 4–7).
  - İlk özellik çıkarımı, eğitim ve değerlendirme önceki bir oturumda, kod
    commit'lenmeden çalıştı (günlük adım 8).
  - Kod denetlendi. Kod ve protokol değişikliği bölümü `de1d528`'de
    commit'lendi (16:21). Bir düzeltme `921daf1`'de commit'lendi (16:25).
  - Temiz yeniden çalıştırma `921daf1`'den yapıldı (16:26–16:32). Sonuçlar
    `6418b42`'de commit'lendi (16:33). `features_info.json`,
    `training_info.json`, `arc_e05_run_info.json` (üç aşama) ve
    `run_info.json`'da `git.commit` = `921daf1`, `dirty` = false.
  - Bu rapordaki bütün deney sonuçları bu yeniden çalıştırmadan gelir. Yayın
    doğrulaması `96db2b0`'dan, ek hesaplar `446db82`'den çalıştı.
- **İlk çalıştırmayla aynılık.** `6418b42` commit mesajına göre özellikler,
  yönlendirmeler, olasılıklar, karşılaştırma puanları, ARC'deki E05 dosyaları
  ve 14 checkpoint ilk çalıştırmayla bayt bayt aynı çıktı. Yalnız kayıt
  alanları, süreler ve aktarım tablosu etiketleri farklıydı. Karşılaştırma
  oturum sırasında yapıldı; ilk çalıştırmanın dosyaları repoda yoktur.
- **Protokol metni.** Commit'lenmemiş ilk sürümde protokol paragrafı yerinde
  değiştirilmişti (Laya revizyonu). Denetimden sonra `e93a66b`'deki metin
  geri kondu ve değişiklik ayrı, tarihli bir bölüme yazıldı. Git'te protokol
  bölümünün tek sürümü `e93a66b`'dekidir.
- **Protokol değişikliği bölümünün zamanı.** Başlıktaki "özellik çıkarımı ve
  eğitimden önce" ifadesi kararların zamanını belirtir. Bölümün metni ilk
  (commit'lenmemiş) çalıştırmadan sonra, raporlanan yeniden çalıştırmadan önce
  commit'lendi. Bölümdeki uygulama seçimleri ilk çalıştırmada da aynıydı;
  sonuçların bayt bayt aynı çıkması bunu destekler.
- **Başarısız ilk yeniden çalıştırma denemesi.** `de1d528`'den başlatılan
  `extract.py`, kodlamayı bitirdikten sonra yeni kayıt yardımcısında
  (`provenance.loaded_sources`) durdu. `torch.ops` ve `torch.classes`
  modülleri `__file__` olarak göreli bir ad bildirir; bu ad çalışma klasörüne
  göre çözülünce hata oluştu. `features_info.json` yazılmadı. Bilgi dosyası
  olmayan önbellek silindi. `921daf1` yalnız mutlak yollu ve var olan tez
  dosyalarını özetler. Çıkarım baştan yapıldı.
- **Aktarım tablosunun etiketleri.** İlk çalıştırmanın tablosu, E06'da
  yeniden hesaplanan kNN ve hibrit satırlarını E05 sonucu gibi adlandırıyordu.
  `de1d528`'de "yeniden uygulandı" etiketleri ve `summary.json`'daki
  `reference_sources` eklendi. Sayılar değişmedi.
- **Checkpoint'ler.** `train.py` checkpoint'leri önce `.cache/checkpoints/`
  klasörüne (Git'e girmez) yazar, sonra `artifacts/checkpoints/` klasörüne
  kopyalar ve özetlerini denetler. 14 dosya, toplam 8.508.535 bayt.
- **Denetim.** Sonuçlar commit'lenmeden önce bir denetim ajanı kodu,
  sonuçları ve yayın taslağını inceledi (günlük adım 9). Bulguları:
  sonucu değiştiren bir hata yok; sızıntı yok (ARC hiçbir eğitimde ve
  seçimde yok, LiveCodeBench bölmesi LiveCodeBench'i dışarıda bırakıyor,
  eğitim ve test arasında aynı kodlayıcı girdisi yok); özellik hesabı doğru;
  tokenizasyon E05 ile aynı; yayın paketi kayıtlı olasılıkları yeniden
  üretiyor. Bu gözlemlerin ayrı bir kayıt dosyası yoktur. Kayıt ve yayın
  eksikleri düzeltildi (günlük adım 10 ve 15).
- **`dirty` alanı.** Git durumu her betiğin başında okunur. `dirty` yalnız
  Git'in izlediği dosyalardaki değişiklikleri sayar. Önceki adımların henüz
  commit'lenmemiş çıktıları `untracked` listesinde ayrıca yazılır. Log
  dosyaları çalışma sırasında repo dışında tutuldu; hiçbir `untracked`
  listesinde log yoktur.
- **Satır sonları.** Repo `core.autocrlf=true` ile çalışıyor: Git metin
  dosyalarını LF olarak saklar, Windows çalışma ağacında CRLF'e çevirebilir.
  SHA-256 özetleri çalışma ağacındaki baytlardan alınır. Kayıt anında CRLF
  olan dosyalar şunlardır: Python'un `write_text` ile yazdığı JSON, Markdown
  ve log dosyaları (ör. `training_info.json`, `features_info.json`,
  `arc_e05_fit.json`) ve E05'ten ve `thesis/shared/` klasöründen içe
  aktarılan `.py` dosyaları. Bu dosyaların özetleri temiz bir Linux klonunda
  farklı çıkar. E06'nın kendi `.py` dosyaları ve CSV'leri kayıt anında LF'ti;
  Git onları yeniden yazarsa (ör. yeni bir Windows klonunda) CRLF olabilirler.
  Git'teki ikili dosyalar (`.npz`, `.csv.gz`, `.pt`) dönüştürülmez; olasılık,
  yönlendirme ve checkpoint dosyalarının özetleri her klonda aynıdır.

## Sonuçlar

### Beş bölmenin ortalaması

| Yöntem | Sample-Avg ± SS | Dataset-Avg ± SS |
|---|---:|---:|
| A · dondurulmuş, ham | %70,08 ± 0,91 | %71,27 ± 0,88 |
| B · kısmi fine-tuning, ham | %70,10 ± 0,92 | %71,35 ± 1,11 |
| A · eşikli | %69,94 ± 0,84 | %71,16 ± 1,02 |
| B · eşikli | %69,91 ± 0,93 | %71,32 ± 1,22 |
| Best Single (her bölmede Qwen3-8B) | %66,72 ± 0,87 | %68,01 ± 1,08 |
| E05 kNN · baş | %69,31 ± 0,51 | %70,57 ± 0,99 |
| E05 kNN · baş+son | %69,03 ± 0,42 | %70,33 ± 0,75 |
| E05 hibrit (kNN + kategori × zorluk) | %69,73 ± 0,41 | %70,48 ± 0,86 |

Best Single · dış eğitim ve Best Single · %85 eğitim kısmı her bölmede aynı
modeli (Qwen3-8B) seçtiği için tek satırda verilir.
[Değerlendirme tabloları](results/tables.md) ·
[Ek hesaplar](results/posthoc_tables.md)

### Bölme bazında Sample-Avg (%)

| Seed | Test | A | B | Eşikli A | Eşikli B | Best Single | kNN · baş | kNN · baş+son | E05 hibrit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 42 | 3.450 | 69,16 | 68,87 | 68,67 | 68,49 | 66,23 | 68,67 | 68,87 | 69,32 |
| 999 | 3.450 | 69,04 | 69,22 | 69,28 | 69,45 | 65,71 | 69,10 | 68,81 | 69,15 |
| 2024 | 3.450 | 71,30 | 71,33 | 70,26 | 70,99 | 67,22 | 70,17 | 69,83 | 70,08 |
| 2025 | 3.448 | 69,95 | 70,36 | 70,59 | 69,75 | 66,27 | 69,52 | 69,03 | 70,09 |
| 3407 | 3.449 | 70,92 | 70,72 | 70,89 | 70,86 | 68,16 | 69,09 | 68,63 | 70,01 |

Dataset-Avg'nin bölme bazındaki değerleri
[`posthoc_tables.md`](results/posthoc_tables.md) bölüm 1'dedir.

### Birincil karşılaştırma: B − A (eşiksiz)

| Seed | Δ Sample-Avg (puan) | %95 GA | Δ Dataset-Avg (puan) | %95 GA |
|---|---:|---:|---:|---:|
| 42 | −0,29 | [−0,87; +0,32] | −0,66 | [−1,36; −0,01] |
| 999 | +0,17 | [−0,38; +0,67] | +0,53 | [−0,14; +1,46] |
| 2024 | +0,03 | [−0,46; +0,49] | +0,02 | [−0,57; +0,62] |
| 2025 | +0,41 | [−0,41; +1,28] | +0,27 | [−0,89; +1,56] |
| 3407 | −0,20 | [−0,72; +0,32] | +0,23 | [−0,58; +1,20] |
| **Ortalama** | **+0,02** | 0/5 bölmede anlamlı | **+0,08** | 1/5 bölmede < 0 (42) |

### Eşleştirilmiş farklar (beş bölmenin ortalaması)

| Kıyas | Δ Sample-Avg (puan) | GA > 0 | GA < 0 | Δ Dataset-Avg (puan) | Dataset-Avg GA > 0 | Dataset-Avg GA < 0 |
|---|---:|---|---|---:|---|---|
| B − A | +0,02 | — | — | +0,08 | — | 42 |
| Eşikli A − A | −0,14 | — | — | −0,11 | — | — |
| Eşikli B − B | −0,19 | — | — | −0,03 | — | — |
| Eşikli B − Eşikli A | −0,03 | — | — | +0,15 | — | — |
| A − Best Single | +3,36 | 5/5 | — | +3,26 | 42, 999, 2024, 2025 | — |
| B − Best Single | +3,38 | 5/5 | — | +3,34 | 42, 999, 2024, 2025 | — |
| Eşikli A − Best Single | +3,22 | 5/5 | — | +3,15 | 5/5 | — |
| Eşikli B − Best Single | +3,19 | 5/5 | — | +3,31 | 5/5 | — |
| A − kNN · baş | +0,77 | 3407 | — | +0,70 | — | — |
| B − kNN · baş | +0,79 | 3407 | — | +0,78 | — | — |
| A − kNN · baş+son | +1,04 | 2024, 3407 | — | +0,94 | — | — |
| B − kNN · baş+son | +1,07 | 2024, 2025, 3407 | — | +1,01 | — | — |
| A − E05 hibrit | +0,35 | 2024 | — | +0,80 | — | — |
| B − E05 hibrit | +0,37 | 2024 | — | +0,87 | — | — |
| Eşikli A − E05 hibrit | +0,21 | — | — | +0,69 | — | — |
| Eşikli B − E05 hibrit | +0,18 | — | — | +0,84 | — | — |

Hiçbir E06 sürümü, hiçbir bölmede ve hiçbir metrikte E05 yöntemlerinden ya
da Best Single'dan anlamlı biçimde kötü değil. Eşikli sürümlerin kNN
karşılaştırmaları [`posthoc_tables.md`](results/posthoc_tables.md) bölüm
3'tedir.

E05 hibritine göre bölme bazında Sample-Avg farkı (puan):

| Seed | A − E05 hibrit | %95 GA | B − E05 hibrit | %95 GA |
|---|---:|---:|---:|---:|
| 42 | −0,16 | [−1,37; +1,01] | −0,45 | [−1,61; +0,71] |
| 999 | −0,11 | [−1,19; +0,98] | +0,07 | [−1,04; +1,15] |
| 2024 | +1,23 | [+0,10; +2,34] | +1,26 | [+0,10; +2,35] |
| 2025 | −0,14 | [−1,26; +1,02] | +0,27 | [−0,85; +1,39] |
| 3407 | +0,91 | [−0,20; +1,98] | +0,71 | [−0,38; +1,81] |

### Seçilen epoch ve eşikler

| Bölme | A epoch | A doğrulama BCE | A eşiği | B epoch | B doğrulama BCE | B eşiği |
|---|---:|---:|---:|---:|---:|---:|
| 42 | 13 | 0,5753 | 0,05 | 13 | 0,5734 | 0,05 |
| 999 | 14 | 0,5644 | 0,01 | 14 | 0,5634 | 0,025 |
| 2024 | 8 | 0,5731 | 0,1 | 8 | 0,5732 | 0,025 |
| 2025 | 16 | 0,5718 | 0,05 | 14 | 0,5694 | 0,1 |
| 3407 | 15 | 0,5790 | 0,01 | 15 | 0,5793 | 0,01 |
| LiveCodeBench | 12 | 0,5781 | 0,05 | 12 | 0,5778 | 0,025 |
| ARC-Challenge | 15 | 0,5678 | 0 | 15 | 0,5677 | 0,025 |

- A ile B'nin doğrulama kayıpları her bölmede birbirine çok yakındır.
- Doğrulamada eşikler arasındaki fark çoğunlukla birkaç sorgudur. Örneğin
  seed 42, A: 0,05 eşiği 1.206 doğrulama sorgusunun 866'sını, 0,025 ve 0,01
  eşikleri 860'ını doğru yönlendirdi.
- En yüksek doğrulama başarısı dört durumda birden fazla eşikte eşitti ve
  daha yüksek eşik seçildi: seed 42 B (0,05; 0,01; 0), seed 3407 A (0,01; 0),
  LiveCodeBench A (0,05; 0,025) ve ARC B (0,025; 0,01; 0; üçü de 1.722
  sorgunun 1.220'si).
- Resmî bölmelerde doğrulama hiçbir zaman $t = 0$'ı (ham) tek başına en iyi
  bulmadı. Bütün değerler [`posthoc_tables.md`](results/posthoc_tables.md)
  bölüm 4'tedir.

### Eşiğin değiştirdiği kararlar

| Bölme | Kol | Sorgu | Eşik tetiklendi | Model değişti | Düzeltti | Bozdu |
|---|---|---:|---:|---:|---:|---:|
| 42 | A | 3.450 | 2.337 | 1.294 | 110 | 127 |
| 42 | B | 3.450 | 2.488 | 1.428 | 119 | 132 |
| 999 | A | 3.450 | 1.068 | 388 | 27 | 19 |
| 999 | B | 3.450 | 1.707 | 918 | 78 | 70 |
| 2024 | A | 3.450 | 2.928 | 2.081 | 175 | 211 |
| 2024 | B | 3.450 | 1.859 | 953 | 73 | 85 |
| 2025 | A | 3.448 | 1.849 | 1.334 | 103 | 81 |
| 2025 | B | 3.448 | 2.742 | 2.043 | 164 | 185 |
| 3407 | A | 3.449 | 1.213 | 292 | 20 | 21 |
| 3407 | B | 3.449 | 1.068 | 292 | 26 | 21 |
| **5 bölme toplamı** | A | 17.247 | 9.395 | 5.389 | 435 | 459 |
| **5 bölme toplamı** | B | 17.247 | 9.864 | 5.634 | 460 | 493 |
| LiveCodeBench | A | 1.055 | 468 | 330 | 92 | 20 |
| LiveCodeBench | B | 1.055 | 276 | 130 | 24 | 7 |
| ARC-Challenge | A | 1.172 | 0 | 0 | 0 | 0 |
| ARC-Challenge | B | 1.172 | 236 | 228 | 2 | 4 |

"Düzeltti": Qwen3-8B doğru, ham seçim yanlış. "Bozdu": tersi. Resmî
bölmelerde eşik toplamda A'da 24, B'de 33 sorguyu net olarak kaybettirdi.

### Olasılık kalitesi

| Bölme | Brier A | Brier B | Log kaybı A | Log kaybı B |
|---|---:|---:|---:|---:|
| 42 | 0,1974 | 0,1970 | 0,5732 | 0,5724 |
| 999 | 0,1976 | 0,1980 | 0,5736 | 0,5747 |
| 2024 | 0,2004 | 0,2001 | 0,5806 | 0,5800 |
| 2025 | 0,1988 | 0,1984 | 0,5776 | 0,5765 |
| 3407 | 0,1987 | 0,1978 | 0,5755 | 0,5735 |
| **Beş resmî bölmenin ortalaması** | 0,1986 | 0,1983 | 0,5761 | 0,5754 |
| LiveCodeBench | 0,2373 | 0,2414 | 0,7071 | 0,7179 |
| ARC-Challenge | 0,1893 | 0,1955 | 0,5622 | 0,5753 |
| Sabit 0,5 tahmini (matematiksel referans) | 0,2500 | 0,2500 | 0,6931 | 0,6931 |

Her olasılığa 0,5 veren sabit tahminin Brier skoru 0,25, log kaybı ln 2 ≈
0,6931'dir. Eğitim kümesindeki model başarı oranlarını sabit tahmin olarak
kullanan bir referans hesaplanmadı.

### Aktarım: LiveCodeBench ve ARC-Challenge

Tek veri kümesi olduğu için Dataset-Avg, Sample-Avg'ye eşittir.

| Yöntem | LiveCodeBench (1.055) | ARC-Challenge (1.172) |
|---|---:|---:|
| A · ham | %38,58 | %93,94 |
| B · ham | %36,49 | %93,69 |
| A · eşikli | %45,40 | %93,94 |
| B · eşikli | %38,10 | %93,52 |
| Best Single (Qwen3-8B) | %67,68 | %93,77 |
| E05 kNN · baş ¹ | %39,43 | %93,69 |
| E05 kNN · baş+son ² | %31,28 | %93,77 |
| E05 hibrit ³ | %38,42 | %93,66 |

¹ İki kümede de E05 koduyla E06'da yeniden hesaplandı.
² LiveCodeBench: E05'in kayıtlı aktarım çıktısı. ARC: E05 koduyla E06'da
yeniden hesaplandı.
³ LiveCodeBench: E05'in kayıtlı aktarım çıktısı ($w = 0,25$). ARC:
`compare_e05_arc.py` ile yeniden uygulandı ($w = 0,75$).

Yeniden hesaplanan ve yeniden uygulanan değerler E05'in sonucu değildir;
E05'in yöntemi bu deneyde aynı aktarım eğitim kümesiyle çalıştırıldı.

| Kıyas | LiveCodeBench Δ (puan) [%95 GA] | ARC-Challenge Δ (puan) [%95 GA] |
|---|---:|---:|
| B − A | −2,09 [−3,41; −0,66] | −0,26 [−0,94; +0,34] |
| Eşikli A − A | +6,82 [+4,93; +8,82] | 0,00 [0,00; 0,00] |
| Eşikli B − B | +1,61 [+0,57; +2,66] | −0,17 [−0,60; +0,26] |
| A − Best Single | −29,10 [−32,23; −25,97] | +0,17 [−0,85; +1,11] |
| B − Best Single | −31,18 [−34,22; −28,15] | −0,09 [−1,19; +0,94] |
| Eşikli A − Best Single | −22,27 [−24,93; −19,71] | +0,17 [−0,85; +1,11] |
| Eşikli B − Best Single | −29,57 [−32,42; −26,54] | −0,26 [−1,19; +0,60] |
| A − E05 hibrit | +0,16 [−2,21; +2,43] | +0,28 [−0,77; +1,34] |
| B − E05 hibrit | −1,93 [−4,11; +0,28] | +0,03 [−0,97; +1,05] |
| A − kNN · baş | −0,85 [−3,98; +2,09] | +0,26 [−0,85; +1,37] |
| B − kNN · baş | −2,94 [−6,07; +0,09] | 0,00 [−1,11; +1,11] |

Bütün aktarım kıyasları [`posthoc_tables.md`](results/posthoc_tables.md)
bölüm 7'dedir.

## Ek hesaplar (19 Kasım 2026, `posthoc_analysis.py`)

`evaluate.py` her bölmenin değerlerini ve beş bölmenin yalnız metrik
ortalamalarını yazar. Bu rapordaki bazı sayılar bunlardan türetildi ve
[`posthoc_analysis.py`](posthoc_analysis.py) betiğiyle üretilir:

- beş bölme arasındaki SS değerleri,
- eşleştirilmiş farkların beş bölme ortalaması ve aralığı sıfırı dışarıda
  bırakan bölmelerin listesi,
- Brier ve log kaybının beş bölme ortalaması ve sabit 0,5 referansı,
- eşik etkisinin beş bölme toplamları,
- betik süreleri (kayıtlı başlangıç ve bitiş zamanlarından), GPU belleğinin
  GB karşılığı, yayın kontrolünde prompt başına süreler ve checkpoint
  boyutları.

Notlar:

- Betik yalnız kayıtlı sonuç dosyalarını okur (`summary.json`,
  `training_info.json`, `features_info.json`, `run_info.json`,
  `arc_e05_run_info.json`, `arc_e05_fit.json`, `release_check.json`) ve
  checkpoint'lerin boyutunu ve özetini hesaplar. Benchmark dosyası okunmaz,
  model çalıştırılmaz, orijinal sonuçlar değişmez.
- Betik `446db82`'de commit'lendi, temiz çalışma ağacıyla çalıştırıldı
  (yaklaşık 0,1 sn). Çıktılar `0518e8b`'de commit'lendi:
  [`results/posthoc_tables.md`](results/posthoc_tables.md),
  [`results/posthoc_summary.json`](results/posthoc_summary.json),
  [`logs/posthoc_analysis.log`](logs/posthoc_analysis.log). İkinci bir
  çalıştırma bayt bayt aynı çıktıyı verdi.
- Commit'ten önce, çıktılarını repo dışındaki geçici bir klasöre yazan bir
  deneme çalıştırması yapıldı ve tablo biçimi düzeltildi. Repodaki çıktılar
  commit'lenmiş betikten üretildi.
- Betik, 14 checkpoint'in SHA-256 özetlerini `training_info.json` ile ve
  `arcc_B.pt` özetini `release_check.json` ile karşılaştırır; uyuşmazlıkta
  durur.

## Bulgular

1. **Kısmi fine-tuning katkı vermedi (birincil sonuç).** B − A = +0,02 puan
   Sample-Avg; aralık beş bölmenin hiçbirinde sıfırı dışarıda bırakmadı.
   Dataset-Avg'de fark +0,08 puan; seed 42'de B anlamlı biçimde düşük
   (−0,66 puan), diğer bölmelerde fark anlamsız. Doğrulama kayıpları ve Brier
   skorları (0,1986'ya karşı 0,1983) neredeyse aynı. LiveCodeBench'te B,
   A'dan 2,09 puan düşük kaldı (aralık sıfırın altında). Son MLP'nin çıkış projeksiyonuna rank 8 LoRA eklemek, dondurulmuş
   CLS temsiline göre ölçülebilir bir kazanç sağlamadı. Denetim sırasında B'nin
   havuzlanmış vektörünün adaptörsüz vektörle kosinüs benzerliği 0,9989'un
   üstünde gözlendi (kayıtlı bir dosyada değil); güncelleme temsili çok az
   değiştiriyor.

2. **Başarı tahmini şimdiye kadarki en yüksek ortalamaları verdi, ama E05
   hibritine üstünlüğü zayıf.** A ve B, E05 hibritinden 0,35 ve 0,37 puan
   yüksek. Aralık yalnız 2024'te sıfırın üstünde; seed 42, 999 ve 2025'te A
   hibritten biraz düşük. Dataset-Avg'de fark daha büyük (+0,80 ve +0,87
   puan) ama hiçbir bölmede anlamlı değil. kNN · baş'a göre +0,77 ve +0,79
   puan, yalnız 3407'de anlamlı. Best Single'a göre +3,36 ve +3,38 puan, beş
   bölmede anlamlı; E05 hibriti E04-A'ya göre +2,04 puan kazanmıştı. B'nin
   Dataset-Avg değeri (%71,35), E05'in en yüksek Dataset-Avg değerini (kNN ·
   baş, %70,57) 0,78 puan geçiyor. E06 bunu Laya'ya soru sormadan, sorgu
   başına tek bir kodlayıcı geçişiyle yapıyor.

3. **Eşik, dağılım içinde yardım etmiyor; dağılım dışında kısmen.** Resmî
   bölmelerde eşikli sürümler ortalamayı 0,14 ve 0,19 puan düşürdü. Eşik
   17.247 test sorgusunda A'nın 5.389, B'nin 5.634 kararını Qwen3-8B'ye
   çevirdi; düzelttiği ve bozduğu kararlar neredeyse dengede (435'e 459,
   460'a 493). Doğrulamadaki farklar birkaç sorguluk olduğu için eşik seçimi
   gürültülü. LiveCodeBench'te eşik A'ya +6,82, B'ye +1,61 puan kazandırdı,
   ama iki sürüm de Best Single'ın 22,27 ve 29,57 puan altında kaldı. Eşik,
   dağılım içi doğrulama verisiyle seçildiği için yeni bir veri kümesi
   ailesini öngöremiyor. En yüksek tahmin ile Qwen3-8B'nin tahmini
   arasındaki fark, dağılım dışı sorguyu tanıyan bir ölçü değil.

4. **LiveCodeBench aktarımı E05'teki gibi çöküyor.** A %38,58, B %36,49,
   Best Single %67,68. E05 hibriti (%38,42) ve kNN · baş (%39,43) ile
   farklar anlamsız. LiveCodeBench checkpoint'lerinin doğrulama kaybı (0,5781
   ve 0,5778) resmî bölmelerdekilerle aynı düzeyde; dağılım içi doğrulama
   sorunu göstermiyor. Olasılıklar bu kümede kalibre değil: log kaybı (0,7071
   ve 0,7179), her adaya 0,5 veren sabit tahminin log kaybından (0,6931)
   yüksek. Brier skoru (0,2373 ve 0,2414) sabit 0,5 tahmininin değerine
   (0,25) yakın. Resmî bölmelerde Brier 0,1986 ve 0,1983'tür. Bu sonuç tek
   bir veri kümesine dayanır; genel aktarım kanıtı değildir.

5. **ARC-Challenge yönlendiricileri ayırt etmiyor.** Best Single %93,77;
   bütün yöntemler %93,52–%93,94 arasında ve hiçbir fark anlamlı değil. A'nın
   doğrulamada seçtiği eşik 0 olduğu için eşikli A, ham A ile aynı. ARC'de
   bu havuz neredeyse tavanda. Bu kontrol sızıntı olmadığını ve dağılım
   dışında büyük bir kayıp olmadığını gösterir; yönlendirme kalitesi hakkında
   az bilgi verir.

6. **Literatür bağlamı.** E05 raporundaki (Bulgu 9) LLMRouterBench Table 13
   Dataset-Avg değerleri: GraphRouter %70,29, EmbedLLM %71,24, MODEL-SAT
   %71,88, Avengers %71,94. Bu sayılar bu repoda yeniden üretilmedi. B'nin
   Dataset-Avg değeri (%71,35) EmbedLLM ile MODEL-SAT arasında kalıyor. Bu
   karşılaştırma ancak aynı bölmeler, aynı 20 aday ve aynı metrik
   kullanıldıysa geçerlidir; bu koşullar doğrulanmadı.

   **Güncelleme (24 Kasım 2026):** bkz.
   [`notes/LLMROUTERBENCH_KARSILASTIRILABILIRLIK.md`](../../notes/LLMROUTERBENCH_KARSILASTIRILABILIRLIK.md).
   Koşullar birincil kaynaktan (arXiv:2601.07206v1) ve benchmark kodundan
   denetlendi: aday havuzu, 15 veri kümesi, `split_by_dataset_then_prompt`,
   %70/%30, seed'ler 42, 999, 2024, 2025, 3407, beş seed ortalaması ve metrik
   (AvgAcc = Dataset-Avg) aynı. Bizim verimizle Table 11'in 20 aday satırı
   yeniden üretildi (300 hücrenin 299'u yuvarlama içinde; Best Single %68,01
   ve Oracle %91,64 birebir). Değerler **Table 11**'dedir, "Table 13" adı
   yanlıştır. Kalan uyarılar: yönlendiriciler yeniden çalıştırılmadı, makalede
   aralık yok, RouterDC, EmbedLLM, GraphRouter ve MODEL-SAT'ın değerleri test
   kümesindeki en yüksek skordur. B'nin konumu (EmbedLLM'in 0,11 puan üstü,
   MODEL-SAT'ın 0,53 puan altı) bölmeler arası standart sapmasından (1,11)
   küçük farklardır; anlamlılık iddiası yapılmaz.

## Hız ve kaynak kullanımı

Süreler, betiklerin kaydettiği başlangıç ve bitiş zamanlarından hesaplandı
(`posthoc_analysis.py`). Python'un açılışı ve kütüphanelerin içe aktarılması
bu sürelere dahil değildir.

| Adım | Ortam | Cihaz | Süre |
|---|---|---|---:|
| `extract.py` (12.639 girdi, batch 8) | yeni | GPU | 159,3 sn (ileri geçişler 155,7 sn) |
| `train.py` (7 bölme × 2 kol) | yeni | GPU | 46,75 sn (kol başına 1,42–2,75 sn) |
| `compare_e05_arc.py --stage all` | eski | GPU (`signals`) | 85,0 sn (fit 30,2; signals 53,2; score 0,6) |
| `evaluate.py` | yeni | CPU | 25,4 sn |
| `test_training.py` / `test_evaluation.py` | kaydedilmedi | CPU | 4,66 / 0,01 sn (unittest çıktısı) |
| `posthoc_analysis.py` | yeni | CPU | yaklaşık 0,1 sn |
| `release_check.py` (6 mod, 1.172 ARC sorgusu) | yeni | GPU + CPU | 470,7 sn |

- **GPU belleği (en yüksek ayrılan):** `extract.py` 1,84 GB
  (1.842.980.352 bayt), `release_check.py` 1,71 GB. `train.py` ve
  `compare_e05_arc.py` için kaydedilmedi.
- **Sorgu başına çıkarım süresi** (yayımlanan paket, `release_check.json`,
  1.172 ARC sorgusu, tek ölçüm):

  | Mod | Süre | Sorgu başına |
  |---|---:|---:|
  | GPU, `predict_batch`, batch 8 | 6,33 sn | 5,4 ms |
  | GPU, `predict`, batch 1 | 23,65 sn | 20,2 ms |
  | CPU float32, `predict`, batch 1 (8 iş parçacığı) | 361,64 sn | 308,6 ms |

  Aynı süreçte yönlendiricinin yüklenmesi CUDA'da 1,35 sn, CPU'da 0,79 sn
  sürdü (Laya ağırlıkları yerel önbellekte).
- E05-D sorgu başına iki Laya sorusu soruyordu (E05'te 12,37 + 11,65 ms,
  fast path). E06 tek bir kodlayıcı geçişi yapar. Ölçüm düzenleri farklı
  olduğu için bu sayılar doğrudan karşılaştırılmamalıdır.
- Eğitilen parametreler küçüktür: A 135.828, B 165.012. Bir checkpoint
  546.929–669.057 bayttır.

## Sınırlılıklar

- **Bölmeler örtüşür.** Aynı sorgu birden çok bölmenin test kümesinde yer
  alabilir. Güven aralıkları her bölme için ayrıdır; beş bölme bağımsız beş
  tekrar sayılmamalıdır.
- **Aktarım kontrollerinin her biri tek veri kümesidir.** LiveCodeBench tek
  bir kod yarışması ailesidir. ARC-Challenge tavana yakın olduğu için
  yönlendiricileri ayırt etmez.
- **Temsil seçimi.** E06, `final_norm`'dan sonraki CLS vektörünü kullanır.
  Laya kendi kararlarında her seçeneğin başındaki `[MASK]` konumunu kullanır;
  kodlayıcı yapılandırmasındaki `classifier_pooling` değeri `mean`'dir. Ortalama
  havuzlama ya da maske konumu denenmedi. Bu bir tasarım seçimidir.
- **Kısmi fine-tuning dardır.** LoRA yalnız son katmandaki tek bir matrise
  (son MLP'nin `Wo`) rank 8 ile eklendi. Daha geniş fine-tuning (birden çok
  katman, dikkat matrisleri, daha yüksek rank) denenmedi. B − A ≈ 0 sonucu
  yalnız bu dar ayar için geçerlidir.
- **Ayarlar sabittir.** Tahmin katmanı genişliği, öğrenme oranları ve epoch
  sayısı protokolde sabitlendi, aranmadı. Epoch ve eşik tek bir %85/%15 iç
  bölmeyle seçildi; çapraz doğrulama yapılmadı.
- **Sayısal duyarlılık.** Kodlayıcı bf16 ile çalışır; sonuçlar batch
  boyutuna ve dolguya bağlıdır. Yayın kontrolünde batch 1, 1.172 ARC
  sorgusunun 34'ünde, CPU float32 38'inde ham seçimi değiştirdi; olasılıklar
  0,10'a kadar değişti. 0,025 eşiği bu gürültünün içindedir. Deneydeki bütün
  özellikler aynı düzende (uzunluğa göre sıralı, batch 8) çıkarıldı.
- **Ortamlar.** Yeni ortam, PyTorch ve diğer ortak kütüphaneleri eski
  ortamın `site-packages` klasöründen `.pth` kaydıyla yükler
  (`release_check.json`'daki `torch_file` eski ortamı gösterir). Eski ortam
  silinirse yeni ortam da çalışmaz. E05 hibritinin ARC'ye uygulanması eski
  ortamı gerektirir.
- **Olasılıklar dağılım dışında kalibre değil.** LiveCodeBench'te log kaybı
  sabit 0,5 tahmininden kötüdür. Olasılıklar güven eşiği olarak kullanılmadan
  önce kalibrasyon denetlenmelidir.
- **Çevrimdışı değerlendirme.** Yönlendirme kalitesi benchmark'taki kayıtlı
  0/1 sonuçlara dayanır. Maliyet, gecikme ve cevap uzunluğu modellenmez.
- **SHA-256 özetleri ve satır sonları.** Kayıt anında CRLF olan dosyaların
  (JSON sonuçları, içe aktarılan E05 ve `shared/` kaynakları) özetleri temiz
  bir Linux klonunda farklı çıkar ("Plandan sapmalar ve kayıt notları").
- **Denetim gözlemleri kayıt dosyasında değil.** Sızıntı ve tokenizasyon
  kontrolleri ile kosinüs gözlemi (≥ 0,9989) denetim oturumunda yapıldı;
  bunları yeniden üreten bir betik yoktur.

## Yayın: Mini Intelligence

E06'nın B kolu, tezden bağımsız, herkese açık bir depo olarak yayımlandı.

- **Depo:** <https://github.com/yahya308/Mini-Intelligence> (herkese açık,
  Apache-2.0). **Sürüm:** [v1.0.0](https://github.com/yahya308/Mini-Intelligence/releases/tag/v1.0.0),
  commit `33f02fe`.
- **Ad.** Kullanıcı adı "Mini Intelligence" olarak belirledi. GitHub depo
  adlarında boşluk ve Türkçe "İ" kullanılamadığı için depo adı
  `Mini-Intelligence` oldu. Python paketi `mini_intelligence`, sınıf
  `MiniIntelligence`, komut `mini-intelligence`. Eski adlar takma ad olarak
  kaldı: `E06Router` ve `laya-e06`.
- **İçerik:** çıkarım kodu, `adapter.safetensors` (LoRA matrisleri ve tahmin
  katmanı, 165.012 parametre, float32), `router_config.json` (aday sırası,
  geri dönüş kuralı, seçilen epoch, Laya sürümü ve özetler), birim testleri,
  iki bakım aracı (`tools/export_adapter.py`, `tools/verify_release.py`),
  Apache-2.0 `LICENSE` (Laya'nın GitHub deposundaki lisans metniyle aynı,
  satır sonları hariç), `THIRD_PARTY_NOTICE.md`, `CITATION.cff` ve README
  (model kartı: kullanım, eğitim, sonuçlar, sınırlılıklar). Laya'nın temel
  ağırlıkları, eğitim promptları ve model cevapları dağıtılmaz; temel
  ağırlıklar ilk kullanımda sabit revizyonla Hugging Face'ten indirilir.
- **Yayımlanan checkpoint:** `artifacts/checkpoints/arcc_B.pt` (SHA-256
  `8de1d26d…`). B kolu, 15 özgün veri kümesinin 11.481 sorgusuyla eğitildi
  (9.759 eğitim, 1.722 doğrulama), ARC tamamen dışarıda tutuldu. Seçilen epoch
  15, eşik 0,025, geri dönüş modeli Qwen3-8B. `adapter.safetensors` SHA-256
  `6273d478…`. Yayın commit'i (`33f02fe`, 16:20) temiz yeniden çalıştırmadan
  önce, ilk çalıştırmanın checkpoint'inden hazırlandı. Yeniden çalıştırmadaki
  `arcc_B.pt` aynı SHA-256 özetini verdi; etiket ve GitHub sürümü sonuç
  commit'inden (`6418b42`) sonra yayımlandı.
- **Bu checkpoint'in seçilme nedeni:** E06'nın 14 checkpoint'i arasında 15
  veri kümesinin tamamıyla eğitilen tek checkpoint'tir ve kendisine ait,
  hiç kullanılmamış bir dağılım dışı ölçümü (ARC) vardır. Resmî bölmelerin
  sonuçları bu tarifi tanımlar, bu checkpoint'i değil; genel README de bunu
  belirtir. B kolu, deneyin fine-tuning yapılan koludur. Resmî bölmelerde A
  ile farkı yoktur (+0,02 puan); LiveCodeBench'te A'dan 2,09 puan, ARC'de
  0,26 puan (anlamsız) düşüktür.
- **Varsayılan politika ham:** İlk taslakta varsayılan eşikliydi; denetimden
  sonra ham yapıldı. Ham yönlendirme protokolün birincil politikasıdır. Eşik
  resmî ortalamaları düşürdü. Bu checkpoint'in eşiği doğrulamada eşitlikle
  seçildi (0,025; 0,01 ve 0 eşit) ve 0,025 sayısal gürültünün içindedir.
  Eşikli politika `--policy gated` ile kullanılabilir.
- **Kendi kendine yeterli README.** Tez reposu herkese açık değil
  (`yahya308/adaptive-llm-routing` gizli). Bu yüzden genel README sonuçları ve
  sınırlılıkları kendi içinde verir ve tez reposuna bağlantı vermez.
- **Doğrulama** ([`release_check.md`](results/release_check.md)):
  - Temiz bir v1.0.0 klonunda birim testleri geçti ve kısa bir deneme
    çalıştırması yapıldı. Bu iki kontrolün log dosyası yoktur.
  - `release_check.py` (`96db2b0`), paketi temiz bir v1.0.0 klonundan
    kurmadan yükledi ve 1.172 ARC sorgusunda altı modda çalıştırdı.
    Sonuçlar `7aef592`'de commit'lendi.
  - 14 kimlik kontrolünün hepsi geçti: yayımlanan tensörler `arcc_B.pt` ile
    aynı, adaptör özeti yayımlanan değerle aynı, kayıt anahtarları ve
    baş+son token kimlikleri çıkarım kaydıyla aynı.
  - Deneyin batch düzeninde (mod a) paket kayıtlı olasılıkları en fazla
    3,6e-07 farkla yeniden üretti. 1.172 sorgunun hepsinde ham ve eşikli
    seçim aynıydı: ham %93,69, eşikli %93,52. Aynı süreçteki ikinci çalıştırma
    bit düzeyinde aynıydı.
  - Mod a'ya göre: batch 1 ham seçimi 34, eşikli seçimi 45 sorguda; CPU
    float32 38 ve 46 sorguda değiştirdi (en büyük |Δp| 0,075 ve 0,10). Yalnız
    ARC'den oluşan 8'lik batch'ler ham seçimi hiç, eşikli seçimi 1 sorguda
    değiştirdi. Yönlendirilmiş ARC doğruluğu bütün modlarda %93,52–%93,77
    arasında kaldı.
- **Genel README'nin düzeltilmesi.** v1.0.0 README'sindeki sayısal duyarlılık
  cümleleri, 269 ARC sorgusunda elle yapılmış önceki bir kontrolden
  geliyordu (batch 1: 269 sorgunun 4'ünde değişiklik; CPU: 48 sorgunun
  47'sinde uyum; en fazla yaklaşık 0,05 fark). Bu cümleler
  `Mini-Intelligence` deposunun `main` dalında `08ba723` commit'iyle
  düzeltildi ve sürüm notlarına bir düzeltme paragrafı eklendi. Kod,
  ağırlıklar ve `v1.0.0` etiketi değişmedi; etiketteki README eski cümleleri
  içerir.
- **Kayıtla desteklenmeyen bir cümle (düzeltildi).** Genel README ilk
  sürümünde LiveCodeBench'te Brier skorunun sabit bir öncülden (constant
  prior) iyi olmadığını söylüyordu. E06'nın sonuç dosyalarında böyle bir öncül
  hesabı yoktur. Kayıtlı dosyalar yalnız sabit 0,5 tahminiyle karşılaştırmaya
  izin verir (Brier 0,2373 ve 0,2414, 0,25'in biraz altında; log kaybı
  0,6931'in üstünde). Cümle `Mini-Intelligence` deposunun `main` dalında
  `134b942` commit'iyle kayıtlı değerlerle değiştirildi: resmî bölmelerde
  Brier 0,198 ve log kaybı 0,575; LiveCodeBench'te 0,241 ve 0,718 (sabit 0,5
  tahmininin 0,693'lük log kaybından kötü).

### Commit geçmişinin yeniden yazılması (19 Kasım 2026)

Kullanıcının isteğiyle, Claude'un GitHub'da katkıda bulunan olarak görünmemesi
için `Mini-Intelligence` deposundaki üç commit mesajının sonundaki
`Co-Authored-By: Claude …` satırı silindi. Geçmiş yeniden yazıldı, `main` ve
`v1.0.0` etiketi zorla push'landı. Dosya içerikleri değişmedi: her commit'in
tree özeti aynıdır. Bu rapordaki eski commit numaraları şu yeni numaralara
karşılık gelir:

| Eski | Yeni | Tree (değişmedi) | Konu |
|---|---|---|---|
| `33f02fe` | `14623fc` | `64b41bc` | İlk yayın, `v1.0.0` etiketi |
| `08ba723` | `32734cd` | `84d7ad3` | Duyarlılık cümlelerinin düzeltilmesi |
| `134b942` | `fc8f252` | `9a5b591` | Kalibrasyon cümlesinin düzeltilmesi |

`results/release_check.*` dosyaları doğrulamanın yapıldığı anı kaydettiği için
eski `33f02fe` numarasını içerir; o commit'in dosyaları yeni `14623fc` ile
aynıdır.

## Dosyalar

- `README.md`: bu rapor. "Deney öncesi protokol" bölümü `e93a66b`'de, "Protokol
  değişikliği" bölümü `de1d528`'de kaydedildi.
- [`CALISMA_GUNLUGU.md`](CALISMA_GUNLUGU.md): adım adım çalışma günlüğü,
  Laya kurulumunun tekrarı ve model dosyalarının özetleri.
- [`data.py`](data.py): 12.653 kaydın sorgu kümesi, 20 sonuç, ARC'nin
  okunması ve yedi bölmenin eğitim/test satırları.
- [`encoder.py`](encoder.py): sabitlenen Laya revizyonu ve son katmanın MLP'si
  (CLS konumunda yeniden hesaplama için).
- [`extract.py`](extract.py): baş+son CLS özelliklerinin çıkarımı (GPU).
- [`model.py`](model.py): başarı tahmin katmanı ve son MLP'nin `Wo`'suna
  LoRA.
- [`train.py`](train.py): iki kolun yedi bölmede eğitimi, epoch ve eşik
  seçimi, checkpoint'ler.
- [`evaluate.py`](evaluate.py): puanlama, karşılaştırmalar, bootstrap,
  tablolar.
- [`compare_e05_arc.py`](compare_e05_arc.py): E05 hibritinin ARC'ye
  uygulanması (eski ortam).
- [`provenance.py`](provenance.py): Git durumu ve yüklenen tez kaynaklarının
  özetleri.
- [`release_check.py`](release_check.py): yayımlanan paketin doğrulanması.
- [`posthoc_analysis.py`](posthoc_analysis.py): ek hesaplar.
- [`test_training.py`](test_training.py),
  [`test_evaluation.py`](test_evaluation.py): birim testleri.
- `artifacts/e06_probabilities.npz`: yedi bölmenin test sorguları için A ve
  B'nin 20 adaylık olasılıkları.
- `artifacts/e06_routes.csv.gz`: test sorgusu başına ham ve eşikli seçimler,
  puanlar ve geri dönüş göstergesi.
- `artifacts/comparison_scores.csv.gz`: bütün yöntemlerin sorgu puanları.
- `artifacts/arc_e05_signals.csv`, `artifacts/arc_e05_hybrid.csv`: ARC'de
  E05'in Laya etiketleri ve hibrit seçimleri.
- `artifacts/checkpoints/`: 14 checkpoint (7 bölme × 2 kol).
- `artifacts/release_check_probabilities.npz`: yayın kontrolünün sorgu
  başına olasılıkları (prompt metni yok).
- [`results/features_info.json`](results/features_info.json): çıkarım
  ortamı, revizyonlar, sayılar, kontrol değerleri, özetler.
- [`results/training_info.json`](results/training_info.json): ayarlar, iç
  bölmeler, epoch geçmişi, eşikler, checkpoint özetleri.
- [`results/summary.json`](results/summary.json): metrikler, eşleştirilmiş
  farklar, olasılık kalitesi, eşik etkisi, referans kaynakları.
- [`results/tables.md`](results/tables.md): `evaluate.py`'nin tabloları.
- [`results/run_info.json`](results/run_info.json): `evaluate.py`'nin
  ortamı, Git durumu ve girdi özetleri.
- [`results/arc_e05_fit.json`](results/arc_e05_fit.json),
  [`results/arc_e05_summary.json`](results/arc_e05_summary.json),
  [`results/arc_e05_run_info.json`](results/arc_e05_run_info.json): E05
  hibritinin ARC'ye uygulanması.
- [`results/release_check.md`](results/release_check.md),
  [`results/release_check.json`](results/release_check.json): yayın
  doğrulaması.
- [`results/posthoc_tables.md`](results/posthoc_tables.md),
  [`results/posthoc_summary.json`](results/posthoc_summary.json): ek
  hesaplar.
- `results/env_new_pip_freeze.txt`, `results/env_old_pip_freeze.txt`: iki
  ortamın paket listeleri.
- [`logs/`](logs/): `extract`, `train`, `compare_e05_arc`, `evaluate`, iki
  test dosyası, `release_check` ve `posthoc_analysis` logları.
- `.cache/` (Git'e girmez): özellik önbelleği, E05 hibritinin ARC uyumu,
  checkpoint'lerin ilk kopyaları.

Ortak kod: `thesis/shared/benchmark.py`, `thesis/shared/metrics.py`. E05'ten
`bench_inputs.py`, `input_design.py`, `knn_baseline.py`, `routing.py`,
`evaluate.py`, `evaluate_secondary.py` ve `run.py` değiştirilmeden içe
aktarılır. `compare_e05_arc.py` ayrıca E02 ve E03'ün tasarım dosyalarını ve
`thesis/shared/laya_runner.py`'yi yükler. Yüklenen her tez dosyasının özeti
bilgi dosyalarının `loaded_source_sha256` alanındadır.

## Yeniden çalıştırma

Gerekenler: yerel LLMRouterBench sonuç dosyaları (ARC-Challenge dahil),
Hugging Face önbelleğinde Laya'nın `e333cb7` ve `7b928d8` revizyonları, E05'in
artefaktları (`e05_laya_predictions.csv`, `knn_scores.csv`,
`hybrid_scores.csv.gz`, `transfer_scores.csv.gz`). Yeni ortamın kurulumu
[çalışma günlüğündedir](CALISMA_GUNLUGU.md) ("Kurulumun tekrarı"). Komutlar
proje kökünden, PowerShell'de çalıştırılır. Loglar önce `%TEMP%`'e yazılır,
sonra `logs\` klasörüne taşınır; böylece betiklerin başta okuduğu Git durumu
temiz kalır.

```powershell
cd <LOCAL_WORKSPACE>\adaptive-llm-routing
$e06 = "thesis\experiments\06_model_success_prediction"
# 1. Özellik çıkarımı (yeni ortam, GPU, yaklaşık 3 dakika)
cmd /c ".venv\Scripts\python.exe -X utf8 $e06\extract.py > %TEMP%\extract.log 2>&1"
# 2. Eğitim, 7 bölme × 2 kol (yeni ortam, GPU, yaklaşık 1 dakika)
cmd /c ".venv\Scripts\python.exe -X utf8 $e06\train.py > %TEMP%\train.log 2>&1"
# 3. E05 hibritinin ARC'ye uygulanması (ESKİ ortam, GPU, yaklaşık 1,5 dakika)
cmd /c "..\LLMRouterBench\.venv\Scripts\python.exe -X utf8 $e06\compare_e05_arc.py --stage all > %TEMP%\compare_e05_arc.log 2>&1"
# 4. Değerlendirme (yeni ortam, CPU, yaklaşık 30 sn)
cmd /c ".venv\Scripts\python.exe -X utf8 $e06\evaluate.py > %TEMP%\evaluate.log 2>&1"
# 5. Birim testleri
cmd /c ".venv\Scripts\python.exe -X utf8 -B $e06\test_training.py -v > %TEMP%\test_training.log 2>&1"
cmd /c ".venv\Scripts\python.exe -X utf8 -B $e06\test_evaluation.py -v > %TEMP%\test_evaluation.log 2>&1"
# 6. Ek hesaplar (CPU, yaklaşık 0,1 sn; yalnız kayıtlı dosyaları okur)
cmd /c ".venv\Scripts\python.exe -X utf8 $e06\posthoc_analysis.py > %TEMP%\posthoc_analysis.log 2>&1"
Move-Item -Force $env:TEMP\extract.log, $env:TEMP\train.log, $env:TEMP\compare_e05_arc.log, $env:TEMP\evaluate.log, $env:TEMP\test_training.log, $env:TEMP\test_evaluation.log, $env:TEMP\posthoc_analysis.log "$e06\logs\"
```

Yayın doğrulaması (yeni ortam, GPU ve CPU, yaklaşık 8 dakika). Paket kurulmaz;
temiz bir klondan yüklenir. Betik deney klasöründen çalıştırılır.

```powershell
git clone --branch v1.0.0 https://github.com/yahya308/Mini-Intelligence.git $env:TEMP\mi_verify\Mini-Intelligence
cd thesis\experiments\06_model_success_prediction
cmd /c "..\..\..\.venv\Scripts\python.exe -X utf8 release_check.py --package %TEMP%\mi_verify\Mini-Intelligence > %TEMP%\release_check.log 2>&1"
Move-Item -Force $env:TEMP\release_check.log logs\
```

- Sıra önemlidir: `train.py` `extract.py`'nin önbelleğini ve
  `features_info.json`'u, `evaluate.py` `train.py`'nin ve
  `compare_e05_arc.py`'nin çıktılarını okur. `posthoc_analysis.py` ve
  `release_check.py` en sonda çalışır.
- `compare_e05_arc.py` eski ortamda (Laya 0.3.20) çalıştırılır; `signals`
  aşaması bunu denetler. Aşamalar `--stage fit|signals|score` ile ayrı da
  çalıştırılabilir; `score`, `signals` aşamasının kaydını ister.
- `extract.py` Laya sürümünü ve ağırlık özetini, `train.py` Laya sürümünü,
  model revizyonunu ve özellik önbelleğinin özetini denetler; uyuşmazlıkta
  durur.
- **RAM:** `extract.py`, `train.py`, `compare_e05_arc.py` ve `evaluate.py`
  benchmark dosyalarını okur; aynı anda çalıştırılmamalıdır.
- Kayıtlı sonuçlar bu sırayla, `921daf1`'den (yayın doğrulaması `96db2b0`'dan,
  ek hesaplar `446db82`'den) üretildi. Komutların log yönlendirmesi önerilen
  biçimdir; kayıtlı çalıştırmaların tam komut satırları kaydedilmedi.

## Sonraki adımlar

- **Dağılım dışı sorguyu tanımak.** Tahmin farkına dayalı eşik
  LiveCodeBench'i kurtarmadı. Eğitim kümesine uzaklık (ör. kodlayıcı
  temsilinde en yakın komşu benzerliği) ya da yoğunluk tahminiyle çalışan bir
  geri dönüş kuralı, birden fazla dışarıda tutulan veri kümesiyle (örneğin
  her seferinde bir veri kümesi ailesi) denenebilir.
- **Sinyalleri birleştirmek.** E05'te kNN ile Laya tablosu birbirini
  tamamladı. E06 olasılıklarını kNN veya gömme (embedding) tabanlı bir
  kNN ile karıştırmak denenebilir.
- **Daha geniş fine-tuning ve temsil.** Birden çok katmanda LoRA, ortalama
  havuzlama ya da maske konumu temsili; eşik ve epoch için çapraz doğrulama.
- **Maliyet farkındalığı.** Başarı olasılıkları, model maliyetiyle
  birleştirilerek "yeterince iyi ve en ucuz" model seçimine kullanılabilir.
