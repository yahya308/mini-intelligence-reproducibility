# E05 — Görev türü ve zorlukla model seçimi

## Kısa sonuç

- **Birincil karşılaştırma (önceden belirlendi):** Ana yöntem D, Sample-Avg'de
  %68,25 aldı. E04-A'nın tekrarı olan A %67,69 aldı. Fark +0,56 puan.
  Eşleştirilmiş %95 güven aralığı beş bölmenin yalnız ikisinde (2024, 2025)
  sıfırın üstünde kaldı, hiçbirinde sıfırın altında kalmadı. Kazanç küçük ve
  bölmeler arasında tutarlı değil.
- **Zorluk sorusu** aynı metin görünümünde küçük ama daha tutarlı bir katkı
  verdi: D − C = +0,60 puan, beş bölmenin dördünde anlamlı. **Baş+son
  görünümü** tek başına katkı vermedi: C − A = −0,04 puan.
- Basit bir **TF-IDF kNN** yönlendiricisi (%69,31) bütün Laya tablo
  kollarından yüksek çıktı.
- E05'in en yüksek Sample-Avg değeri **kNN + kategori × zorluk karışımında**:
  %69,73 (Dataset-Avg %70,48). Karışım E04-A'yı +2,04 puanla geçti, beş
  bölmenin dördünde anlamlı. Karışımın içinde zorluk bilgisinin ek katkısı
  yalnız +0,04 puan.
- **LiveCodeBench** tamamen ayrılınca öğrenilen bütün yönlendiriciler Best
  Single'ın (Qwen3-8B, %67,68) çok altına düştü.

## Amaç

E03 ve E04, sekiz kaba görev türünün yönlendirmede darboğaz olduğunu
gösterdi. Tür kusursuz bilinseydi öğrenilmiş tablo %67,94 alırdı. Veri
kümesi kusursuz bilinseydi %70,34 alırdı. Örneğin tek bir `code` türü, kısa
fonksiyon sorularını (humaneval, mbpp) ve zor yarışma sorularını
(livecodebench) ayıramıyor.
[E03 bulguları](../03_benchmark_informed/README.md)

Ayrıca Laya'da sorgu için kalan 423 token birçok sorguya yetmiyor.
11.481 sorgunun 4.004'ü (%34,88) bu sınırdan uzun. E03 ve E04'te bu
sorguların yalnız baş kısmı görüldü.

E05, E03'te önerilen iki fikri birlikte test eder:

- **Zorluk sorusu (Fikir 5):** Laya'ya ikinci bir soru sorulur: "Bu sorgu
  tipik bir 7–9B model için kolay mı, orta mı, zor mu?" Model, eğitimden
  öğrenilen kategori × zorluk tablosuyla seçilir. Beklenti: aynı kategorideki
  kolay ve zor sorulara farklı modeller seçmek.
- **Baş+son görünümü (Fikir 4):** Uzun sorgularda yalnız ilk 423 token yerine
  ilk 211 ve son 212 token verilir. Beklenti: metnin sonundaki bilgi de
  Laya'ya ulaşsın.

Planlama aşamasındaki ön incelemede basit bir TF-IDF kNN yönlendiricisi
E04-A'yı geçmişti (%69,31'e karşı %67,69). Bu yüzden kNN, E05'e sabit
ayarlarla bir karşılaştırma yöntemi olarak eklendi. İkincil analizde kNN ile
Laya'nın tablosu birleştirildi.

## Deney öncesinde belirlenen protokol

> Bu bölüm değerlendirmeden önce `b646624` commit'iyle kaydedildi
> (18.11.2026, 19:50, UTC+3). Laya çıkarımı 19:51'de, değerlendirme
> 23:04'te başladı. Bölümün metni aşağıda değiştirilmeden korunur.
> Uygulama ayrıntıları ve kayıt notları "Yöntem" bölümündedir.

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

## Kurulum

E03 ve E04 ile aynıdır.

- LLMRouterBench performans ayarı: 15 veri kümesi, 11.481 sorgu, 20 aday
  model. Değerlendirme, aday modellerin benchmark'taki kayıtlı 0/1 cevap
  puanlarını kullanır. Yeni LLM cevabı üretilmez.
  [Veri kümeleri ve aday modeller](../../config/llmrouterbench_performance.yaml)
- Resmî `split_by_dataset_then_prompt` bölmesi, 42, 999, 2024, 2025 ve 3407
  tohumlarıyla. Her bölmede eğitimde 8.031–8.033 (%70), testte 3.448–3.450
  (%30) sorgu bulunur. Test anahtarları E03'ün kayıtlı bölmelerinden okunur.
  Beş bölmede toplam 17.247 test sorgusu, üç seçenek sırasıyla 51.741 karar
  vardır.
- Laya: `convaiinnovations/laya`, revizyon `7b928d8`, laya 0.3.20, CUDA fast
  path, batch 8. Her geçişte tek soru sorulur.
- 20 modelin puan matrisi iki değerlendirmede de aynıdır
  (`score_matrix_sha256` = `9824bd31…`).

## Yöntem

### Laya'ya sorulan iki soru

Her soru ayrı bir geçişte sorulur. Talimatlar ve seçenekler
[`results/inference_info.json`](results/inference_info.json) içinde
kayıtlıdır.

| Soru | Talimat | Seçenekler |
|---|---|---|
| Kategori (E02a/E03 ile aynı) | "What kind of task is the user's query? Do not solve it; only classify it." | `math`: a mathematics problem · `code`: writing or fixing program code · `medical`: a medicine or health question · `finance`: a finance or accounting question · `science`: a natural science question · `logic`: a logic puzzle or rule-following task · `emotion`: recognizing emotions in a dialogue · `general`: a general knowledge question |
| Zorluk (yeni) | "How difficult would this query be for a typical 7-9B language model to answer correctly? Classify the task without solving it." | `easy`: routine recall or one straightforward step · `medium`: several familiar steps or some domain knowledge · `hard`: non-routine reasoning, many constraints, or specialist knowledge |

Her soru üç seçenek sırasıyla sorulur. Kategori sorusu E03'ün üç sırasını
kullanır. Zorluk sorusunun sıraları döngüseldir; her etiket her konumda bir
kez bulunur.

| Sıra | Kategori seçenekleri | Zorluk seçenekleri |
|---|---|---|
| 0 | math, code, medical, finance, science, logic, emotion, general | easy, medium, hard |
| 1 | finance, emotion, code, logic, general, math, science, medical | medium, hard, easy |
| 2 | logic, finance, science, code, medical, emotion, general, math | hard, easy, medium |

### İki sorgu görünümü

- **Baş:** sorgunun ilk 423 tokenı (E03 ve E04 ile aynı).
- **Baş+son:** ilk 211 ve son 212 token. 423 tokena sığan sorgularda iki
  görünüm aynıdır.

Görünümler Laya tokenizer'ının token kimlikleriyle kurulur. Laya'nın soru
kısmı da token kimlikleriyle eklenir. Böylece baş ile son birleştirilirken
sınırdaki tokenlar birleşmez ya da bölünmez. Sorgudaki `[MASK]` tokenı
boşlukla değiştirilir.

| | Değer |
|---|---:|
| Sorgu | 11.481 |
| 423 tokendan uzun sorgu | 4.004 (%34,88) |
| Ayrı girdi, baş | 9.411 |
| Ayrı girdi, baş+son | 11.467 |

Baş görünümünde ayrı girdi sayısı daha azdır. Aynı uzun başlangıcı paylaşan
farklı sorgular bu görünümde aynı girdiye düşer.

### Laya çıkarımı

- Baş görünümünün kategori cevapları E03'ün kayıtlı çıktısından alınır.
  Kontrol için her sırada rastgele 64 sorgu yeniden soruldu. Üç sırada da
  64/64 cevap E03 ile aynı çıktı.
- Baş+son görünümünde kategori sorusu yalnız değişen 3.993 ayrı girdiye
  soruldu. Değişmeyen girdiler E03 cevabını kullanır.
- Zorluk sorusu iki görünümün toplam 13.404 ayrı girdisine soruldu
  (9.411 baş + 3.993 değişen baş+son girdisi).
- Her sorgu, görünüm ve sıra için kategori ve zorluk etiketi
  `artifacts/e05_laya_predictions.csv` dosyasındadır.

### Kategori × zorluk tablosu

Her dış bölme, görünüm ve seçenek sırası için tablo yalnız eğitim
sorgularından öğrenilir. Model $m$ için $\bar p_{c,m}$, kategori $c$'deki
eğitim başarısı; $\bar p_{c,d,m}$, kategori $c$ ve zorluk $d$ hücresindeki
eğitim başarısı olsun. Hücrede $n_{c,d}$ eğitim sorgusu olsun.
$n_{c,d} \ge 30$ ise tahmin şöyledir.

$$
\hat p_{c,d,m} = \bar p_{c,m} + \frac{n_{c,d}}{n_{c,d} + \lambda}\left(\bar p_{c,d,m} - \bar p_{c,m}\right)
$$

$n_{c,d} < 30$ ise $\hat p_{c,d,m} = \bar p_{c,m}$ olur. $\lambda$, kategori
ortalamasına verilen ağırlıktır (sözde gözlem sayısı). Adaylar ∞, 300, 100,
30 ve 0'dır. $\lambda = \infty$ yalnız kategori tablosudur. $\lambda = 0$,
yeterli destekli hücrede doğrudan hücre ortalamasını kullanır. Örneğin bir
hücrede 100 eğitim sorgusu varsa ve $\lambda = 100$ seçildiyse, tahmin
kategori ortalaması ile hücre ortalamasının tam ortasıdır.

- **$\lambda$ seçimi:** Her dış eğitim kümesinde beş katlı iç çapraz
  doğrulama yapılır. Aynı tam prompt'a sahip sorgular aynı kata düşer. Kat
  tohumu bölme tohumudur. İki görünüm ve üç sıra aynı katları kullanır.
  Hedef, üç sıra ve beş kat üzerinden havuzlanmış ortalama sorgu
  başarısıdır. Eşitlikte kategori ortalamasına daha çok ağırlık veren değer
  seçilir. Seçilen $\lambda$ ile tablo bütün dış eğitim kümesinde yeniden
  öğrenilir.
- **Kollar:** A ve C $\lambda = \infty$ kullanır (yalnız kategori). B ve D,
  kendi görünümü için seçilen $\lambda$'yı kullanır.
- **Model seçimi:** En yüksek tahmini alan model seçilir. Eşitlikte
  eğitimdeki Best Single, o da yoksa en küçük model sırası seçilir (E03'ün
  `choose` kuralı).
- **Test puanı:** Bir test sorgusunun puanı, üç sıranın seçtiği modellerin
  cevap puanlarının ortalamasıdır.

### TF-IDF kNN taban çizgisi

- **Metin:** Laya tokenizer'ındaki (aynı revizyon) token sınırlarına denk
  gelen ham metin. Baş: ilk 423 tokenın metni. Baş+son: ilk 211 tokenın
  metni, bir boşluk ve son 212 tokenın metni.
- **Vektörler:** TF-IDF, 1–2 gram, `min_df` 2, logaritmik terim sıklığı
  (`sublinear_tf`). Sözlük yalnız eğitim sorgularından kurulur.
- **Tahmin:** Kosinüs benzerliği en yüksek 32 eğitim sorgusu alınır. Her
  modelin tahmini, bu komşulardaki cevap puanlarının benzerlik ağırlıklı
  ortalamasıdır.

$$
\hat p^{\,kNN}_{m}(q) = \frac{\sum_{j \in N_{32}(q)} \cos(q, x_j)\, s_{j,m}}{\sum_{j \in N_{32}(q)} \cos(q, x_j)}
$$

- **Seçim:** En yüksek tahmin seçilir. Aralarındaki fark 1e-10'dan küçük
  tahminler eşit sayılır. Eşitlikte eğitimdeki ortalama başarısı en yüksek
  model, sonra en küçük model sırası seçilir. Komşularla hiç ortak terim
  yoksa bütün tahminler eşit olur ve bu kural eğitimdeki en iyi modeli seçer.
- kNN seçenek sırası kullanmaz. Her sorgu için tek karar verir.

### kNN + tablo karışımları (ikincil, önceden belirlendi)

Karışımlar baş+son görünümünü kullanır. Her model için kNN tahmini ile
Laya tablosunun tahmini birleştirilir.

$$
\text{puan}_m = w\,\hat p^{\,kNN}_m + (1 - w)\,\hat p^{\,tablo}_m
$$

- **Karışım · kNN + kategori:** tablo $\lambda = \infty$.
- **Karışım · kNN + kategori × zorluk:** tablo $\lambda = 30$ sabit; 30'dan
  az destekli hücrede kategori ortalaması.
- $w$, 1; 0,75; 0,5; 0,25 ve 0 arasından, $\lambda$ ile aynı iç katlarla
  seçilir. Eşitlikte daha yüksek $w$ seçilir. $w = 1$ saf kNN'dir.
- Eşitlik kuralı kNN ile aynıdır.
- Kontroller: Kodun kNN ucu, tek başına kNN'nin kayıtlı 17.247 seçimini
  birebir üretir. A kolu da E04-A'nın kayıtlı 51.741 seçimini birebir üretir.

### LiveCodeBench veri kümesi dışı kontrolü (ikincil, önceden belirlendi)

LiveCodeBench'in 1.055 sorgusu topluca test kümesi yapılır. Diğer 14 veri
kümesinin 10.426 sorgusu eğitim kümesidir. A–D, kNN ve iki karışım aynı
kurallarla yeniden öğrenilir. $\lambda$ ve $w$ iç çapraz doğrulamayla seçilir
(kat tohumu 42). Buradaki A, E04-A değil, aynı kuralın bu eğitim kümesindeki
karşılığıdır.

### Değerlendirme

- **Sample-Avg** her bölmede sorgulara eşit ağırlık verir. **Dataset-Avg**
  önce veri kümesi içinde ortalama alır, sonra 15 veri kümesine eşit ağırlık
  verir. Sonuçlar beş bölmenin ortalamasıdır. SS, beş bölme arasındaki
  standart sapmadır (puan).
- Her bölmede 2.000 örneklemli eşleştirilmiş bootstrap ile %95 güven aralığı
  (GA) hesaplanır (tohum 0). Dataset-Avg aralıklarında sorgular her veri
  kümesinin içinde yeniden örneklenir. "GA > 0" ve "GA < 0" sütunları,
  aralığın sıfırı dışarıda bıraktığı bölmeleri listeler.
- **Değişen kararlar:** İki yöntemin farklı model seçtiği kararlar (5 bölme
  × 3 sıra = 51.741 karar üzerinden). Kazanım: yalnız ilk yöntemin modeli
  doğru. Kayıp: yalnız ikinci yöntemin modeli doğru. Kalan değişen
  kararlarda iki model aynı puanı aldı.
- **Tüm sorgular:** E05'te tüm sorgular üzerinde bir sonuç yoktur. Tablolar,
  $\lambda$, kNN ve $w$ eğitim bölmesinden öğrenilir. Eğitim verisi
  kullanmayan bir "tüm sorgular" sonucu bu yöntemler için tanımlı değildir.
  E01 ve E02'deki tüm sorgular değerlendirmesi bu deneye uygulanmaz. E03 ve
  E04'te olduğu gibi yalnız test bölmeleri raporlanır.

### Plandan sapmalar ve kayıt notları

- **Yöntemde sapma yok.** Kollar, sabitler (30 örnek, $\lambda$ adayları,
  beş kat, 32 komşu, $w$ adayları) ve karşılaştırmalar protokoldeki gibidir.
- **Protokolde yazılmayan, kodda sabitlenen ayrıntılar:** TF-IDF ayarları
  ve kNN'nin eşitlik kuralı `e371972`'de; $\lambda$ ve $w$ için eşitlik
  kuralları ile LiveCodeBench aktarımının kat tohumu (42) `acc65cb`'de
  sabitlendi. İki commit de ilgili çalıştırmadan önce yapıldı. A–D'nin
  eşitlik kuralı E03'ün `choose` fonksiyonudur. Bootstrap ayarları (2.000
  örneklem, tohum 0) ortak `shared/metrics.py` dosyasından gelir.
- **Denetim:** Değerlendirme kodu bir denetimden sonra yalnız raporlama ve
  kayıt (provenance) eklemeleriyle değişti; yöntem değişmedi. Git'te
  değerlendirme kodunun tek commit'i vardır (`acc65cb`). İki değerlendirme de
  bu commit'ten sonra çalıştı (`run_info.json`: `commit` = `acc65cb`,
  `dirty` = false).
- **`run.py` sürümü:** Laya çıkarımı, `e371972`'den sonra `run.py`'ye
  eklenen küçük bir değişiklikle çalıştı. Değişiklik yalnız yerel önbellekten
  okunacak checkpoint dosyalarını sınırlar (`allow_patterns`); çıkarımı
  değiştirmez. Değişiklik `acc65cb`'de commit'lendi. `inference_info.json`'daki
  `run.py` özeti (`d95219b1…`) `acc65cb` sürümüyle aynıdır.
- **`dirty` alanının anlamı:** Yalnız Git'in izlediği dosyalardaki
  değişiklikleri sayar ve çalıştırmanın başında okunur. Henüz commit'lenmemiş
  dondurulmuş girdiler (`e05_laya_predictions.csv`, `knn_scores.csv`,
  `inference_info.json`, `knn_summary.json`) `untracked` listesinde ayrıca
  yazılır ve SHA-256 özetleri kaydedilir. Bu dosyalar sonuç commit'inde
  (`44f3ef6`) eklendi. Çalışma ağacındaki dosyalar kaydedilen özetlerle
  aynıdır.
- **Loglar:** `run.py` ve `knn_baseline.py` için ayrı log dosyası yoktur.
  Çalışma bilgileri `inference_info.json` ve `knn_summary.json` içindedir.
  `knn_summary.json` başlangıç zamanı ve kod özeti içermez. `knn_baseline.py`
  `e371972`'den beri değişmedi; özeti `run_info.json`'da kayıtlıdır.
- **Kontrol betiği:** Bu bölümdeki commit zamanları, `run.py` ve
  `knn_baseline.py` özetleri ve çalışma ağacındaki dosyaların kayıtlı
  özetlerle aynı olması `posthoc_analysis.py` ile denetlenir
  ([`results/posthoc_tables.md`](results/posthoc_tables.md), bölüm 2).

## Sonuçlar

### Beş bölmenin ortalaması

| Yöntem | Sample-Avg ± SS | Dataset-Avg ± SS |
|---|---:|---:|
| A · baş, kategori (= E04-A) | %67,69 ± 0,77 | %68,47 ± 0,88 |
| B · baş, kategori × zorluk | %68,11 ± 0,81 | %69,22 ± 0,99 |
| C · baş+son, kategori | %67,65 ± 0,74 | %68,17 ± 0,86 |
| **D · baş+son, kategori × zorluk (ana)** | **%68,25 ± 0,81** | **%69,24 ± 1,01** |
| Best Single (eğitimde en iyi; her bölmede Qwen3-8B) | %66,72 ± 0,87 | %68,01 ± 1,08 |
| kNN · baş | %69,31 ± 0,51 | %70,57 ± 0,99 |
| kNN · baş+son | %69,03 ± 0,42 | %70,33 ± 0,75 |
| Karışım · kNN + kategori | %69,69 ± 0,51 | %70,46 ± 0,79 |
| Karışım · kNN + kategori × zorluk | %69,73 ± 0,41 | %70,48 ± 0,86 |

A'nın her seçimi, her bölme ve seçenek sırasında E04-A'nın kayıtlı
seçimiyle birebir aynıdır. En yüksek Sample-Avg karışım · kNN + kategori ×
zorlukta, en yüksek Dataset-Avg kNN · baştadır.
[Sonuç tabloları](results/tables.md) ·
[İkincil analizler](results/secondary_tables.md)

### Bölme bazında Sample-Avg (%)

| Seed | Eğitim | Test | A | B | C | D | Best Single | kNN · baş | kNN · baş+son | Karışım · kat. | Karışım · kat. × zor. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 42 | 8.031 | 3.450 | 67,73 | 67,55 | 67,57 | 67,70 | 66,23 | 68,67 | 68,87 | 69,19 | 69,32 |
| 999 | 8.031 | 3.450 | 66,71 | 67,05 | 66,70 | 67,34 | 65,71 | 69,10 | 68,81 | 69,06 | 69,15 |
| 2024 | 8.031 | 3.450 | 67,97 | 68,63 | 68,08 | 68,83 | 67,22 | 70,17 | 69,83 | 70,41 | 70,08 |
| 2025 | 8.033 | 3.448 | 67,09 | 67,98 | 67,10 | 67,85 | 66,27 | 69,52 | 69,03 | 70,03 | 70,09 |
| 3407 | 8.032 | 3.449 | 68,94 | 69,36 | 68,79 | 69,54 | 68,16 | 69,09 | 68,63 | 69,74 | 70,01 |

### Birincil karşılaştırma: D − A

| Seed | Δ Sample-Avg (puan) | %95 GA | Δ Dataset-Avg (puan) | %95 GA |
|---|---:|---:|---:|---:|
| 42 | −0,03 | [−0,68; +0,59] | +0,70 | [−0,13; +1,55] |
| 999 | +0,63 | [−0,02; +1,32] | +0,30 | [−0,72; +1,32] |
| 2024 | +0,86 | [+0,24; +1,49] | +1,24 | [+0,14; +2,32] |
| 2025 | +0,75 | [+0,04; +1,44] | +0,78 | [−0,32; +1,90] |
| 3407 | +0,60 | [−0,07; +1,30] | +0,86 | [−0,06; +1,81] |
| **Ortalama** | **+0,56** | 2/5 bölmede > 0 | **+0,78** | 1/5 bölmede > 0 |

### Eşleştirilmiş farklar

| Kıyas | Ne ölçer | Δ Sample-Avg (puan) | GA > 0 | GA < 0 | Değişen karar | Kazanım | Kayıp | Δ Dataset-Avg (puan) | Dataset-Avg GA > 0 |
|---|---|---:|---|---|---:|---:|---:|---:|---|
| D − A | ana karşılaştırma | +0,56 | 2024, 2025 | — | 16.835 | 1.933 | 1.642 | +0,78 | 2024 |
| B − A | zorluk sorusu, baş | +0,43 | 2024, 2025 | — | 14.188 | 1.646 | 1.426 | +0,76 | 3407 |
| D − C | zorluk sorusu, baş+son | +0,60 | 999, 2024, 2025, 3407 | — | 14.676 | 1.802 | 1.489 | +1,07 | 999, 2024, 2025, 3407 |
| C − A | görünüm, yalnız kategori | −0,04 | — | — | 6.874 | 632 | 654 | −0,29 | — |
| D − B | görünüm, kategori × zorluk | +0,14 | — | — | 12.416 | 1.263 | 1.192 | +0,02 | — |
| D − Best Single | | +1,53 | 42, 999, 2024, 2025, 3407 | — | 24.736 | 2.866 | 2.073 | +1,23 | 2025 |
| D − kNN · baş | | −1,06 | — | 999, 2024, 2025 | 38.108 | 3.815 | 4.363 | −1,33 | — |
| D − kNN · baş+son | | −0,78 | — | 999 | 38.281 | 3.896 | 4.300 | −1,09 | — |

Dataset-Avg aralıklarının hiçbiri sıfırın altında kalmadı. kNN · baş − A
farkı +1,62 puandır; aralığı 999, 2024 ve 2025'te sıfırın üstündedir
([`knn_summary.json`](results/knn_summary.json); beş bölmenin ortalaması
[`posthoc_tables.md`](results/posthoc_tables.md)'de).

### Kategori ortalamasına verilen ağırlık ($\lambda$)

| Seed | Baş | Baş+son |
|---|---:|---:|
| 42 | 30 | 30 |
| 999 | 30 | 30 |
| 2024 | 100 | 100 |
| 2025 | 100 | 0 |
| 3407 | 100 | 100 |

Hiçbir bölmede yalnız kategori ($\lambda = \infty$) seçilmedi. Bu yüzden B ve
D her bölmede A ve C'den farklı kararlar verdi. İç doğrulama değerleri
birbirine çok yakındır; örneğin seed 42, baş görünümünde $\lambda = 30$
%68,920, $\lambda = 0$ %68,912 aldı.
[Bütün iç doğrulama değerleri](results/tables.md)

### Zorluk düzeyine göre

Beş bölmenin test kararları ve üç sıra toplanmıştır. "Ort. aday başarısı",
20 modelin o sorgulardaki ortalama doğruluğudur. "Kategori" A veya C'nin,
"Kategori × zorluk" B veya D'nin başarısıdır.

| Görünüm | Laya'nın zorluk etiketi | Karar | Pay | Ort. aday başarısı | Kategori | Kategori × zorluk | Δ (puan) |
|---|---|---:|---:|---:|---:|---:|---:|
| Baş | kolay | 9.379 | %18,13 | %48,68 | %59,70 | %61,88 | +2,19 |
| Baş | orta | 16.280 | %31,46 | %53,35 | %68,97 | %69,03 | +0,06 |
| Baş | zor | 26.082 | %50,41 | %46,59 | %69,76 | %69,78 | +0,02 |
| Baş+son | kolay | 9.745 | %18,83 | %48,93 | %60,07 | %62,38 | +2,31 |
| Baş+son | orta | 16.886 | %32,64 | %51,41 | %68,13 | %68,28 | +0,15 |
| Baş+son | zor | 25.110 | %48,53 | %47,61 | %70,26 | %70,51 | +0,25 |

### Seçilen modeller

Her kolda 51.741 karar sayıldı. Tablo en az bir kolda seçilen modelleri
gösterir.

| Model | A | B | C | D |
|---|---:|---:|---:|---:|
| Qwen3-8B | %45,92 | %48,43 | %48,88 | %52,19 |
| DeepSeek-R1-0528-Qwen3-8B | %13,83 | %17,27 | %13,42 | %16,37 |
| GLM-Z1-9B-0414 | %19,01 | %9,16 | %21,13 | %11,88 |
| glm-4-9b-chat | %15,34 | %8,30 | %14,59 | %7,47 |
| Qwen2.5-Coder-7B-Instruct | %0,00 | %5,38 | %0,00 | %5,24 |
| cogito-v1-preview-llama-8B | %0,00 | %5,25 | %0,00 | %3,71 |
| NVIDIA-Nemotron-Nano-9B-v2 | %4,81 | %5,47 | %0,86 | %2,25 |
| gemma-2-9b-it | %1,09 | %0,74 | %1,12 | %0,56 |
| MiniCPM4.1-8B | %0,00 | %0,00 | %0,00 | %0,18 |
| Fin-R1 | %0,00 | %0,00 | %0,00 | %0,09 |
| Intern-S1-mini | %0,00 | %0,00 | %0,00 | %0,06 |

Zorluk sorusu Qwen2.5-Coder ve cogito'yu seçime ekledi. GLM-Z1-9B-0414 ve
glm-4-9b-chat'in payı yaklaşık yarıya indi.

### İkincil analiz: kNN + tablo karışımları

| Kıyas | Δ Sample-Avg (puan) | Δ Dataset-Avg (puan) | GA > 0 | GA < 0 |
|---|---:|---:|---|---|
| Karışım · kat. × zor. − Karışım · kat. | +0,04 | +0,02 | — | — |
| Karışım · kat. − kNN · baş+son | +0,65 | +0,12 | 2025, 3407 | — |
| Karışım · kat. × zor. − kNN · baş+son | +0,70 | +0,14 | 2025, 3407 | — |
| Karışım · kat. − A | +2,00 | +1,99 | 42, 999, 2024, 2025 | — |
| Karışım · kat. × zor. − A | +2,04 | +2,01 | 42, 999, 2024, 2025 | — |
| kNN · baş+son − A | +1,34 | +1,87 | 999, 2024, 2025 | — |

Bu tabloda GA sütunları Sample-Avg farkı içindir. Dataset-Avg farkı yalnız
ortalama olarak verilir.

| Seed | $w$ · kategori karışımı | $w$ · kategori × zorluk karışımı |
|---|---:|---:|
| 42 | 0,75 | 0,5 |
| 999 | 0,75 | 0,5 |
| 2024 | 0,75 | 0,5 |
| 2025 | 0,75 | 0,75 |
| 3407 | 0,75 | 0,5 |

İç doğrulama hiçbir bölmede saf kNN'yi ($w = 1$) ya da saf tabloyu ($w = 0$)
seçmedi. Karışımın kNN ucu tek başına kNN'nin, A kolu da E04-A'nın kayıtlı
seçimlerini birebir üretti.

### İkincil analiz: LiveCodeBench aktarımı

Eğitim 14 veri kümesinin 10.426 sorgusu, test LiveCodeBench'in 1.055
sorgusudur. Tek veri kümesi olduğu için Dataset-Avg, Sample-Avg'ye eşittir.

| Yöntem | Sample-Avg | Δ A (puan) [%95 GA] | Δ kNN (puan) [%95 GA] |
|---|---:|---:|---:|
| kNN · baş+son | %31,28 | −18,74 [−21,58; −15,86] | — |
| Karışım · kNN + kategori | %32,45 | −17,57 [−20,22; −14,82] | +1,17 [−0,38; +2,75] |
| Karışım · kNN + kategori × zorluk | %38,42 | −11,60 [−13,65; −9,48] | +7,14 [+4,80; +9,51] |
| A · baş, kategori | %50,02 | — | +18,74 [+15,86; +21,58] |
| B · baş, kategori × zorluk | %50,02 | 0,00 [0,00; 0,00] | +18,74 [+15,86; +21,58] |
| C · baş+son, kategori | %37,03 | −12,99 [−15,04; −10,87] | +5,75 [+3,00; +8,50] |
| D · baş+son, kategori × zorluk | %37,03 | −12,99 [−15,04; −10,87] | +5,75 [+3,00; +8,50] |
| Best Single (eğitimde en iyi; Qwen3-8B) | %67,68 | +17,66 [+15,20; +19,94] | +36,40 [+33,18; +39,53] |

- İç doğrulama iki görünümde de yalnız kategoriyi ($\lambda = \infty$) seçti.
  Bu yüzden B = A ve D = C.
- Seçilen kNN ağırlıkları: kategori karışımında $w = 0,75$, kategori ×
  zorluk karışımında $w = 0,25$.
- Karışım · kat. × zor. − Karışım · kat. = +5,97 puan [+3,92; +7,90].

## Ek analizler (18 Kasım 2026, `posthoc_analysis.py`)

Bu bölümdeki sayılar `evaluate.py` ve `evaluate_secondary.py`'nin
çıktılarında hazır bulunmaz. Önce README yazılırken hesaplandı. Sonra
hepsi [`posthoc_analysis.py`](posthoc_analysis.py) betiğine taşındı ve
betikle yeniden üretildi.

- Betik yalnız kayıtlı dosyaları okur: E05'in artefakt ve sonuç dosyaları,
  E01'in puan matrisi, E03'ün anahtar, bölme ve özet dosyaları, Git
  geçmişi. Yeni Laya veya model çalıştırması yapılmadı. Orijinal sonuçlar
  değiştirilmedi.
- Çıktılar: [`results/posthoc_tables.md`](results/posthoc_tables.md)
  (Türkçe tablolar, bu README'nin bölüm sırasıyla),
  [`results/posthoc_summary.json`](results/posthoc_summary.json) (ham
  değerler ve girdi dosyalarının SHA-256 özetleri),
  [`logs/posthoc_analysis.log`](logs/posthoc_analysis.log).
- README'nin başka bölümlerindeki türetilmiş sayılar da bu dosyalardadır:
  kesilen sorgu oranı, kayıt kontrolleri, kNN · baş − A ortalaması, süre
  toplamları ve satır sonu kontrolü.
- Betikle karşılaştırmada tek sayı farklı çıktı: 423 tokendan uzun sorgu
  oranı %34,87 değil %34,88'dir (4.004 / 11.481 = %34,875). README'de
  düzeltildi. Betiğin ürettiği diğer bütün sayılar README ile aynıdır.
  Literatür sayıları (Bulgu 9) ve planlama incelemesiyle karşılaştırma
  (Ek analiz F) betiğin kapsamı dışındadır.

### A. Zorluk cevabının seçenek sırasına duyarlılığı

Kaynak: `artifacts/e05_laya_predictions.csv`, 11.481 sorgunun tamamı.

| Görünüm | Sıra (seçenek dizilimi) | kolay | orta | zor |
|---|---|---:|---:|---:|
| Baş | 0 (easy, medium, hard) | %14,96 | %43,75 | %41,29 |
| Baş | 1 (medium, hard, easy) | %21,92 | %6,76 | %71,32 |
| Baş | 2 (hard, easy, medium) | %17,49 | %44,09 | %38,42 |
| Baş+son | 0 | %16,12 | %44,95 | %38,93 |
| Baş+son | 1 | %22,70 | %6,12 | %71,18 |
| Baş+son | 2 | %17,93 | %47,30 | %34,77 |

Üç sıranın da aynı zorluk etiketini verdiği sorgu oranı baş görünümünde
%47,94, baş+son görünümünde %44,26'dır. Kategori cevabı ise iki görünüm
arasında daha kararlıdır: baş ile baş+son'un kategori etiketi sıra 0, 1 ve
2'de sorguların sırasıyla %7,46, %6,94 ve %5,01'inde farklıdır.

### B. Düşük destekli hücreler

Kaynak: `results/learned_cells.csv`, `artifacts/test_routes.csv.gz`,
`artifacts/e05_laya_predictions.csv`. Her bölme, görünüm ve sırada 24 hücre
(8 kategori × 3 zorluk) vardır; beş bölmede 120 hücre.

| | Sıra 0 | Sıra 1 | Sıra 2 |
|---|---:|---:|---:|
| Baş: 30'dan az eğitim örneği olan hücre (120 hücrede) | 30 | 40 | 30 |
| Baş+son: 30'dan az eğitim örneği olan hücre (120 hücrede) | 30 | 41 | 30 |
| Baş: bu hücrelere düşen test kararı | %0,41 | %1,18 | %0,31 |
| Baş+son: bu hücrelere düşen test kararı | %0,17 | %1,03 | %0,28 |

Bu hücreler kategori ortalamasını kullanır. `general` kategorisinin 90
hücresinin (2 görünüm × 3 sıra × 5 bölme × 3 zorluk) 85'i 30'un altında
kaldı. `general` etiketi bütün sorgularda sıraya göre baş görünümünde 48,
87 ve 24; baş+son görünümünde 13, 35 ve 15 kez verildi.

### C. "Kolay" etiketi hangi sorgulara gidiyor?

Kaynak: `artifacts/e05_laya_predictions.csv`, `results/learned_cells.csv`,
`artifacts/test_routes.csv.gz`, `results/per_difficulty.csv`.

- Baş+son, sıra 0: "kolay" etiketli 1.851 sorgunun 614'ü mbpp, 392'si meld,
  257'si emorynlp'den gelir. `code` × kolay hücresindeki 516 sorgunun 445'i
  mbpp, 37'si humaneval, 30'u livecodebench'tir.
- `code` × kolay hücresi, 5 bölme × 3 sıra = 15 tablonun 15'inde, iki
  görünümde de Qwen2.5-Coder-7B-Instruct'ı seçti.
- D, mbpp kararlarının %38,77'sinde ve humaneval kararlarının %23,60'ında
  Qwen2.5-Coder'ı seçti. cogito, D'de meld kararlarının %24,68'inde ve
  emorynlp kararlarının %17,37'sinde seçildi.
- Altı görünüm–sıra birleşiminin hepsinde "kolay" etiketlerin çoğu mbpp,
  meld ve emorynlp'den gelir (%58,02–81,61).

Sıra bazında ortalama aday başarısı ve "kolay" etiketli kararlardaki
kazanç (kategori × zorluk − kategori):

| Görünüm | Sıra | Ort. aday başarısı: kolay / orta / zor | Kolay kararlarda Δ (puan) |
|---|---:|---|---:|
| Baş | 0 | %47,27 / %53,23 / %45,42 | +3,85 |
| Baş | 1 | %47,89 / %63,15 / %48,18 | +1,89 |
| Baş | 2 | %50,88 / %52,02 / %44,90 | +1,13 |
| Baş+son | 0 | %46,96 / %50,97 / %47,83 | +4,09 |
| Baş+son | 1 | %49,20 / %62,87 / %47,93 | +1,70 |
| Baş+son | 2 | %50,33 / %50,40 / %46,70 | +1,50 |

Altı görünüm–sıra birleşiminin hepsinde "kolay" etiketli sorgularda
ortalama aday başarısı "orta" etiketlilerden düşüktür. "Kolay" kararlardaki
kazanç ise hepsinde pozitiftir.

### D. Veri kümesi bazında Sample-Avg (5 bölmenin ortalaması, %)

Kaynak: `results/per_dataset.csv` ve karışım için
`artifacts/hybrid_scores.csv.gz`. Satırların ortalaması `summary.json` ve
`secondary_summary.json`'daki Dataset-Avg değerlerini verir (A %68,47, D
%69,24, karışım %70,48). Betik bunu kNN · baş ve Best Single için de
denetler.

| Veri kümesi | Test sorgusu (ort.) | A | D | D − A | kNN · baş | Karışım · kat. × zor. | Best Single |
|---|---:|---:|---:|---:|---:|---:|---:|
| aime | 18 | 65,56 | 65,56 | 0,00 | 70,00 | 66,30 | 73,33 |
| bbh | 324 | 83,77 | 85,35 | +1,58 | 91,05 | 90,95 | 83,83 |
| emorynlp | 209,2 | 38,05 | 39,64 | +1,59 | 36,81 | 39,20 | 39,58 |
| finqa | 344,4 | 74,51 | 74,04 | −0,47 | 71,37 | 73,13 | 74,51 |
| gpqa | 60 | 54,78 | 56,44 | +1,67 | 55,67 | 55,89 | 54,00 |
| humaneval | 50 | 60,00 | 64,13 | +4,13 | 74,00 | 66,67 | 58,40 |
| kandk | 211 | 75,36 | 75,36 | 0,00 | 75,73 | 77,95 | 75,36 |
| korbench | 375,8 | 55,51 | 56,50 | +0,99 | 61,31 | 60,88 | 54,28 |
| livecodebench | 317 | 64,29 | 64,56 | +0,27 | 66,31 | 64,54 | 67,57 |
| math500 | 150 | 95,07 | 94,67 | −0,40 | 91,47 | 93,69 | 93,47 |
| mathbench | 45 | 94,81 | 94,96 | +0,15 | 93,33 | 94,81 | 92,89 |
| mbpp | 293 | 60,46 | 63,69 | +3,23 | 71,88 | 70,22 | 53,92 |
| medqa | 382 | 80,02 | 79,74 | −0,28 | 77,75 | 79,44 | 77,80 |
| meld | 370 | 55,28 | 54,47 | −0,81 | 53,08 | 53,17 | 53,51 |
| mmlupro | 300 | 69,53 | 69,53 | 0,00 | 68,80 | 70,31 | 67,73 |

### E. LiveCodeBench aktarımında etiketler ve seçilen modeller

Kaynak: `artifacts/transfer_scores.csv.gz`, `artifacts/e05_laya_predictions.csv`.

1.055 LiveCodeBench sorgusundan `code` etiketi alanlar:

| Görünüm | Sıra 0 | Sıra 1 | Sıra 2 |
|---|---:|---:|---:|
| Baş | 439 | 400 | 557 |
| Baş+son | 737 | 835 | 890 |

- Diğer 14 veri kümesinde `code` etiketli sorgular çoğunlukla mbpp ve
  humaneval'dır (örneğin baş+son, sıra 0: 920 sorgunun 728'i mbpp, 133'ü
  humaneval).
- Aktarımda bütün tablo kolları, her sırada ve iki görünümde, `code`
  etiketli sorguları Qwen2.5-Coder'a, `logic` etiketlileri Qwen3-8B'ye,
  `math` etiketlileri GLM-Z1-9B-0414'e gönderdi. Baş+son görünümünde
  `math` etiketi yalnız sıra 0'da verildi. Diğer etiketler (`emotion`,
  `general`, `finance`) yalnız birer sırada görüldü.
- Qwen2.5-Coder'ın karar payı: A ve B'de %44,11, C ve D'de %77,79, kNN'de
  %41,61, kategori karışımında %49,54, kategori × zorluk karışımında %57,73.
  Best Single her sorguda Qwen3-8B'dir.
- C'nin üç sırada da Qwen2.5-Coder'a gönderdiği 707 sorguda Qwen2.5-Coder
  %24,75, Qwen3-8B %64,78 doğru cevap verdi.

### F. Eğitim sorgularında doğru model sayısı

Kaynak: `../01_strict_zero_shot/artifacts/per_query.csv` (20 modelin 0/1
puanları) ve E03'ün bölme anahtarları. Bu matrisin SHA-256 özeti, E05'in
`score_matrix_sha256` değeriyle aynıdır. Betik bunu denetler; özet farklı
olursa durur.

| Seed | Eğitim sorgusu | Birden fazla model doğru | Tek model doğru | Hiçbir model doğru değil |
|---|---:|---:|---:|---:|
| 42 | 8.031 | 6.985 | 307 | 739 |
| 999 | 8.031 | 6.965 | 306 | 760 |
| 2024 | 8.031 | 6.938 | 303 | 790 |
| 2025 | 8.033 | 6.987 | 296 | 750 |
| 3407 | 8.032 | 6.949 | 317 | 766 |

Seed 42 sayıları, E05 öncesi planlama incelemesindeki değerlerle aynıdır.

### G. Ortalamalar arası farklar (eşleştirilmiş test yapılmadı)

Kaynak: `summary.json`, `secondary_summary.json`, `knn_summary.json` ve
E03 tavanları için `../03_benchmark_informed/results/summary.json`.

- Karışım · kat. × zor. − kNN · baş: Sample-Avg +0,42, Dataset-Avg −0,09
  puan.
- kNN · baş+son − kNN · baş: −0,28 puan Sample-Avg. `knn_summary.json`'daki
  bölme bazında aralıkların hiçbiri sıfırı dışarıda bırakmadı.
- Sample-Avg'de kNN · baş, E03'teki "tür kusursuz bilinseydi" tavanından
  (%67,94) 1,37 puan yüksek. Karışım · kat. × zor., E03'teki "veri kümesi
  kusursuz bilinseydi" tavanının (%70,34) 0,61 puan, Dataset Oracle'ın
  (%71,30) 1,57 puan altında.

## Bulgular

1. **Birincil sonuç küçük ve tutarlı değil.** D, A'dan +0,56 puan yüksek
   (%68,25'e karşı %67,69). Güven aralığı yalnız 2024 ve 2025'te sıfırın
   üstünde; seed 42'de fark −0,03 puan. Hiçbir bölmede D, A'dan anlamlı
   biçimde kötü değil. 16.835 değişen kararın 1.933'ünde yalnız D'nin
   modeli, 1.642'sinde yalnız A'nın modeli doğru cevap verdi. Önceden
   belirlenen ölçüte göre D'nin A'dan iyi olduğu güvenle söylenemez; farkın
   yönü olumludur.

2. **Zorluk sorusu aynı metinle küçük ama daha tutarlı bir katkı veriyor.**
   D − C = +0,60 puan, beş bölmenin dördünde anlamlı. Dataset-Avg'de fark
   +1,07 puan, yine dört bölmede anlamlı. Baş görünümünde B − A = +0,43 puan,
   iki bölmede anlamlı. İç doğrulama hiçbir bölmede yalnız kategoriyi
   seçmedi.

3. **Baş+son görünümü tek başına yardımcı olmadı.** C − A = −0,04 ve
   D − B = +0,14 puan; ikisi de hiçbir bölmede anlamlı değil. Baş+son
   görünümü 9.411 yerine 11.467 ayrı girdi üretti. Ama Laya'nın kategori
   cevabı sorguların yalnız %5,01–7,46'sında değişti (Ek analiz A). kNN'de de
   baş+son, baştan 0,28 puan düşük kaldı.

4. **Kazanç, Laya'nın "kolay" dediği sorgularda toplanıyor.** Kolay etiketli
   kararlarda kategori × zorluk tablosu kategori tablosundan +2,19 (baş) ve
   +2,31 puan (baş+son) yüksek. Orta ve zor etiketlerde fark +0,02 ile +0,25
   puan arasında. Kolay etiketlerin çoğu mbpp ve duygu veri kümelerinden
   (meld, emorynlp) geliyor. `code` × kolay hücresi her tabloda
   Qwen2.5-Coder'ı seçti. D − A farkı en çok humaneval (+4,13) ve mbpp'de
   (+3,23 puan) (Ek analiz C ve D). E03'te beklenen "kolay kod →
   Qwen2.5-Coder" ayrımı kısmen yakalandı. Zorluk sorusu seçimleri esas
   olarak Qwen3-8B, DeepSeek-R1-0528-Qwen3-8B, GLM-Z1-9B-0414,
   glm-4-9b-chat, Qwen2.5-Coder ve cogito arasında kaydırdı.

5. **Laya'nın "kolay" etiketi, modeller için daha kolay sorguları
   göstermiyor.** Kolay etiketli sorgularda 20 modelin ortalama başarısı
   %48,68, orta etiketlilerde %53,35, zor etiketlilerde %46,59 (baş).
   Baş+son'da sırasıyla %48,93, %51,41 ve %47,61. Altı görünüm–sıra
   birleşiminin hepsinde "kolay" sorguların ortalama başarısı "orta"
   sorgulardan düşük (Ek analiz C). Yani zorluk etiketi bu 20 model için
   kalibre bir zorluk ölçüsü değil. Kazanç, etiketin kategorileri alt
   gruplara (örneğin mbpp türü kısa kod soruları) bölmesinden geliyor
   olabilir. Bu bir yorumdur; ayrıca test edilmedi.

6. **Sözcük benzerliği (kNN) bütün Laya tablo kollarından iyi.** kNN · baş
   %69,31 Sample-Avg ve %70,57 Dataset-Avg aldı. Bu, E05'teki en yüksek
   Dataset-Avg değeridir. D − kNN · baş = −1,06 puan; aralık üç bölmede
   (999, 2024, 2025) sıfırın altında. kNN · baş − A = +1,62 puan; aralık üç
   bölmede sıfırın üstünde. kNN · baş, E03'teki "tür kusursuz bilinseydi"
   tavanını da 1,37 puan aşıyor. 8 kategori × 3 zorluk düzeyi, sözcük
   benzerliğinin yakaladığı ayrımları yakalayamıyor.

7. **En yüksek Sample-Avg: kNN + kategori × zorluk karışımı.** Karışım
   %69,73 Sample-Avg ve %70,48 Dataset-Avg aldı. E04-A'ya göre +2,04 puan,
   dört bölmede anlamlı (42, 999, 2024, 2025). Aynı görünümdeki kNN'ye göre
   +0,70 puan, iki bölmede anlamlı (2025, 3407). kNN · baş'a göre ortalama
   fark Sample-Avg'de +0,42, Dataset-Avg'de −0,09 puan (eşleştirilmiş test
   yapılmadı). İç doğrulama karışımlarda tabloya gerçek ağırlık verdi
   ($w$ = 0,5 veya 0,75). Buna karşılık iki karışımın farkı yalnız +0,04 puan
   ve hiçbir bölmede anlamlı değil. Sonuç: Laya'nın tablo sinyali sözcük
   benzerliğini tamamlıyor. Zorluk bilgisinin ek değeri ise kNN eklenince
   büyük ölçüde kayboluyor.

8. **Öğrenilen yönlendiriciler yeni bir veri kümesi ailesine aktarılmıyor.**
   LiveCodeBench ayrılınca Best Single (Qwen3-8B) %67,68 aldı. A ve B %50,02,
   C ve D %37,03, kNN %31,28, karışımlar %32,45 ve %38,42 aldı. Ek analiz E
   nedeni gösteriyor. Diğer veri kümelerinde `code` satırı çoğunlukla mbpp
   ve humaneval'dan öğreniliyor ve Qwen2.5-Coder'ı seçiyor. Tablo kolları
   `code` etiketli LiveCodeBench sorgularını bu modele gönderdi. Baş+son
   görünümü daha çok sorguyu `code` olarak etiketledi (sıra 0'da 439 yerine
   737). C'nin üç sırada da Qwen2.5-Coder'a gönderdiği 707 sorguda
   Qwen2.5-Coder %24,75, Qwen3-8B %64,78 doğru cevap verdi. kNN de sorguların
   %41,61'ini Qwen2.5-Coder'a gönderdi. Benchmark'tan öğrenilen bir
   yönlendirici, görmediği bir veri kümesi ailesinde Best Single'dan çok
   kötü olabilir. Dağılım dışı sorgular için Best Single'a geri dönüş
   gerekir. Bu sonuç tek veri kümesine dayanır; genel aktarım kanıtı
   değildir.

9. **Literatür bağlamı.** LLMRouterBench makalesinin Table 13'ünde
   yayımlanan Dataset-Avg değerleri şunlardır: RouterDC %61,33, GraphRouter
   %70,29, EmbedLLM %71,24, MODEL-SAT %71,88, Avengers %71,94. Bu sayılar bu
   repoda yeniden üretilmedi; planlama incelemesinden alındı. E05
   karışımının Dataset-Avg değeri %70,48, kNN · baş'ınki %70,57. İkisi de
   GraphRouter ile EmbedLLM arasında kalıyor. Bu karşılaştırma ancak aynı
   bölmeler, aynı 20 aday model ve aynı metrik kullanıldıysa geçerlidir. Bu
   koşullar bu deneyde doğrulanmadı.

   **Güncelleme (24 Kasım 2026):** Koşullar birincil kaynaktan denetlendi;
   bkz. [`notes/LLMROUTERBENCH_KARSILASTIRILABILIRLIK.md`](../../notes/LLMROUTERBENCH_KARSILASTIRILABILIRLIK.md).
   Değerler makalenin **Table 11**'indedir (arXiv:2601.07206v1, PDF s. 18);
   "Table 13" adı yanlıştır, değerler doğrudur. Aday havuzu, veri kümeleri,
   bölme fonksiyonu, %70/%30 oranı, beş seed ve metrik (AvgAcc = Dataset-Avg)
   aynıdır. Yönlendiriciler yeniden çalıştırılmadı, makalede aralık yoktur ve
   RouterDC, EmbedLLM, GraphRouter ile MODEL-SAT'ın değerleri test kümesindeki
   en yüksek skordur; anlamlılık iddiası yapılmaz.

## Hız ve kaynak kullanımı

Laya çıkarımı NVIDIA GeForce RTX 4070 Laptop GPU üzerinde, torch
2.14.0+cu130 ve laya 0.3.20 ile yapıldı (batch 8, fast path).

| Aşama | Ayrı girdi | Sıra 0 | Sıra 1 | Sıra 2 |
|---|---:|---:|---:|---:|
| Kategori sorusu (yalnız değişen baş+son girdileri) | 3.993 | 59,31 sn | 61,77 sn | 61,23 sn |
| Zorluk sorusu (iki görünüm) | 13.404 | 161,07 sn | 166,69 sn | 167,63 sn |

Altı geçişin toplamı 677,69 saniyedir (yaklaşık 11,3 dakika). Veri yükleme
ve kontroller dahil bütün çalışma 11 dakika 52 saniye sürdü (16:51:33–17:03:25
UTC). Toplamlar `posthoc_analysis.py` ile `inference_info.json`'dan
hesaplanır.

Sorgu başına süre (sıra 0, rastgele 256 sorgu, ısınmış, batch 8, GPU
senkronizasyonu dahil):

| Soru | Baş | Baş+son |
|---|---:|---:|
| Kategori | 15,81 ms | 12,37 ms |
| Zorluk | 11,51 ms | 11,65 ms |

- Gerçek kullanımda tek seçenek sırası yeterlidir. A tek soru sorar (bu
  ölçümde 15,81 ms). D iki soru sorar: 12,37 + 11,65 ≈ 24,01 ms. Zorluk
  sorusu sorgu başına 11,51–11,65 ms ekler.
- Ölçüm tek bir 256 sorguluk örnekten gelir. Kategori sorusunun iki
  görünümü arasındaki fark ölçüm gürültüsü olabilir. E03'te kategori sorusu
  için sıra başına 13,22–13,89 ms ölçülmüştü.
- GPU belleği bu çalıştırmada kaydedilmedi.
- CPU aşamaları: `evaluate.py` 18,1 sn, `evaluate_secondary.py` 103,1 sn
  sürdü. `knn_baseline.py`'nin süresi ve betiklerin RAM kullanımı
  kaydedilmedi. Tablo kararı bir tablo okumasıdır. kNN kararı, sorgunun
  TF-IDF vektörü ile eğitim kümesi arasında seyrek bir çarpım gerektirir; bu
  maliyet ölçülmedi.
- Ortam: Python 3.12.10, numpy 2.5.3, pandas 2.2.3, scikit-learn 1.9.1,
  tokenizers 0.23.2.

## Sınırlılıklar

- **Bölmeler örtüşür.** Aynı sorgu birden çok bölmenin test kümesinde yer
  alabilir. Güven aralıkları her bölme için ayrıdır. Beş bölme bağımsız beş
  tekrar sayılmamalıdır.
- **Zorluk cevabı seçenek sırasına çok duyarlı (ek analiz).** Sıra 1'de
  sorguların yaklaşık %71'i "zor", yalnız %6–7'si "orta" etiketi aldı. Sıra 0
  ve 2'de "zor" payı %34,77–41,29 arasında. Üç sıranın aynı etiketi verdiği
  sorgu oranı yalnız %47,94 (baş) ve %44,26 (baş+son). Sıra 1'de daha çok
  hücre 30'un altında kalıp kategori ortalamasına döndü (120 hücrede 40–41,
  diğer sıralarda 30). Bu hücrelere düşen test kararları azdır (sıra 1'de
  %1,03–1,18). Gerçek kullanımda tek sıra sorulursa sonuç seçilen sıraya
  bağlı olabilir.
- **Zorluk etiketi gerçek başarıya göre kalibre değil.** Laya'nın "kolay"
  dediği sorgular 20 model için daha kolay değil (Bulgu 5). Etiket, Laya'nın
  metne bakarak verdiği yargıdır.
- **`general` kategorisi çok küçük.** Bu kategorinin hücrelerinin çoğu
  30'un altında kaldı ve kategori ortalamasına döndü (Ek analiz B).
- **LiveCodeBench aktarımı tek veri kümesidir.** Genel aktarım kanıtı
  değildir.
- **Literatür sayıları yeniden üretilmedi.** Bulgu 9'daki değerler
  makaleden alınmıştır. *Güncelleme (24 Kasım 2026):* karşılaştırma
  koşulları denetlendi, tablo numarası Table 11'dir; bkz. Bulgu 9'daki not.
- **SHA-256 özetleri Windows çalışma ağacındaki baytlardır.** Repo
  `core.autocrlf=true` ile çalışıyor. `run_info.json`'daki 17 özetin 9'u
  çalışma ağacında CRLF satır sonlu olan dosyalara aittir (ör.
  `shared/benchmark.py`, yapılandırma dosyası, E03 artefaktları,
  `inference_info.json`). Bu özetler Git'teki LF içerikle eşleşmez; temiz bir
  Linux klonunda farklı çıkar. E05'in `.py` dosyaları ve LF yazılan CSV'ler
  bundan etkilenmez. `posthoc_analysis.py` her özeti çalışma ağacındaki
  dosyayla ve `44f3ef6`'daki Git içeriğiyle karşılaştırır. CRLF satır
  sonları LF'ye çevrilince 17 dosyanın hepsi Git içeriğiyle aynı olur.
- **Çevrimdışı değerlendirme.** Yönlendirme kalitesi benchmark puanlarına
  dayanır. Puanlar üç seçenek sırasının ortalamasıdır; gerçek kullanımda tek
  sıra sorulur.
- **Kategoriler E02a'dan devralındı.** Kategoriler benchmark'taki alanlar
  bilinerek seçilmişti (E02'deki tasarım sızıntısı riski geçerli).
- **Ek analizler önceden belirlenmedi.** Sonuçlar görüldükten sonra
  yapıldılar; keşif amaçlıdırlar. Hepsi `posthoc_analysis.py` ile kayıtlı
  dosyalardan yeniden üretilir.

## Dosyalar

- `README.md`: bu rapor. "Deney öncesinde belirlenen protokol" bölümü
  `b646624`'te kaydedildi.
- [`input_design.py`](input_design.py): 423 token bütçesi, baş ve baş+son
  görünümleri, zorluk sorusu ve döngüsel seçenek sıraları.
- [`bench_inputs.py`](bench_inputs.py): E03'ün sorgu kümesini, prompt
  metinlerini, 20 modelin puanlarını ve resmî test anahtarlarını yükler.
- [`run.py`](run.py): Laya çıkarımı (GPU). E03 kategori kontrolü, süre
  ölçümü ve `.cache/` ara sonuçları.
- [`knn_baseline.py`](knn_baseline.py): iki görünümde TF-IDF kNN taban
  çizgisi.
- [`routing.py`](routing.py): kategori × zorluk tablosu, kategoriye çekme,
  30 örnek kuralı, gruplu iç çapraz doğrulama ve $\lambda$ seçimi.
- [`evaluate.py`](evaluate.py): A–D, Best Single ve kNN karşılaştırmaları,
  E04-A yeniden üretim kontrolü, tablolar ve çalışma bilgisi.
- [`evaluate_secondary.py`](evaluate_secondary.py): kNN + tablo karışımları
  ve LiveCodeBench aktarımı.
- [`test_routing.py`](test_routing.py): eğitim/test sınırı, eşitlik
  kuralları, 30 örnek kuralı ve $w$ seçimi için 10 birim testi.
- [`posthoc_analysis.py`](posthoc_analysis.py): "Ek analizler" bölümü ve
  README'deki diğer türetilmiş sayılar. Yalnız kayıtlı dosyaları okur.
- `artifacts/e05_laya_predictions.csv`: her sorgu için 2 görünüm × 3 sıra
  kategori ve zorluk etiketi.
- `artifacts/knn_scores.csv`: her bölmenin test sorguları için kNN · baş ve
  kNN · baş+son'un seçtiği model ve puanı.
- `artifacts/test_routes.csv.gz`: her bölme, sıra ve test sorgusu için
  A–D'nin seçtiği model ve puanı.
- `artifacts/hybrid_scores.csv.gz`: resmî bölmelerde karışımlar, kNN ·
  baş+son, A, C ve Best Single için sorgu puanları ve seçilen modeller.
- `artifacts/transfer_scores.csv.gz`: LiveCodeBench aktarımında bütün
  yöntemlerin sorgu puanları ve seçilen modelleri.
- [`results/inference_info.json`](results/inference_info.json): checkpoint,
  sürümler, girdi özetleri, görünüm sayıları, süreler, E03 kontrolü ve soru
  tanımları.
- [`results/knn_summary.json`](results/knn_summary.json): kNN ayarları ve
  bölme bazında sonuçlar.
- [`results/summary.json`](results/summary.json): ana metrikler,
  karşılaştırmalar, zorluk düzeyleri, model dağılımı, bölme bazında sonuçlar
  ve protokol.
- [`results/tables.md`](results/tables.md): `evaluate.py`'nin tabloları.
- [`results/run_info.json`](results/run_info.json): `evaluate.py`'nin
  ortamı, Git durumu, SHA-256 özetleri ve süresi.
- [`results/learned_cells.csv`](results/learned_cells.csv): her bölme,
  görünüm, sıra, kategori ve zorluk hücresi için eğitim desteği, seçilen
  $\lambda$ ve seçilen modeller.
- [`results/per_dataset.csv`](results/per_dataset.csv): bölme ve veri kümesi
  bazında yöntem başarıları.
- [`results/per_difficulty.csv`](results/per_difficulty.csv): bölme, sıra,
  görünüm ve zorluk bazında karar ve doğru cevap sayıları.
- [`results/secondary_summary.json`](results/secondary_summary.json),
  [`results/secondary_tables.md`](results/secondary_tables.md),
  [`results/secondary_run_info.json`](results/secondary_run_info.json):
  ikincil analizlerin metrikleri, tabloları ve çalışma bilgisi.
- [`results/posthoc_summary.json`](results/posthoc_summary.json),
  [`results/posthoc_tables.md`](results/posthoc_tables.md): ek analizlerin
  ham değerleri, girdi dosyalarının SHA-256 özetleri ve Türkçe tabloları.
- [`logs/evaluate.log`](logs/evaluate.log),
  [`logs/evaluate_secondary.log`](logs/evaluate_secondary.log),
  [`logs/posthoc_analysis.log`](logs/posthoc_analysis.log):
  değerlendirme ve ek analiz logları.
- `.cache/` (Git'e girmez): `run.py`'nin ara Laya sonuçları.

Ortak kod: `thesis/shared/benchmark.py` (veri, resmî bölme),
`thesis/shared/laya_runner.py` (Laya ayarları), `thesis/shared/metrics.py`
(puanlama, bootstrap). E03'ün `e03_design.py` dosyasından kategori sorusu,
seçenek sıraları, `fit_table` ve `choose` alınır.

## Yeniden çalıştırma

Gerekenler: yerel LLMRouterBench sonuç dosyaları, Hugging Face önbelleğinde
Laya checkpoint'i (`7b928d8`, yalnız yerel dosyalar okunur), E03'ün
`e03_laya_types.csv` ve `per_query_scores.csv` dosyaları, E04'ün
`artifacts/test_routes.csv` dosyası. Ek analizler için ayrıca E01'in
`artifacts/per_query.csv` dosyası ve Git geçmişi gerekir. Komutlar proje
kökünden çalıştırılır.

```powershell
cd <LOCAL_WORKSPACE>\adaptive-llm-routing
# 1. Laya çıkarımı (GPU, yaklaşık 12 dakika)
..\LLMRouterBench\.venv\Scripts\python.exe -X utf8 thesis\experiments\05_difficulty_routing\run.py
# 2. TF-IDF kNN taban çizgisi (CPU)
..\LLMRouterBench\.venv\Scripts\python.exe -X utf8 thesis\experiments\05_difficulty_routing\knn_baseline.py
# 3. A–D, Best Single ve kNN karşılaştırmaları (CPU, yaklaşık 18 sn)
..\LLMRouterBench\.venv\Scripts\python.exe -X utf8 thesis\experiments\05_difficulty_routing\evaluate.py
# 4. Karışımlar ve LiveCodeBench aktarımı (CPU, yaklaşık 103 sn)
..\LLMRouterBench\.venv\Scripts\python.exe -X utf8 thesis\experiments\05_difficulty_routing\evaluate_secondary.py
# 5. Birim testleri
..\LLMRouterBench\.venv\Scripts\python.exe -X utf8 -B thesis\experiments\05_difficulty_routing\test_routing.py
# 6. Ek analizler (CPU, yaklaşık 1 sn; yalnız kayıtlı dosyaları okur).
#    Log önce %TEMP%'e yazılır, sonra logs\ klasörüne taşınır.
cmd /c "..\LLMRouterBench\.venv\Scripts\python.exe -X utf8 thesis\experiments\05_difficulty_routing\posthoc_analysis.py > %TEMP%\posthoc_analysis.log 2>&1"
Move-Item -Force $env:TEMP\posthoc_analysis.log thesis\experiments\05_difficulty_routing\logs\
```

- **RAM uyarısı:** 1–4 numaralı betikler 20 modelin bütün benchmark
  dosyalarını okur. Betikleri birer birer çalıştırın. Özellikle `run.py`
  veri yüklerken başka bir betik başlatmayın. `posthoc_analysis.py`
  benchmark dosyalarını okumaz.
- `posthoc_analysis.py`, 3 ve 4 numaralı komutların çıktılarını okur; onlardan
  sonra çalışmalıdır. Aynı girdilerle iki çıktı dosyası bayt bayt aynı
  çıkar. Çalışma zamanı ve Git durumu yalnız loga yazılır.
- `run.py` ve `knn_baseline.py` birbirinden bağımsızdır; ikisi de
  `evaluate.py`'den önce çalışmalıdır. Kayıtlı sonuçlar 3 ve 4 numaralı
  komutlarla bu sırayla üretildi.
- `run.py`, `.cache/` altındaki ara sonuçları yeniden kullanır. Süreleri
  yeniden ölçmek için bu klasör silinmelidir. `run.py`,
  `artifacts/e05_laya_predictions.csv` ve `results/inference_info.json`
  dosyalarının üzerine yazar.
- Değerlendirme betikleri Git durumunu çalıştırmanın başında okur. Kodu
  çalıştırmadan önce commit'leyin.

## Sonraki deney: E06

E05'in iki dersi var. Birincisi, Laya'nın kaba kategori ve zorluk
etiketiyle kurulan tablo, basit sözcük benzerliğinin gerisinde kalıyor; iki
sinyal birleşince en iyi sonuç çıkıyor. İkincisi, öğrenilen yönlendiriciler
görmedikleri bir veri kümesi ailesine aktarılmıyor.

E06 planı:

- Her aday modelin bir sorguda doğru cevap verme olasılığı doğrudan
  öğrenilir. Hedef, 20 modelin doğru/yanlış sonuçlarıdır (çok etiketli, 20
  çıkış).
  1. Önce Laya'nın dondurulmuş kodlayıcısının üzerine 20 çıkışlı küçük bir
     katman eğitilir.
  2. Sonra kodlayıcının bir kısmı da eğitilir (kısmi fine-tuning).
- Model ve ayar seçimi yalnız eğitim içi doğrulamayla yapılır.
- Değerlendirme: 5 resmî bölme ve tamamen ayrılmış bir veri kümesi (örneğin
  LiveCodeBench). Dağılım dışı görünen sorgular için Best Single'a geri
  dönüş kuralı.
- Karşılaştırma: kNN · baş, E05 karışımı (kNN + kategori × zorluk), E04-A ve
  Best Single.
- Gerekçe: Tek bir "en iyi model" etiketi bilginin çoğunu atar. Seed 42
  eğitim kümesinin 8.031 sorgusunun 6.985'inde birden fazla model doğru
  cevap verdi, 307'sinde tek model, 739'unda hiçbir model (Ek analiz F).
