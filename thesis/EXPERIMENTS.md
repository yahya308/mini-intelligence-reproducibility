# Deney Günlüğü

Bu dosya projedeki bütün deneyleri, alınan kararları ve teknik notları tek bir
yerde toplar. Tez bu kayıtlardan yazılacak. Her deneyin ayrıntılı raporu kendi
klasöründeki `README.md` dosyasındadır.

## Özet

Bütün deneyler LLMRouterBench performance setting'te yapıldı: 20 aday model,
15 dataset, 11.481 sorgu. "Test" sütunu resmi `split_by_dataset_then_prompt`
bölmesinin %30'luk test kısmındaki Sample-Avg değeridir (5 seed ortalaması ±
standart sapma). E01 model adlarından doğrudan seçim yaptı, E02 görev türleri
ve model profillerini ekledi, E03 kategori tablosunu eğitim verisinden öğrendi,
E04 ise bir, üç ve beş kategoriyi karşılaştırdı. E05 zorluk sorusunu, sorgunun
baş+son görünümünü ve TF-IDF kNN karşılaştırmasını ekledi. E06, Laya'ya soru
sormadan, kodlayıcısının temsilinden 20 modelin her birinin başarı olasılığını
doğrudan öğrendi. E07 Laya'nın kodlayıcısını tamamen fine-tune etti (bulutta) ve
423 tokendan uzun girdiyi denedi; derin fine-tuning yardım etti, uzun girdi
etmedi. E07-A (derin, 423 görünümü) şimdiye kadarki en iyi yönlendiricidir.
E08 yayımlanmış üç LLMRouterBench yönlendiricisini (Avengers, EmbedLLM,
GraphRouter) aynı veri ve bölmelerle yeniden çalıştırdı. Üçü de Table 11'i ±1
puan içinde yeniden üretti. Aynı bilgi kuralıyla E07-A, Avengers ve EmbedLLM
ile aynı düzeyde, GraphRouter'dan sağlam biçimde iyi.

| Deney | Tarih | Laya'ya verilen bilgi | Tüm sorgular | Test (5 seed) | Klasör |
|---|---|---|---:|---:|---|
| E00 Keşif | 27.09.2026 | — (yalnızca MATH500 analizi) | — | — | `experiments/00_exploration` |
| E01 Strict Zero-Shot | 27.09.2026 | Sorgu + 20 model adı (kesilmiş) | %47,72 | %47,76 ± 0,32 | `experiments/01_strict_zero_shot` |
| E02a Tür → profil tablosu | 21.10.2026 | Sorgu + 8 görev türü; tür → model eşlemesi profillerden | %57,14 | %56,81 ± 0,40 | `experiments/02_profile_assisted_zero_shot` |
| E02b Model başına evet/hayır | 21.10.2026 | Sorgu + her model için ad ve profil | %50,30 | %50,03 ± 0,19 | `experiments/02_profile_assisted_zero_shot` |
| **E03 Tür → öğrenilmiş tablo (1+2+3)** | 07.11.2026 | E02a ile aynı soru; tür → model eşlemesi eğitim bölmesinden | — ¹ | **%67,40 ± 0,73** | `experiments/03_benchmark_informed` |
| E03 ablasyon: yalnızca Fikir 1 | 07.11.2026 | Aynı | — ¹ | %67,69 ± 0,77 | `experiments/03_benchmark_informed` |
| E04-A · ilk 1 kategori | 14.11.2026 | E03'te kaydedilen Laya puanları | — ² | %67,69 ± 0,77 | `experiments/04_top_k_category_routing` |
| E04-B · ilk 3 kategori | 14.11.2026 | Aynı | — ² | %67,22 ± 0,96 | `experiments/04_top_k_category_routing` |
| E04-C · ilk 5 kategori | 14.11.2026 | Aynı | — ² | %67,18 ± 0,94 | `experiments/04_top_k_category_routing` |
| E05-B · baş, kategori × zorluk | 18.11.2026 | Sorgunun ilk 423 tokenı; kategori + zorluk sorusu | — ³ | %68,11 ± 0,81 | `experiments/05_difficulty_routing` |
| E05-C · baş+son, kategori | 18.11.2026 | İlk 211 + son 212 token; kategori sorusu | — ³ | %67,65 ± 0,74 | `experiments/05_difficulty_routing` |
| **E05-D · baş+son, kategori × zorluk (ana)** | 18.11.2026 | İlk 211 + son 212 token; kategori + zorluk sorusu | — ³ | **%68,25 ± 0,81** | `experiments/05_difficulty_routing` |
| E05 kNN · baş (TF-IDF, 32 komşu) | 18.11.2026 | — (Laya kullanılmaz; sözcük benzerliği) | — ³ | %69,31 ± 0,51 | `experiments/05_difficulty_routing` |
| E05 karışım · kNN + kategori | 18.11.2026 | E05-C'nin Laya cevapları + kNN (baş+son) | — ³ | %69,69 ± 0,51 | `experiments/05_difficulty_routing` |
| E05 karışım · kNN + kategori × zorluk | 18.11.2026 | E05-D'nin Laya cevapları + kNN (baş+son) | — ³ | %69,73 ± 0,41 | `experiments/05_difficulty_routing` |
| E06-A · dondurulmuş kodlayıcı + başarı tahmini | 19.11.2026 | İlk 211 + son 212 token, yalnız kodlayıcı (soru sorulmaz); 20 modelin başarısı öğrenilir | — ⁴ | %70,08 ± 0,91 | `experiments/06_model_success_prediction` |
| E06-B · + son MLP'de LoRA (yayımlanan tarif) | 19.11.2026 | Aynı | — ⁴ | %70,10 ± 0,92 | `experiments/06_model_success_prediction` |
| E06-A · eşikli (Best Single'a geri dönüş) | 19.11.2026 | Aynı | — ⁴ | %69,94 ± 0,84 | `experiments/06_model_success_prediction` |
| E06-B · eşikli | 19.11.2026 | Aynı | — ⁴ | %69,91 ± 0,93 | `experiments/06_model_success_prediction` |
| E07 F423 · dondurulmuş, 423 (E06-A'nın bulutta tekrarı) | 20.11.2026 | E06 ile aynı (ilk 211 + son 212 token, yalnız kodlayıcı) | — ⁵ | %70,02 ± 0,98 | `experiments/07_deep_finetune_long_context` |
| E07 Ffull · dondurulmuş, tam girdi | 20.11.2026 | Sorgunun tamamı (kesme yok) | — ⁵ | %69,80 ± 0,71 | `experiments/07_deep_finetune_long_context` |
| **E07-A · D423: kodlayıcının tam fine-tuning'i, 423 görünümü** | 20.11.2026 | İlk 211 + son 212 token; kodlayıcının 395 milyon parametresi eğitilir | — ⁵ | **%70,78 ± 0,58** | `experiments/07_deep_finetune_long_context` |
| E07 Dfull · tam fine-tuning, tam girdi | 20.11.2026 | Sorgunun tamamı; kodlayıcı eğitilir | — ⁵ | %69,92 ± 0,45 | `experiments/07_deep_finetune_long_context` |
| E07-B · E07-A + TF-IDF kNN karışımı | 20.11.2026 | E07-A ile aynı + sözcük benzerliği (kNN) | — ⁵ | %70,74 ± 0,95 | `experiments/07_deep_finetune_long_context` |
| E08 · Avengers, adil kol (yayımlanmış yönlendirici) | 04.12.2026 | — (Laya kullanılmaz; gte-Qwen2-7B gömmesi + k-means) | — ⁶ | %70,35 ± 1,08 | `experiments/08_baseline_routers` |
| E08 · EmbedLLM, adil kol (yayımlanmış yönlendirici) | 04.12.2026 | — (gte gömmesi + matris ayrıştırma) | — ⁶ | %70,69 ± 0,47 | `experiments/08_baseline_routers` |
| E08 · GraphRouter, adil kol (yayımlanmış yönlendirici) | 04.12.2026 | — (gte gömmesi + graf; veri kümesi kimliğini görür) | — ⁶ | %67,95 ± 0,85 | `experiments/08_baseline_routers` |
| E08 · gte-kNN (kontrol) | 04.12.2026 | — (gte gömmesi, 64 komşu) | — ⁶ | %70,67 ± 0,81 | `experiments/08_baseline_routers` |
| E08 · gte-başlık (kontrol) | 04.12.2026 | — (donuk gte gömmesi + E06/E07 başarı başlığı) | — ⁶ | %69,32 ± 0,68 | `experiments/08_baseline_routers` |

¹ E03 eğitim verisi kullandığı için yalnızca test bölmesinde raporlanır.

² E04 sonuçları aynı eğitim ve test ayrımlarıyla yalnızca testte ölçülür.

³ E05'te tablolar, kategori ağırlığı, kNN ve karışım ağırlığı eğitim
bölmesinden öğrenilir; sonuçlar yalnızca testte ölçülür. E05-A, E04-A'nın
seçimlerini birebir üretir (%67,69 ± 0,77).

⁴ E06'da başarı tahmin katmanı (B'de ayrıca LoRA), epoch ve geri dönüş eşiği
eğitim bölmesinden öğrenilir; sonuçlar yalnız testte ölçülür. Dataset-Avg:
A %71,27, B %71,35, eşikli A %71,16, eşikli B %71,32. Birincil karşılaştırma
B − A'dır; iki koldan biri "ana sonuç" olarak belirlenmedi.

⁵ E07'de kodlayıcı (derin kollarda), başlık, epoch, eşik, kodlayıcı lr'si ve
E07-B'nin karışım ağırlığı eğitim bölmesinden öğrenilir; sonuçlar yalnız testte
ölçülür. Kollar Modal'da NVIDIA L40S'te (bf16) üretildi; E06 kolları yerel RTX
4070'te. Dataset-Avg: F423 %71,29, Ffull %71,24, E07-A %72,40, Dfull %71,38,
E07-B %71,78. Önceden belirlenen kıyaslardan yalnız C1 (D423 − F423, +0,76
puan) sağlam çıktı; E07-B'nin birincil kıyası (B − A, −0,04 puan) sağlam değil.

⁶ E08 adil kolu: E07 ile aynı bilgi kuralı. Eğitim yalnız fit satırlarında,
seçimler yalnız iç doğrulamada yapıldı, test bir kez ölçüldü. Çalıştırmalar
Modal L4'te (EmbedLLM, GraphRouter) ve yerel CPU'da (Avengers, kontroller)
yapıldı.

- **Dataset-Avg:** Avengers %71,74, EmbedLLM %71,85, GraphRouter %69,70,
  gte-kNN %71,82, gte-başlık %70,83.
- **Replikasyon kolu** (makale ayarları, testte tepe; Dataset-Avg): Avengers
  %72,05, EmbedLLM %71,83, GraphRouter %70,90. Table 11'e göre +0,11, +0,59
  ve +0,61 puan; üçü de "yeniden üretildi".
- **Birincil kıyaslar** (Dataset-Avg): E07-A − Avengers +0,66 (1/5 bölme) ve
  E07-A − EmbedLLM +0,55 (0/5): "aynı düzeyde". E07-A − GraphRouter +2,70
  (4/5): sağlam.

Referanslar (aynı sorgular):

| Referans | Tüm sorgular | Test (5 seed) |
|---|---:|---:|
| Random Expected | %49,14 | %49,10 ± 0,49 |
| Best Single (Qwen3-8B) | %67,35 | %66,72 ± 0,87 |
| Dataset Oracle | %71,18 | %71,30 ± 0,60 |
| Query Oracle | %90,42 | %90,17 ± 0,50 |

---

## Kronolojik kayıt

### 27 Eylül 2026 — Çalışma alanı, E00 ve E01

- Repo kuruldu. LLMRouterBench `external/LLMRouterBench` altına alt modül
  (submodule) olarak eklendi. Benchmark sonuç dosyaları `data/llmrouterbench/bench`
  altında yerel olarak tutuluyor ve Git'e girmiyor.
- **E00 — Keşif:** MATH500 için 500 sorgu × 20 model yönlendirme matrisi
  çıkarıldı (`tools/build_math500_matrix.py`):
  - Random %70,10
  - En iyi tek model GLM-Z1-9B-0414 %94,60
  - Query Oracle %98,80
- **E01 — Strict Zero-Shot:** Laya'ya sorgu ve A–T harfleriyle 20 model adı
  verildi. Sonuç %47,72, yani rastgele seçimin (%49,14) altında. Hız sorgu
  başına 13,35 ms, en yüksek GPU belleği 2,42 GB.

### 28 Eylül 2026 — Repo düzeltmeleri, E01 analizi ve E02 tasarımı

- **Repo düzeltmeleri** (`d32b81c`):
  - README ve `.gitignore` içindeki PowerShell kalıntıları temizlendi.
  - Lock dosyası UTF-16'dan UTF-8'e çevrildi.
  - Araçların yolları düzeltildi.
  - `per_query.csv` dosyasından prompt metinleri çıkarıldı (21,3 MB → 1,6 MB).
- **UTF-8 sorunu:** LLMRouterBench JSON dosyalarını kodlama belirtmeden açıyor.
  Windows'un varsayılan kodlamasıyla (cp1254) bazı dosyalar hata vermeden
  atlanıyordu. Betikler artık UTF-8 modu kapalıysa durur.
- **E01 analizi** (sonradan `01_strict_zero_shot/analysis.py` ile yeniden
  üretilebilir hale getirildi):
  - 20 model adı Laya'nın 192 tokenlık seçenek alanına sığmadı. Her seçenek
    yaklaşık 7 tokena kesildi; B/C ve G/H/I Laya için ayırt edilemez oldu.
  - Sorguların %46,3'ü kesildi.
  - Laya − Random = −1,42 puan, %95 GA [−2,08; −0,75].
  - Güven skorlarının doğrulukla korelasyonu ≈ 0.
- **Karar:** E02'nin ilk planı (20 seçeneğe profil eklemek) uygulanamaz, çünkü
  profiller de kesilirdi. Bunun yerine iki varyant tasarlandı: iki aşamalı
  (E02a) ve model başına evet/hayır (E02b).
- **Tasarım notu:** Prompt'un yetmediği senaryolar (çok turlu sohbet, coding
  agent) için bağlam farkındalıklı yönlendirme önerisi yazıldı:
  `notes/context_aware_routing.md` (`295582b`).

### 21 Ekim 2026 — E02

- **Kod commit'i** `fd9ffdf`. Ortak veri kodu `shared/benchmark.py` dosyasına
  taşındı ve resmi test bölmesi eklendi.
- **Fast path sorunu ve çözümü:** E02b'de 20 soru tek seferde verilince her
  forward 160 satır oldu. Fast path bu yeni boyut için CPU'da TileLang çekirdeği
  derlemeye başladı; RAM şişti ve bilgisayar takıldı. Çözüm: her geçişe tek soru
  verildi, forward başına satır sayısı E01'deki gibi 8'e indi. Fast path
  korundu, toplam iş yükü değişmedi.
- **Sonuçlar** (`2fc09dc`):
  - E02a %57,14: E01'den +9,4 puan, rastgeleden +8,0 puan, Best Single'dan
    −10,2 puan.
  - E02b %50,30: rastgeleden yalnızca +1,2 puan.
  - Laya soru türünü %75 oranında doğru tanıyor. Tür kusursuz bilinse bile
    skor aynı kalıyor (%57,08), yani darboğaz Laya değil, profil tablosu.
- **Dokümantasyon:** E01'e sonradan yapılan analizler ve `analysis.py`
  eklendi. Bu günlük oluşturuldu.

### 7 Kasım 2026 — E03

- **Kapsam:** Kullanıcı E03 için 1, 2 ve 3 numaralı fikirleri seçti. 4 ve 5
  numaralı fikirleri E04'e ayırdı ve hatırlatılmasını istedi (bkz. Planlanan
  deneyler).
- **Kod commit'i** `2de3095`. Laya çalıştırma ve puanlama yardımcıları
  `shared/laya_runner.py` ve `shared/metrics.py` dosyalarına taşındı. E01 ve
  E02'nin kodu kayıt olduğu için değiştirilmedi.
- **Laya yeniden çalıştırıldı** (E02a'nın sorusu, 3 sıra, yaklaşık 9 dakika).
  Çıktı E02a ile %100 aynı çıktı, Laya aynı ayarlarla deterministik.
- **Sonuçlar** (test, 5 seed):
  - E03 (1+2+3) %67,40. E02a'dan **+10,58 puan** (%18,6 göreli artış; 5/5
    seed'de anlamlı).
  - Best Single'ı (Qwen3-8B) ilk kez geçti: +0,68 puan, 3/5 seed'de anlamlı.
  - Kazancın tamamı Fikir 1'den geliyor (Fikir 1 tek başına %67,69). Fikir 2 ve
    3 ortalamayı değiştirmedi (−0,29 puan, anlamsız). Fikir 3, Best Single'a
    karşı kazancı daha tutarlı hale getirdi.
  - Darboğaz artık Laya değil, türlerin kabalığı:
    - Tür kusursuz bilinse %67,94; yani Laya'nın hataları yalnızca yaklaşık
      0,3–0,5 puana mal oluyor.
    - Dataset kusursuz bilinse %70,34.
    - Örnek: "kod" türü kolay (humaneval, mbpp) ve zor (livecodebench) soruları
      ayıramıyor.

### 14 Kasım 2026 — E04, ilk çalıştırma

- E03'te kaydedilen sekiz Laya kategori puanı üç seçenek sırası için
  yeniden kullanıldı. Her tohum ve sıra için yalnızca eğitim sorgularıyla
  8 kategori × 20 model başarı tablosu hesaplandı. Testte ilk 1, 3 veya 5
  kategorinin puanları toplamı %100 olacak biçimde ölçeklendirildi ve
  model başarısı bu ağırlıklarla hesaplandı.
- Beş resmî %70/%30 bölmede sorgu ağırlıklı en yüksek ortalama
  **E04-A'da %67,69** oldu. E04-A, E03'ün Fikir 1 varyantını yeniden üretti.
  E04-B ve E04-C, E04-A'nın sırasıyla 0,23 ve 0,24 puan gerisinde kaldı.
  E03 ana sonucuna göre farklar A, B ve C için sırasıyla +0,29, +0,06 ve
  +0,05 puan oldu. Bu karşılaştırmaların bölme bazındaki %95 güven
  aralıklarının tümü sıfırı içerdi.
- Veri kümelerine eşit ağırlık verildiğinde en yüksek ortalama
  **E04-C'de %68,59** oldu. Qwen3-8B'nin seçilme payı A, B ve C'de
  sırasıyla %45,92, %63,29 ve %64,70 oldu.
  [İlk çalıştırmanın sonuçları ve model dağılımı](experiments/04_top_k_category_routing/archive/hard_training/results/tables.md)

### 14 Kasım 2026 — E04, ağırlıklı eğitim

- İlk çalıştırmada 3 ve 5 kategori ağırlıkları testte kullanılıyor,
  eğitim tabloları tek kategoriye göre hesaplanıyordu. A, B ve C artık
  sırasıyla 1, 3 ve 5 kategori ağırlığıyla kendi 8 × 20 tablolarını öğreniyor
  ve testte de aynı ağırlıklandırmayı uyguluyor. Toplam ağırlığı sıfır olan
  kategori satırı genel eğitim ortalamasını kullanıyor.
- E04-A sorgu ağırlıklı ortalamada **%67,69**, veri kümelerinin eşit
  ağırlıklı ortalamasında **%68,47** ile ilk sırada. İlk çalıştırmaya göre
  E04-B ve E04-C'nin sorgu ağırlıklı ortalaması sırasıyla 0,24 ve 0,26
  puan düştü. E03 ana sonucuna göre A, B ve C'nin farkları sırasıyla
  +0,29, −0,18 ve −0,21 puan oldu. E04-A ile E03 ana sonucu arasındaki
  farkın güven aralığı beş bölmenin her birinde sıfırı içerdi.
  [Güncel yöntem ve sonuç raporu](experiments/04_top_k_category_routing/README.md)

### 14 Kasım 2026 — E04 kapanışı ve E05'e geçiş

- **E04 tamamlandı.** Düzeltmeden sonra bir, üç ve beş kategorili yöntemlerin
  hem eğitimde hem testte kendi kategori ağırlıklarını kullandığı karşılaştırma
  tamamlandı. Üç ve beş kategori, tek kategoriye göre beklenen Sample-Avg
  artışını sağlamadı. Düzeltilmiş sonuçlar ve ilk çalıştırmanın arşivi kendi
  deney klasöründe korunur.
- E04-A, %67,69 ile yönlendirme varyantları arasındaki en yüksek Sample-Avg
  değerini E03 Fikir 1 ile paylaşıyor ve onun model seçimlerini birebir
  üretiyor. A ile E03 ana sonucu arasındaki eşleştirilmiş %95 güven aralıkları
  beş bölmenin tümünde sıfırı içerdi. B ve C'nin A ile Sample-Avg
  karşılaştırmalarında da yalnızca `999` tohumlu bölmede aralıklar sıfırı
  dışarıda bıraktı.
- **E05 ve sonraki geliştirmelerin başlangıç mimarisi E04-A.** Laya'nın en
  yüksek puanı verdiği kategori seçilir ve model, o kategorinin eğitimden
  öğrenilen başarı tablosuyla belirlenir. Bu mühendislik kararı mevcut
  deneylerde gözlenen başarıya ve karar kuralının sadeliğine dayanır.
  Bulguların kapsamı değerlendirilen veri kümeleri ve bölmelerle sınırlıdır.

### 18 Kasım 2026 — E05

- **Protokol** değerlendirmeden önce `b646624` commit'iyle kaydedildi
  (birincil karşılaştırma D − A). Girdi görünümleri, Laya çıkarımı ve kNN
  kodu `e371972`, değerlendirme kodu `acc65cb`, sonuçlar `44f3ef6`.
- **Tasarım:** Laya'ya kategori sorusunun yanında ikinci bir soru soruldu:
  sorgu tipik bir 7–9B model için kolay mı, orta mı, zor mu? İki görünüm
  karşılaştırıldı: ilk 423 token (baş) ve ilk 211 + son 212 token
  (baş+son). Kategori × zorluk tablosu eğitimden öğrenildi; az örnekli
  hücreler kategori ortalamasına çekildi. Laya çıkarımı yaklaşık 12 dakika
  sürdü (zorluk sorusu 13.404, kategori sorusu 3.993 ayrı girdi; sıra
  başına).
- **Sonuçlar** (test, 5 bölme, Sample-Avg):
  - A (= E04-A) %67,69, B %68,11, C %67,65, **D (ana) %68,25**.
  - D − A = +0,56 puan; güven aralığı yalnız 2024 ve 2025'te sıfırın
    üstünde, hiçbir bölmede altında değil. Küçük ve tutarlı olmayan bir
    kazanç.
  - Zorluk sorusu aynı görünümde yardım etti: D − C = +0,60 puan (4/5
    bölmede anlamlı). Baş+son görünümü tek başına etkisiz: C − A = −0,04
    puan.
  - Kazanç Laya'nın "kolay" dediği sorgularda (+2,19 / +2,31 puan). Ama bu
    sorgular 20 model için daha kolay değil: ortalama aday başarısı kolay
    %48,68, orta %53,35, zor %46,59 (baş görünümü).
  - TF-IDF kNN · baş %69,31, bütün Laya tablo kollarından yüksek
    (D − kNN · baş = −1,06 puan).
  - **kNN + kategori × zorluk karışımı %69,73** (Dataset-Avg %70,48): E05'in
    en yüksek Sample-Avg değeri. E04-A'ya göre +2,04 puan, 4/5 bölmede
    anlamlı. Karışımın içinde zorluğun ek katkısı +0,04 puan, anlamsız.
- **LiveCodeBench aktarımı:** LiveCodeBench tamamen ayrılınca öğrenilen bütün
  yönlendiriciler Best Single'ın (Qwen3-8B, %67,68) çok altında kaldı
  (A %50,02, D %37,03, kNN %31,28). `code` satırı mbpp ve humaneval'dan
  öğrenilip Qwen2.5-Coder'ı seçiyor.
- **Ek analiz:** Laya'nın zorluk cevabı seçenek sırasına çok duyarlı.
  Sıra 1'de sorguların yaklaşık %71'i "zor"; üç sıranın aynı etiketi
  verdiği sorgu oranı baş görünümünde %47,94, baş+son görünümünde %44,26.
- **Ek analiz betiği:** README'deki ek analizler ve diğer türetilmiş
  sayılar önce README yazılırken hesaplandı. Sonra `posthoc_analysis.py`
  ile kayıtlı dosyalardan yeniden üretildi (betik `c8d4498`, çıktılar
  `decf17f`; yaklaşık 1 sn). Tek fark: 423 tokendan uzun sorgu oranı
  %34,88 (README'de %34,87 yazıyordu, düzeltildi).
  [E05 raporu](experiments/05_difficulty_routing/README.md)

### 19 Kasım 2026 — E06 ve Mini Intelligence

- **Protokol** `e93a66b` commit'iyle kaydedildi (birincil karşılaştırma:
  eşiksiz B − eşiksiz A). Özellik çıkarımından önce, kullanıcının isteğiyle
  Laya 0.4.37'ye (GitHub `d1282e7`) ve model revizyonu `e333cb7`'ye geçildi;
  ağırlıklar `7b928d8` ile bayt bayt aynı (K18). Bunun için repo içinde yeni
  bir ortam (`.venv`) kuruldu.
- **Kayıt:** İlk çalıştırma önceki bir oturumda, kod commit'lenmeden yapıldı.
  Bir denetim, sonucu değiştiren bir hata ya da sızıntı bulmadı; kayıt
  eksiklerini buldu. Düzeltmeler ve protokol değişikliği bölümü `de1d528`'de,
  kayıt yardımcısındaki bir hatanın düzeltmesi `921daf1`'de commit'lendi. İlk
  yeniden çalıştırma denemesi bu hatayla durmuştu. Temiz yeniden çalıştırma
  `921daf1`'den yapıldı; sonuçlar `6418b42`. Yeniden çalıştırmanın çıktıları
  ilk çalıştırmayla bayt bayt aynı çıktı.
- **Tasarım:** Laya'nın dondurulmuş kodlayıcısından baş+son görünümünün CLS
  vektörü alınır. Üzerinde 20 çıkışlı bir başarı tahmin katmanı eğitilir (A).
  B'de ayrıca son MLP'nin çıkış projeksiyonuna rank 8 LoRA eklenir. Epoch ve
  Best Single'a (Qwen3-8B) geri dönüş eşiği %15'lik iç doğrulamayla seçilir.
  Laya'ya soru sorulmaz; sorgu başına tek kodlayıcı geçişi yapılır.
- **Sonuçlar** (test, 5 bölme, Sample-Avg):
  - A %70,08, B %70,10. B − A = +0,02 puan; hiçbir bölmede anlamlı değil.
    Dataset-Avg'de fark +0,08 puan; seed 42'de B anlamlı biçimde düşük.
    Kısmi fine-tuning katkı vermedi.
  - E05 karışımına (%69,73) göre A +0,35, B +0,37 puan; yalnız 2024'te
    anlamlı. kNN · baş'a göre +0,77 ve +0,79 puan (yalnız 3407). Best
    Single'a göre +3,36 ve +3,38 puan (5/5 bölme).
  - Dataset-Avg'de B %71,35, A %71,27; E05'in en yüksek değeri kNN · baş
    %70,57'ydi.
  - Eşik dağılım içinde ortalamayı düşürdü: eşikli A %69,94, eşikli B
    %69,91.
- **LiveCodeBench aktarımı:** A %38,58, B %36,49, eşikli A %45,40, Best
  Single %67,68. Eşik yardım etti ama açığı kapatmadı. Olasılıklar bu kümede
  kalibre değil: log kaybı 0,7071 ve 0,7179, sabit 0,5 tahmininden (0,6931)
  kötü.
- **ARC-Challenge aktarımı** (yeni, hiç kullanılmamış küme): bütün yöntemler
  %93,52–%93,94 arasında, Best Single %93,77; farkların hiçbiri anlamlı değil.
  Küme tavana yakın olduğu için yönlendiricileri ayırt etmiyor. E05 karışımı
  ARC'ye eski ortamda yeniden uygulandı (%93,66).
- **Mini Intelligence:** B'nin ARC dışarıda tutularak eğitilen checkpoint'i
  [yahya308/Mini-Intelligence](https://github.com/yahya308/Mini-Intelligence)
  deposunda [v1.0.0](https://github.com/yahya308/Mini-Intelligence/releases/tag/v1.0.0)
  olarak yayımlandı (K19, K20). `release_check.py` (`96db2b0`, sonuçlar
  `7aef592`), paketin kayıtlı olasılıkları deneyin batch düzeninde en fazla
  3,6e-07 farkla yeniden ürettiğini gösterdi. Batch 1 ham seçimi 1.172 ARC
  sorgusunun 34'ünde, CPU float32 38'inde değiştirdi. Genel README'deki eski
  duyarlılık cümleleri (269 sorguluk bir kontrolden) `08ba723`'te düzeltildi.
  Daha sonra kullanıcının isteğiyle `Mini-Intelligence` commit mesajlarından
  `Co-Authored-By: Claude` satırı silindi ve geçmiş yeniden yazıldı; dosyalar
  aynı kaldı. Eski → yeni commit: `33f02fe` → `14623fc`, `08ba723` → `32734cd`,
  `134b942` → `fc8f252` (ayrıntı: E06 README, "Commit geçmişinin yeniden yazılması").
- **Ek hesaplar:** README'deki türetilmiş sayılar `posthoc_analysis.py` ile
  kayıtlı dosyalardan üretilir (betik `446db82`, çıktılar `0518e8b`).
  [E06 raporu](experiments/06_model_success_prediction/README.md) ·
  [Çalışma günlüğü](experiments/06_model_success_prediction/CALISMA_GUNLUGU.md)

### 20 Kasım 2026 — E07

- **İstek ve tasarım:** Kullanıcı E06'dan sonra gerçek, derin bir fine-tuning
  ("öyle hafif bir fine tune istememiştim") ve 423 tokendan uzun girdi istedi.
  2 × 2 tasarım: {dondurulmuş, derin} × {E06'nın 423 görünümü, tam girdi};
  kollar F423 (E06-A'nın tekrarı), Ffull, D423, Dfull; her kolda E06'nın yedi
  çalıştırması. Önceden belirlenen kıyaslar C1–C5, karar kuralı "%95 aralık en
  az 3/5 bölmede aynı yönde", yayın adayı en düşük ortalama doğrulama BCE'li kol.
- **Kayıt:** Protokol, kod ve testler herhangi bir gerçek çalıştırmadan önce
  commit'lendi (`7da30d7`, `30aaf59`). Bağımsız bir denetimin düzeltmeleri
  `a94d6b9`/`e888310`'da. Girdi dosyası (GPQA prompt metinleri) Git geçmişinden
  çıkarıldı. Donanım ve derin kol kararı ayrı bir commit'le, çalıştırmadan önce
  verildi (`fe76c2e`, K21). Gerçek çalıştırma `1d834b2`'den yapıldı.
- **Yürütme:** Modal'da NVIDIA L40S, tam fine-tuning (395 milyon parametre),
  bf16. Aşama 0 kodlayıcı lr'sini 5e-5 seçti (ızgaranın üst sınırı). Yerel
  istemci durdurulunca Modal uzak düzenleyiciyi iptal etti; `frozen` ve `lr`
  bitti, derin aşamalar aynı commit ve argümanlarla `modal deploy` + `spawn` ile
  başlatıldı (K22). Toplam harcama `modal billing report`'a göre 9,08 $ (gerçek
  çalıştırma 7,93 $).
- **Sonuçlar** (test, 5 bölme, Sample-Avg / Dataset-Avg):
  - F423 %70,02 / %71,29, Ffull %69,80 / %71,24, **D423 %70,78 / %72,40**,
    Dfull %69,92 / %71,38.
  - **C1 (D423 − F423, derin fine-tuning) = +0,76 puan, sağlam pozitif** (42,
    999, 3407). Deneyin tek sağlam etkisi.
  - C2 (uzun girdi, dondurulmuş) −0,22, C3 (uzun girdi, derin) −0,86 (aralık
    2025 ve 3407'de sıfırın altında), C4 (Dfull − E06-B) −0,18, C5 −0,10;
    hiçbiri sağlam değil. Uzun girdi, girdisi değişen sorgularda da yardım
    etmedi.
  - Yayın adayı kuralı D423'ü seçti (ortalama doğrulama BCE 0,56146). Kullanıcı
    **E07-A := D423** adını verdi (K23).
  - Olasılıklar iyileşti: beş bölmede Brier F423 0,1982, D423 0,1935; ARC'de
    0,1895'ten 0,1391'e.
- **E07-B:** E07-A ile TF-IDF kNN'nin karışımı, hesaplanmadan önce önceden
  kaydedildi (`27e7dd7`; kod `51068b8`, sonuçlar `dae4bbc`). Birincil kıyas
  B − A = −0,04 puan Sample-Avg, −0,62 puan Dataset-Avg; sağlam değil. **E07-A en
  iyi mimari olarak kalır** (K24). İkincil, w'yi BCE ile seçen varyant %71,18 /
  %72,68 verdi (sağlam değil). E07-A − E06-B (Mini-Intelligence v1) +0,68 puan,
  3/5 bölmede anlamlı (farklı donanım).
- **Aktarım:** LiveCodeBench'te D423 %27,87 (bütün sorguları
  Qwen2.5-Coder-7B-Instruct'a gönderdi), Dfull %39,91, eşikli Dfull %60,57, Best
  Single %67,68. ARC'de bütün yöntemler %93,43–%94,20; fark yok.
- **F423 ile E06-A:** aynı tarif farklı GPU'da bit düzeyinde aynı çıkmadı
  (19.474 satırın 3.524'ünde ham seçim farklı, en büyük olasılık farkı 0,353),
  doğruluk aynı (−0,06 puan).
- **Ek hesaplar (önceden kayıtlı değil):** `posthoc_analysis.py` (`b7f415e`):
  değişen seçimler en yüksek iki olasılığın birbirine yakın olduğu satırlarda
  (fark ortalaması 0,0126, değişmeyenlerde 0,0305); doğruluğu değiştiren
  seçimler iki yöne neredeyse eşit (314'e 324). Derin kolların en iyi epoch'u
  çoğunlukla 3; sonra doğrulama BCE'si yükseliyor. C2/C3 için olası nedenler
  (hipotez): lr yalnız 423 görünümünde seçildi; Laya'nın ince ayarı 512
  tokenlık; baş+son görünümü tanıtıcı kısımları tutuyor; sinyal çoğunlukla veri
  kümesi düzeyinde.
  [E07 raporu](experiments/07_deep_finetune_long_context/README.md) ·
  [Çalışma günlüğü](experiments/07_deep_finetune_long_context/CALISMA_GUNLUGU.md) ·
  [Bulut akışı](experiments/07_deep_finetune_long_context/CLOUD.md)

### 24 Kasım 2026 — LLMRouterBench karşılaştırılabilirlik denetimi

- **Neden:** E05–E07 README'leri LLMRouterBench makalesinin yönlendirici
  değerlerini (RouterDC, GraphRouter, EmbedLLM, MODEL-SAT, Avengers) bağlam
  olarak veriyordu. Aynı koşulların sağlandığı doğrulanmamıştı (E06 Bulgu 6) ve
  değerler "Table 13" diye anılıyordu.
- **Yapılan:** Makale (arXiv:2601.07206v1, HTML ve PDF, erişim 24 Kasım 2026)
  ve benchmark kodu (alt modül `c77cb05`) okundu. Yeni betik
  `tools/check_llmrouterbench_table11.py` çalıştırmadan önce commit'lendi
  (`f76f5cb`, `0165f40`). Betik bizim verimiz ve resmî bölmelerimizle Table
  11'in aday satırlarını yeniden hesapladı (CPU, yaklaşık 1,5 dakika).
- **Bulgular:**
  - Değerler **Table 11**'dedir; Table 13 maliyet tablosudur. Değerlerin
    kendisi doğru.
  - Aday havuzu, 15 veri kümesi, `split_by_dataset_then_prompt`, %70/%30,
    seed'ler 42, 999, 2024, 2025, 3407, beş seed ortalaması ve metrik
    (AvgAcc = Dataset-Avg) aynı.
  - Table 11'in 300 aday hücresinin 299'u yuvarlama içinde aynı çıktı. Tek
    fark Qwen2.5-Coder HumanEval'dır (76,40'a karşı 76,00); makalenin kendi
    Avg değeri bizim değerimizle tutarlı. Best Single (Qwen3-8B) %68,01 ve
    Oracle %91,64 birebir aynı.
  - Dataset Oracle tanımı farklı: makale %73,10, biz %73,74. Makalenin
    tanımıyla bizim verimizden %73,10 çıkar.
  - Sorgu sayısı: makale 11.480, biz 11.481 (MMLU-Pro'da 1.001 kayıt, 1.000
    farklı prompt).
  - RouterDC, EmbedLLM, GraphRouter ve MODEL-SAT'ın değerleri makalede "Peak
    score on the test set" olarak işaretli; Avengers işaretsiz. Makale aralık
    vermiyor.
- **Sonuç:** Dataset-Avg değerlerimiz Table 11'in yanına konabilir; E07-A
  (%72,40) en iyi yayımlanan yönlendiriciyle (Avengers %71,94) aynı düzeyde,
  üstünlük iddiası yok (K26).
  [Denetim notu](notes/LLMROUTERBENCH_KARSILASTIRILABILIRLIK.md) ·
  [Betik çıktısı](notes/llmrouterbench_table11_check.json)

### 25 Kasım 2026 — E08 ön kaydı

- **Neden:** Table 11 kıyası yayımlanan sayılara dayanıyordu (K26): yönlendiriciler bizde
  çalıştırılmamıştı, eşleştirilmiş test yapılamıyordu ve dört değer testte seçilmişti.
- **Fizibilite (24 Kasım):** Avengers, EmbedLLM ve GraphRouter ucuz (gömmeler Modal'da
  ≈ 1–2 $, yönlendiriciler yerelde); RouterDC (≈ 150–300 $) ve MODEL-SAT (≈ 1.000–2.500 $)
  değil. Öğrenci planı onayladı.
- **Ön kayıt:** iki kol (replikasyon, adil), iki kontrol, tolerans, birincil ölçü
  Dataset-Avg, tez ifadesi kuralı ve uygulama kararları (ör. EmbedLLM'in resmî
  değerlendiricisinin gürültülü olması, GraphRouter'ın maliyet kenarları ve veri kümesi
  bilgisi) kod ve testlerle birlikte, herhangi bir gerçek çalıştırmadan önce commit'lendi.
  Ertelenen ek veri fikri "E09 fikri" oldu (K27).
  [E08 README](experiments/08_baseline_routers/README.md) ·
  [Çalışma günlüğü](experiments/08_baseline_routers/CALISMA_GUNLUGU.md)

### 4–5 Aralık 2026 — E08

- **Yapılan:**
  - Modal ölçümünden sonra bütçe sınırı öğrencinin onayıyla 24 $'a çıktı
    (Değişiklik 2, K29).
  - gte-Qwen2-7B gömmeleri Modal L40S'te üretildi (12.676 metin, 487 sn).
    Dikkat ön denetimi çift yönlü çıktı.
  - Avengers ve kontroller yerelde çalıştı.
  - EmbedLLM ve GraphRouter'ın 26 çalıştırması Modal L4'te paralel koştu
    (≈ 2,5 saat, hepsi başarılı).
  - Değerlendirme yerelde, temiz ağaçta (`36ea5a5`) yapıldı.
- **Replikasyon:** Table 11'in Dataset-Avg'sini üç yönlendirici de ±1 puan
  içinde yeniden üretti: Avengers 72,05 (71,94), EmbedLLM 71,83 (71,24),
  GraphRouter 70,90 (70,29).
- **Adil kol, birincil kıyaslar** (Dataset-Avg; önceden kayıtlı ifade):
  - E07-A − Avengers +0,66 puan (1/5 bölme): "aynı düzeyde / fark
    gösterilemedi".
  - E07-A − EmbedLLM +0,55 puan (0/5): "aynı düzeyde / fark gösterilemedi".
  - E07-A − GraphRouter +2,70 puan (4/5): "E07-A daha iyi (Dataset-Avg'de
    sağlam)".
- **İkincil:**
  - GraphRouter'ın test tepesi, doğrulamada seçilen hâlinden sağlam biçimde iyi
    (+1,19 puan).
  - EmbedLLM'in tepe ile son epoch arasındaki farkı gürültülü değerlendiriciden
    geliyor.
  - Donuk gte gömmesi üzerindeki kNN (71,82) Avengers ve EmbedLLM ile aynı
    düzeyde.
  - E07-A − gte-başlık: Dataset-Avg'de +1,57 (sağlam değil), Sample-Avg'de
    +1,46 (sağlam).
  - LiveCodeBench dışarıdayken bütün yönlendiriciler Best Single'ın çok
    altında.
- **Maliyet:** E08'in Modal hesaplaması 18,08 $ (sınır 24 $).
- **Durum:** Değişiklik 1'deki kesintiler çalıştırılmadı. `e08-hf` birimi
  henüz silinmedi.
  [E08 README, Sonuçlar](experiments/08_baseline_routers/README.md) ·
  [Çalışma günlüğü](experiments/08_baseline_routers/CALISMA_GUNLUGU.md)

---

## Karar kaydı

| # | Tarih | Karar | Neden |
|---|---|---|---|
| K1 | 28.09.2026 | `per_query` artefaktlarında prompt metni tutulmaz | Dosya boyutu (21 MB). Prompt, anahtar alanlarla benchmark'tan geri alınabilir |
| K2 | 28.09.2026 | Betikler UTF-8 modu olmadan çalışmaz (`-X utf8`) | Aksi halde bazı sonuç dosyaları sessizce atlanıyor |
| K3 | 28.09.2026 | E02 tek büyük soru yerine küçük sorularla yapılır | 20 seçenek + profil 192 tokenlık bütçeye sığmıyor |
| K4 | 21.10.2026 | Her deney hem tüm sorgularda hem resmi test bölmesinde (5 seed) raporlanır | E03 ve literatürle karşılaştırılabilirlik |
| K5 | 21.10.2026 | Laya soruları çalıştırmadan önce token bütçesine göre kontrol edilir | E01'deki sessiz kesilme tekrarlanmasın |
| K6 | 21.10.2026 | Profil → model kuralı: etiket özgüllüğü; eşitlikte adaylar arası beklenen değer | Keyfi seçim yok, benchmark bilgisi kullanılmıyor |
| K7 | 21.10.2026 | Fast path korunur; her geçişe tek soru verilir | Forward başına 8 satır, yeni çekirdek derlemesi yok |
| K8 | 21.10.2026 | Her deneyin kodu çalıştırmadan önce commit'lenir, sonuçlar sonra eklenir | `run_info.json` hangi kodla üretildiğini göstersin |
| K9 | 07.11.2026 | E03'ün ilk aşaması E02a ile birebir aynı tutulur; Laya yeniden çalıştırılır | E02a → E03 farkı yalnızca karar katmanından gelsin. Yumuşak karar için 3 sıranın olasılıkları gerekiyordu |
| K10 | 07.11.2026 | E03'ün ana sonucu deneyden önce "1+2+3" olarak belirlendi; diğerleri ablasyon | Test sonucuna bakarak varyant seçmek sonucu olduğundan iyi gösterir |
| K11 | 07.11.2026 | E03'te tablo yalnızca eğitim bölmesinden öğrenilir; geri dönüş eşiği eğitim içi 5 katlı çapraz doğrulamayla verilir (en az 30 örnek) | Test bölmesi hiçbir karara karışmasın |
| K12 | 07.11.2026 | Fikir 4 ve 5 E04'e ayrıldı | Kullanıcının isteği |
| K13 | 07.11.2026 | Laya çalıştırma ve puanlama yardımcıları `shared/` altına taşındı; E01/E02 kodu değiştirilmedi | Kayıtlı deney kodu sonradan değişmesin |
| K14 | 14.11.2026 | E04 tamamlandı. E05 ve sonrası için E04-A başlangıç mimarisi seçildi | Tek kategori kuralı daha sade ve gözlenen en yüksek Sample-Avg değerinde E03 Fikir 1 ile eşit |
| K15 | 18.11.2026 | E05 protokolü ve birincil karşılaştırma (D − A) değerlendirmeden önce sabitlendi ve commit'lendi (`b646624`). Denetimden sonra değerlendirme koduna yalnızca raporlama ve kayıt eklemeleri yapıldı; yöntem değişmedi | Test sonucuna bakarak kol ya da ayar seçilmesin (K10 ile aynı ilke) |
| K16 | 18.11.2026 | E05'ten sonra karşılaştırma tabanı yalnız E04-A değil: kNN · baş (%69,31) ve kNN + kategori × zorluk karışımı (%69,73) da taban olarak raporlanır. Karışım, E05'in en yüksek Sample-Avg yöntemidir ve E06'nın geçmesi gereken taban çizgisidir | kNN bütün Laya tablo kollarını geçti; karışım E04-A'yı 4/5 bölmede anlamlı biçimde geçti. Dataset-Avg'de kNN · baş (%70,57) karışımdan (%70,48) biraz yüksek |
| K17 | 18.11.2026 | E06: her aday modelin başarı olasılığı doğrudan 20 ikili sonuçtan öğrenilecek (önce dondurulmuş Laya kodlayıcısı + 20 çıkışlı katman, sonra kısmi fine-tuning). Değerlendirme 5 resmî bölmede ve tamamen ayrılmış bir veri kümesinde, dağılım dışı sorgular için Best Single'a geri dönüşle yapılacak | Kaba tablo sinyali sınırlı kaldı. LiveCodeBench aktarımında öğrenilen bütün yönlendiriciler Best Single'ın çok altına düştü |
| K18 | 19.11.2026 | E06, protokoldeki Laya 0.3.20 / `7b928d8` yerine Laya'nın GitHub sürümü 0.4.37 (`d1282e7`) ve model revizyonu `e333cb7` ile, özellik çıkarımından önce kurulan yeni bir ortamda çalıştırıldı. Değişiklik protokolün altına tarihli ayrı bir bölüm olarak yazıldı; protokol metni değiştirilmedi | Kullanıcının isteği. Kullanılan beş model dosyası (ağırlıklar, kodlayıcı yapılandırması, tokenizer dosyaları, ajan yapılandırması) iki revizyonda bayt bayt aynı; SHA-256 özetleri E06 çalışma günlüğünde. E05 yöntemlerini yeniden çalıştırmak gerektiğinde eski ortam kullanılır |
| K19 | 19.11.2026 | Yayımlanan model, E06-B'nin ARC dışarıda tutularak 15 veri kümesinin tamamıyla eğitilen checkpoint'idir (`arcc_B.pt`). Varsayılan politika ham (en yüksek tahmin); eşikli politika isteğe bağlı | Bu checkpoint 15 veri kümesinin tamamıyla eğitilen tek E06 checkpoint'idir ve kendisine ait, hiç kullanılmamış bir aktarım ölçümü (ARC) vardır. B deneyin fine-tuning kolu; resmî bölmelerde A ile farkı yok (+0,02 puan), LiveCodeBench'te A'dan 2,09 puan düşük. Ham yönlendirme protokolün birincil politikası; eşik resmî ortalamaları düşürdü ve bu checkpoint için doğrulamada eşitlikle seçildi |
| K20 | 19.11.2026 | Yayın, tez reposundan ayrı, herkese açık `yahya308/Mini-Intelligence` deposunda Apache-2.0 lisansıyla yapılır. Deponun README'si sonuçları ve sınırlılıkları kendi içinde verir | Kullanıcının isteği; adı kullanıcı koydu ("Mini Intelligence"; GitHub adında boşluk ve "İ" kullanılamadığı için `Mini-Intelligence`). Tez reposu gizli olduğu için genel depodan ona bağlantı verilemez |
| K21 | 20.11.2026 | E07'nin derin kolu kodlayıcının tam fine-tuning'idir (`--deep full`); dört kol Modal'da NVIDIA L40S'te, bf16 ile üretilir. Karar herhangi bir gerçek çalıştırmadan önce README'deki kutuya yazılıp ayrı commit'lendi (`fe76c2e`); LoRA yerel yedek olarak kodda kaldı | Kullanıcının isteği (tam fine-tuning, bulut). Tam fine-tuning 8 GB yerel GPU'ya sığmadı; hız ölçümünde bütün plan için en ucuz GPU L40S'ti (tahmin 5,2–8,3 $) |
| K22 | 20.11.2026 | Uzak düzenleyici iptal edilince derin aşamalar `modal deploy` + `spawn` ile, aynı commit (`1d834b2`), aynı etiket ve aynı argümanlarla başlatıldı; protokol değişikliği sayılmadı | Aşamaların komutu, kodu, girdisi ve GPU türü planınkiyle aynı; yalnız başlatan süreç farklı. `lr` sonucu Volume'daydı; derin aşamalar onu kullandı ve yeniden eğitilen D423-42 aşama 0 ikiziyle aynı çıktı |
| K23 | 20.11.2026 | **E07-A := D423** (değişmez, yeniden eğitilmez) ve **E07-B := E07-A + TF-IDF kNN karışımı**. E07-B'nin kuralı (w iç doğrulamada, birincil kıyas B − A) hesaplanmadan önce kaydedildi (`27e7dd7`). E06 dosyalarına dokunulmaz | Kullanıcının adlandırması. D423, önceden belirlenen yayın adayı kuralıyla seçildi; kNN E05'te Laya tablosunu tamamlamıştı |
| K24 | 20.11.2026 | E07-B birincil kıyasta E07-A'yı geçmediği için (−0,04 puan, sağlam değil) **E07-A en iyi mimari ve güncel en iyi yönlendirici** olarak kalır. Mini-Intelligence v1 (E06-B) değişmez; v2 kararı açık | Önceden belirlenen kural; BCE ile w seçen varyantın yüksek ortalaması (%71,18) ikincil ve sağlam değil, sonradan seçilemez (K10 ilkesi) |
| K25 | 20.11.2026 | E07'nin sonradan yapılan analizleri (`posthoc_analysis.py`) ayrı, "önceden kayıtlı değil" etiketli bir bölüm ve dosyada tutulur; E07-B'nin kıyaslarıyla örtüşen sayılar yeniden hesaplanıp birebir aynı olduğu denetlenir | Önceden kayıtlı kararlar ile sonradan bakılanlar karışmasın |
| K26 | 24.11.2026 | LLMRouterBench yönlendiricileriyle kıyas yalnız Dataset-Avg ile ve "Table 11" adıyla yapılır; değerler "aynı protokol, yayımlanan, yeniden çalıştırılmadı" diye etiketlenir. RouterDC, EmbedLLM, GraphRouter ve MODEL-SAT "test kümesindeki en yüksek skor" diye işaretlenir; anlamlılık ya da üstünlük iddiası yapılmaz. Eski belgelerdeki "Table 13" adı, E07'nin önceden kayıtlı bölümleri, üretilmiş çıktıları ve koddaki `TABLE13` sabiti değiştirilmez; tarihli düzeltme notları eklenir | Birincil kaynak denetimi (`notes/LLMROUTERBENCH_KARSILASTIRILABILIRLIK.md`): koşullar aynı, ama makalede aralık yok, dört değer testte seçilmiş ve yönlendiriciler bizde çalıştırılmadı. Kayıtlı deney kodu ve orijinal sonuçlar sonradan değişmesin (K13 ilkesi ve dokümantasyon standardı) |
| K27 | 25.11.2026 | E08 = yayımlanmış LLMRouterBench yönlendiricilerinin (Avengers, EmbedLLM, GraphRouter) bizim ortamımızda iki kolda (replikasyon, adil) yeniden çalıştırılması; RouterDC ve MODEL-SAT yayımlanan değerleriyle (†). Eski "E08 fikri" (ek veri) "E09 fikri" olarak anılır; eski metin değiştirilmez, tarihli notlar eklenir. Tezde "E07-A, X'ten daha iyi" yalnız adil koldaki E07-A − X kıyası Dataset-Avg'de sağlamsa yazılır | Öğrencinin onayı (24 Kasım). Yayımlanan değerlerle kıyas eşleştirilmiş test ve aynı seçim kuralı olmadan yapılamıyordu (K26); maliyet fizibilitesi `experiments/08_baseline_routers/FIZIBILITE.md` |
| K28 | 27.11.2026 | E08 Değişiklik 1: EmbedLLM ve GraphRouter Modal'da (deploy + spawn; her yönlendirici için tek GPU türü, kısa ölçümle), Avengers ve kontroller yerelde; E08'in bütün Modal işleri için 20 $ sınırı (başlatıcı aşınca reddeder); dört kesinti "çalıştırılmadı" olarak raporlanır; EmbedLLM'in değerlendiricisi ve eğitim yükleyicisi tam aynı sonucu veren hızlı eşdeğerlerle değiştirilir (bit düzeyinde test) | Öğrencinin onayı (seçenek A). Tam boyutlu ölçümde yerel GPU işi ≈ 50–53 saat çıktı; hızlı yol ve paralel bulutla süre günlerden saatlere iner; kesintiler yalnız ikincil ya da betimsel çalıştırmalardır |
| K29 | 04.12.2026 | E08 Değişiklik 2: E08'in bütün Modal işleri için bütçe sınırı 20 $'dan 24 $'a çıkar; iki yönlendirici de L4'te (ölçümün seçimi); başka değişiklik yok | Ölçümden sonra öngörülen toplam ≈ 21,4 $ (çalıştırmalar 19,84 $ tahmin); öğrencinin onayı (seçenek D), aylık ücretsiz kredi kullanılabilir |

---

## Teknik notlar

- **Python ortamı:** `../LLMRouterBench/.venv` (Python 3.12, laya 0.3.20,
  torch 2.14.0+cu130). Bu ortam eski kopya klasörde duruyor; o klasör
  silinirse ortam da gider.
- **Çalıştırma:** Her betik şu şekilde çalıştırılır:
  `..\LLMRouterBench\.venv\Scripts\python.exe -X utf8 <betik>`
- **E06'dan itibaren ikinci ortam:** `adaptive-llm-routing/.venv` (Python
  3.12.10, Laya 0.4.37, GitHub `d1282e7`). PyTorch, CUDA ve ortak
  kütüphaneler `.venv/Lib/site-packages/thesis-cuda.pth` kaydıyla eski
  ortamın `site-packages` klasöründen yüklenir; eski ortam silinirse yeni
  ortam da çalışmaz. E06 betikleri `.venv\Scripts\python.exe -X utf8 <betik>`
  ile çalışır. E05 tarzı Laya soruları (Laya 0.3.20 fast path) hâlâ eski
  ortamı gerektirir (ör. `06_model_success_prediction/compare_e05_arc.py`).
  Kurulum adımları E06 çalışma günlüğünde, iki ortamın paket listeleri
  `06_model_success_prediction/results/env_*_pip_freeze.txt` dosyalarındadır.
- **Laya revizyonları:** `7b928d8` (E01–E05) ile `e333cb7` (E06) arasında
  kullanılan beş model dosyası bayt bayt aynıdır. Fark Laya yazılımının
  sürümündedir (0.3.20 ve 0.4.37).
- **Laya'nın token bütçesi:**
  - Toplam 512 token.
  - Soru ve tüm seçenekler 192 tokenı paylaşır.
  - Tek bir seçenek en fazla 48 token olabilir.
  - Bütçe aşılırsa Laya hata vermeden keser.
- **Fast path:** Her (satır sayısı, uzunluk) şekli için CUDA graph yakalar. 256
  tokendan uzun girdilerde o şekle özel çekirdek derler. Forward başına satır
  sayısını 8'de tutmak, E01'de derlenmiş çekirdekleri yeniden kullandırır.
- **Güven skorları:** Laya checkpoint'i yüklenirken kalibrasyon uyarısı veriyor.
  E01'de güven skorlarının doğrulukla ilişkisi yok. Eşik olarak kullanılmamalı.
- **`run_info.json`'daki `dirty: true`:** E02'de çalışma sırasında yazılan log
  dosyası, E03'te ise `run.py`'nin git durumunu kendi çıktı dosyasını yazdıktan
  sonra okuması yüzünden oluştu. Kodun hangi commit'te olduğu `commit` alanında
  yazar. **E04'te:** git durumu çalıştırmanın başında alınmalı ve log repo
  dışına yazılıp sonra taşınmalı.
- **Laya deterministik:** Aynı soru ve ayarlarla E03'te yeniden çalıştırılan
  Laya, E02a ile birebir aynı tür ve olasılıkları verdi.
- **E05'ten itibaren `dirty` alanı:** Git durumu çalıştırmanın başında
  okunur. `dirty` yalnızca Git'in izlediği dosyalardaki değişiklikleri sayar.
  İzlenmeyen dosyalar (ör. henüz commit'lenmemiş dondurulmuş girdiler)
  `untracked` listesinde ayrıca yazılır ve SHA-256 özetleri kaydedilir.
- **SHA-256 özetleri ve satır sonları:** Repo `core.autocrlf=true` ile
  çalışıyor (Git for Windows sistem ayarı). Özetler çalışma ağacındaki
  baytlardan alınır. Çalışma ağacında CRLF olan dosyaların (ör.
  `shared/*.py`, yapılandırma dosyası, E03 artefaktları, Python'un
  `write_text` ile yazdığı JSON'lar) özeti Git'teki LF içerikle eşleşmez.
  Temiz bir Linux klonunda bu özetler farklı çıkar. E05'in `run_info.json`
  dosyasındaki 17 özetin 9'u bu durumda.
- **`evaluate_secondary.py` içe aktarma sırası:** E05'in `routing.py`
  dosyası E03 klasörünü `sys.path`'e ekler. E03'ün de kendi `evaluate.py`
  dosyası vardır. Bu yüzden `evaluate_secondary.py` önce E05'in `evaluate`
  modülünü içe aktarır; aksi halde E03'ün `evaluate.py`'si yüklenebilir.
- **E05 `run.py` önbelleği:** Ara Laya sonuçları
  `05_difficulty_routing/.cache/` altında tutulur (Git'e girmez). Aynı
  girdilerle yeniden çalıştırmada etiketler ve süreler önbellekten okunur.
- **RAM:** Benchmark verisini yükleyen betikler (`run.py`,
  `knn_baseline.py`, `evaluate.py`, `evaluate_secondary.py`) aynı anda
  çalıştırılmamalı.
- **E06 kayıt yardımcısı (`provenance.py`):** Git durumu betiğin başında
  okunur. İşlemin içe aktardığı bütün tez `.py` dosyalarının SHA-256 özetleri
  `loaded_source_sha256` alanına yazılır. Yalnız mutlak yollu ve var olan
  dosyalar özetlenir; `torch.ops` ve `torch.classes` göreli bir `__file__`
  bildirir (`921daf1`).
- **E06 checkpoint'leri Git'te:** `train.py` checkpoint'leri `.cache/`
  altına yazar ve sonra `artifacts/checkpoints/` altına kopyalar (14 dosya,
  8.508.535 bayt).
- **E06 satır sonları:** E06'nın `write_text` ile yazılan JSON, Markdown ve
  log dosyaları ve içe aktardığı E05 ve `shared/` `.py` dosyaları kayıt
  anında çalışma ağacında CRLF'tir; bu özetler temiz bir Linux klonunda farklı
  çıkar. E06'nın kendi `.py` dosyaları ve CSV'leri kayıt anında LF'ti. Git'teki
  ikili artefaktlar (`.npz`, `.csv.gz`, `.pt`) dönüştürülmez.
- **Modal'da ayrık mod (E07):** `modal run --detach ...::plan` istemci
  kapanınca uzak düzenleyiciyi (`plan_remote`) iptal etti; düzenleyicinin önceden
  başlattığı aşamalar bitti, sonrakiler hiç başlamadı. İstemciden bağımsız yol:
  `modal deploy` + deploy edilmiş uygulamada `Function.from_name(...).spawn(...)`
  (`07_deep_finetune_long_context/cloud/spawn_deep.py`) ya da aşama başına tek
  fonksiyon tetikleyen `stage` giriş noktası. Deploy edilmiş uygulama iş bitince
  `modal app stop` ile durdurulur. Ayrıntı: E07 `CLOUD.md`.
- **E07 tam fine-tuning checkpoint'leri:** fp32 safetensors (~1,58 GB), Git'e
  girmez; Modal Volume `e07-runs`'ta durur. Her checkpoint kaydedildikten sonra
  diskten yeniden yüklenir ve doğrulama logit'leri yeniden hesaplanır; D423-arcc
  ve Dfull-arcc'de fark 0. SHA-256'lar çalıştırma kayıtlarında ve
  `checkpoint_manifest.json`'da.
- **E07 girdi dosyası Git'e girmez:** `inputs/e07_inputs.json.xz` benchmark
  prompt metinlerini içerir (GPQA soruların düz metin olarak yayımlanmamasını
  ister). `.gitignore`'dadır, geçmişten çıkarıldı; buluta özel bir Modal
  Volume'uyla taşınır ve manifestteki SHA-256 ile (sıkıştırılmamış JSON) denetlenir.
- **Donanım duyarlılığı (E07):** aynı tarif (E06-A) L40S'te yeniden
  çalıştırılınca satırların %18'inde ham seçim değişti, doğruluk değişmedi.
  Farklı GPU'larda üretilen kolların satır bazındaki seçimleri karşılaştırılırken
  bu dikkate alınmalı.
- **LLMRouterBench makalesiyle sayılar (24 Kasım 2026):** Makale performans
  ayarında 11.480 sorgu verir (Table 2, Table 9); bizde 11.481. Fark
  MMLU-Pro'dadır (bizde 1.001 kayıt, 1.000 farklı prompt; Table 9'da 1.000).
  Yayımlanan yönlendirici değerleri Table 11'dedir, Table 13 değil. Makalenin
  "AvgAcc"ı bizim Dataset-Avg'mizdir; Dataset Oracle tanımı bizimkinden
  farklıdır. Ayrıntı: `notes/LLMROUTERBENCH_KARSILASTIRILABILIRLIK.md`.

---

## Dokümantasyon standardı

Her deney için:

- [ ] Kod çalıştırmadan önce commit'lenir.
- [ ] `README.md` şu bölümleri içerir: amaç, tasarım (plandan sapmalar
  dahil), protokol, sonuçlar (tüm sorgular + test 5 seed), istatistiksel
  farklar, bulgular, hız ve kaynak kullanımı, sınırlılıklar, dosyalar, yeniden
  çalıştırma, sonraki deney.
- [ ] `results/` klasöründe `summary.json` (metrikler), `run_info.json`
  (ortam, commit, süre) ve varsa `tables.md` bulunur.
- [ ] `artifacts/` klasöründe sorgu bazlı çıktılar bulunur (prompt metni olmadan).
- [ ] `logs/` klasöründe çalışma logu bulunur.
- [ ] Sonradan yapılan analizler betik olarak saklanır ve README'ye tarihli bir
  bölüm olarak eklenir. Orijinal sonuçlar değiştirilmez.
- [ ] Bu günlüğe kayıt düşülür ve üst README'ye kısa sonuç eklenir.
- [ ] Deney dalı push'lanır ve `main`'e alınır.

---

## Planlanan deneyler

### E05 (tamamlandı)

E05, aşağıdaki Fikir 4 ve 5'i test etti. Sonuçlar 18 Kasım 2026 kaydında ve
[E05 raporunda](experiments/05_difficulty_routing/README.md).

### E06 — Model başına başarı tahmini (tamamlandı)

E06 planı uygulandı. Sonuçlar 19 Kasım 2026 kaydında ve
[E06 raporunda](experiments/06_model_success_prediction/README.md). Kısaca:
başarı tahmini resmî bölmelerde en yüksek ortalamaları verdi (%70,08 /
%70,10), kısmi fine-tuning katkı vermedi, Best Single'a geri dönüş eşiği
LiveCodeBench aktarımını kurtarmadı. E04-A ile doğrudan eşleştirilmiş kıyas
yapılmadı; kıyaslar E05 karışımı, kNN ve Best Single iledir.

### E07 — Derin fine-tuning ve uzun girdi (tamamlandı)

E07 planı uygulandı. Sonuçlar 20 Kasım 2026 kaydında ve
[E07 raporunda](experiments/07_deep_finetune_long_context/README.md). Kısaca:
kodlayıcının tam fine-tuning'i (bulutta) resmî bölmelerde sağlam bir kazanç
verdi (C1 +0,76 puan); uzun girdi vermedi (C2 −0,22, C3 −0,86); E07-A (D423,
%70,78 / %72,40) şimdiye kadarki en iyi yönlendiricidir; kNN karışımı (E07-B)
ek kazanç vermedi; LiveCodeBench aktarımı daha da kötüleşti (%27,87).

İlk plan (kayıt için):

Kullanıcının iki isteği üzerine: E06-B'nin tek rank-8 matrisi yerine Laya'nın derin fine-tuning'i ve 423
tokendan uzun girdi. 2 × 2 tasarım: {dondurulmuş, derin} × {E06'nın 423 görünümü, tam görünüm}; kollar F423
(E06-A'nın yeniden çalıştırılması), Ffull, D423, Dfull; her kolda E06'nın yedi çalıştırması. Derin kol iki
varyantla uygulandı: 28 katmanda rank 16 LoRA (7,2 milyon parametre; yerel GPU'ya sığar) ve tam fine-tuning
(395 milyon parametre; 8 GB'a sığmaz, bulut GPU'su gerekir). Kodlayıcı lr'si seed 42'nin iç doğrulamasında
seçilir (aşama 0, test satırlarına dokunmadan). Önceden belirlenen kıyaslar C1–C5, karar kuralı "%95 aralık en az
3/5 bölmede aynı yönde", yayın adayı en düşük ortalama doğrulama BCE'li kol. Protokol, kod ve testler herhangi
bir gerçek çalıştırmadan önce `experiment/e07-deep-finetune-long-context` dalında commit'lendi; donanım ve derin
varyant kararı README'deki kutuda açık. Fizibilite pilotunun ölçümleri ve tahmini süreler (LoRA: aşama 0 ≈ 1 sa,
dondurulmuş kollar ≈ 8 dk, D423 ≤ 2,7 sa, Dfull ≤ 4,6 sa) [E07 README](experiments/07_deep_finetune_long_context/README.md)'de.

### E08 — Yayımlanmış yönlendiricilerin yeniden çalıştırılması (tamamlandı)

Ön kayıt [E08 README](experiments/08_baseline_routers/README.md)'de (25 Kasım 2026),
fizibilite [`FIZIBILITE.md`](experiments/08_baseline_routers/FIZIBILITE.md)'de. LLMRouterBench
makalesinin Table 11'indeki ucuz üç yönlendirici (Avengers, EmbedLLM, GraphRouter) bizim
verimiz, bölmelerimiz ve ortamımızda, benchmark'ın kendi koduyla (değiştirilmeden,
sarmalayıcılarla) iki kolda çalıştırılır: (a) **replikasyon** (makalenin ayarları ve testte
tepe seçimi; 5 resmî bölme; Table 11 Dataset-Avg'sine tolerans ±1,0 puan "yeniden
üretildi", 1–2 "kısmen", > 2 "üretilemedi"; önce Avengers) ve (b) **adil** (yalnız fit'te
eğitim, yalnız iç doğrulamada seçim, test bir kez; E07 ile aynı iç bölme; 7 çalıştırma).
Gömmeler: gte-Qwen2-7B-instruct (resmî sentence-transformers yolu, bf16), Modal L40S'te,
bütçe en çok 5 $. Kontroller: gte-kNN ve donuk gte üzerinde E06/E07 başarı başlığı.
Birincil kıyaslar E07-A − her yönlendirici (adil kol), Dataset-Avg birincil; tezde "daha
iyi" ancak Dataset-Avg'de sağlam (3/5 bölme) ise yazılır, değilse "aynı düzeyde". RouterDC
ve MODEL-SAT çalıştırılmaz (≈ 150–2.500 $); yayımlanan değerleri (†) not ile verilir.
Dal: `experiment/e08-baseline-routers`; ortam: `.venv-e08` (torch-geometric 2.8.1).
*Ölçüm (25 Kasım 2026, gerçek çalıştırmadan önce):* tam boyutlu zaman ölçümüne göre yerel
GPU işi ≈ 50–53 saat (fizibilite tahmini 8–17 saatti); Modal'da 50 metinlik gömme duman testi
≈ 0,05 $ tuttu. Ayrıntı: E08 README "Duman testleri ve ölçümler".
*Değişiklik 1 (27 Kasım 2026, gerçek çalıştırmadan önce; K28):* bağımsız denetimden (engelleyici
bulgu yok) sonra EmbedLLM'in tam aynı sonucu veren hızlı yolu (3–4 kat hızlı, bit düzeyinde test edildi);
EmbedLLM ve GraphRouter Modal'da paralel, Avengers ve kontroller yerelde; bütün E08 Modal işleri için
20 $ sınırı; kesintiler: EmbedLLM/GraphRouter seed 42 tekrarları (yerine 300 epoch'luk belirlenimcilik
denetimi), GraphRouter sabit görev ablasyonu, EmbedLLM d3584 replikasyonu, EmbedLLM/GraphRouter adil
aktarım çalıştırmaları.
*Değişiklik 2 (4 Aralık 2026, gerçek çalıştırmadan önce; K29):* Modal ölçümünden sonra (L4 seçildi)
öngörülen toplam ≈ 21,4 $ olduğu için öğrencinin onayıyla bütçe sınırı 24 $'a çıktı; başka değişiklik yok.
*Sonuç (5 Aralık 2026):*
- **Replikasyon:** üç yönlendirici de Table 11'i yeniden üretti (+0,11 / +0,59 / +0,61 puan).
- **Adil kol:** E07-A Avengers ve EmbedLLM ile aynı düzeyde (+0,66 ve +0,55, sağlam değil), GraphRouter'dan
  sağlam biçimde iyi (+2,70).
- **Maliyet:** toplam 18,08 $.

Ayrıntı: E08 README "Sonuçlar (5 Aralık 2026)".

### E06'dan sonraki fikirler

- **Dağılım dışı sorguyu tanımak:** eğitim kümesine uzaklık (ör. kodlayıcı
  temsilinde en yakın komşu benzerliği) ya da yoğunluk tahminiyle çalışan bir
  geri dönüş kuralı; birden fazla dışarıda tutulan veri kümesiyle denenmeli.
- **Sinyalleri birleştirmek:** E06 olasılıklarını kNN veya gömme tabanlı
  kNN ile karıştırmak (E05'te kNN ile Laya tablosu birbirini tamamlamıştı).

  **E07-B sonucu:** E07-A ile TF-IDF kNN'nin karışımı birincil kıyasta E07-A'yı
  geçmedi (−0,04 puan); w doğrulamada güvenilir seçilemedi. Gömme tabanlı kNN
  denenmedi.
- **Daha geniş fine-tuning ve temsil:** birden çok katmanda LoRA, ortalama
  havuzlama ya da maske konumu; eşik ve epoch için çapraz doğrulama.

  **E07 sonucu:** Kodlayıcının tam fine-tuning'i C1'de +0,76 puan verdi (sağlam).
  Ortalama havuzlama, maske konumu ve çapraz doğrulama denenmedi.
- **Maliyet farkındalığı:** başarı olasılıklarını model maliyetiyle
  birleştirmek.

### Önceki araştırma fikirleri

Sorgu kesilmesini azaltma ve zorluk sorusu 7 Kasım 2026'da E04 için
önerilmişti. E04'te kategori sayısı karşılaştırıldı. İki fikir E05'te test
edildi; sonuçları her maddenin sonunda.

- **Fikir 4 — Sorgu kesilmesini azalt:** E02a ve E03'te soru için sorguya 423
  token kalıyor ve sorguların yaklaşık %35'i kesiliyor. finqa, korbench ve
  livecodebench'te neredeyse hepsi kesiliyor. Denenecekler:
  - Ham soru metni (`origin_query`)
  - Metnin hem başını hem sonunu tutmak

  Laya'nın türü daha doğru tanıması bekleniyor. Kısa bir GPU çalıştırması
  gerektirir (soru başına yaklaşık 2,5 dakika).

  **E05 sonucu:** Baş+son görünümü (ilk 211 + son 212 token) tek başına
  etkisiz: C − A = −0,04 puan, D − B = +0,14 puan, hiçbir bölmede anlamlı
  değil. Ham soru metni (`origin_query`) denenmedi.
- **Fikir 5 — Zorluk sorusu:** Laya'ya ikinci bir kısa soru sorulur ("kolay mı,
  orta mı, zor mu?"). Tablo tür × zorluk olarak eğitim bölmesinden öğrenilir.
  Akıl yürütme modellerinin zor sorularda öne çıkması bekleniyor. Kısa bir GPU
  çalıştırması gerektirir.

  **E05 sonucu:** Küçük bir kazanç: D − A = +0,56 puan (2/5 bölmede
  anlamlı), D − C = +0,60 puan (4/5 bölmede anlamlı). Kazanç Laya'nın
  "kolay" dediği sorgularda toplandı; zor etiketli sorgularda fark +0,02 ve
  +0,25 puan.

**E03'ten gelen bulgu (önceliklendirme için):**
- Laya'nın tür hataları yalnızca yaklaşık 0,3–0,5 puana mal oluyor. Fikir 4 türü
  daha doğru tanımayı sağlasa bile tek başına kazancı sınırlı olabilir.
- Türlerin kabalığından kaynaklanan açık yaklaşık 2,4 puan (tür kusursuz %67,94,
  dataset kusursuz %70,34). Fikir 5 doğrudan bu açığı hedefliyor ve daha umut
  verici. Örneğin kolay kod sorularını Qwen2.5-Coder'a, zor olanları Qwen3-8B'ye
  gönderebilir.

### Daha sonraya bırakılanlar

- **Karşılaştırma yöntemleri:** TF-IDF kNN E05'te yapıldı (kNN · baş
  %69,31). Gömme (embedding) + kNN yönlendiricisi ve LLMRouterBench
  makalesindeki yönlendiriciler, aynı test bölmelerinde, hâlâ açık.
  *25 Kasım 2026 notu:* yayımlanmış yönlendiricilerden üçü (Avengers, EmbedLLM,
  GraphRouter) ve bir gömme kNN'i E08'de yeniden çalıştırılıyor (aşağıda "E08 —
  planlandı").
  *5 Aralık 2026 notu:* E08 tamamlandı. gte-kNN Dataset-Avg'de %71,82; E07-A ile
  farkı sağlam değil. RouterDC ve MODEL-SAT çalıştırılmadı.
- **Maliyet farkındalığı:** Benchmark'taki maliyet bilgisiyle, her tür için en
  iyiye çok yakın ama en ucuz modeli seçmek.
- **Laya'yı fine-tune etmek:** E06-B'de yapıldı (son MLP'nin çıkış
  projeksiyonunda rank 8 LoRA, eğitim kodu E06'da yazıldı). Katkı vermedi
  (B − A = +0,02 puan). Daha geniş fine-tuning denenmedi. **E07'de yapıldı:**
  kodlayıcının tam fine-tuning'i +0,76 puan (C1, sağlam).
- **Ek veri (E08 fikri, ertelendi):** Diskte 20 adayın hepsi için sonucu olan,
  15 veri kümesinde olmayan üç küme var: Winogrande 1.267, ArenaHard 750,
  LiveMathBench 121 sorgu. Eğitim verisini büyütmek ya da yeni aktarım kümeleri
  için kullanılabilir.

  *25 Kasım 2026 notu:* bu fikrin adı artık **E09 fikri**dir; E08 adı yayımlanmış
  LLMRouterBench yönlendiricilerinin yeniden çalıştırılmasına verildi (K27).
  Yukarıdaki metin değiştirilmedi.

---

## Açık konular

- **E01 `.docx` raporu güncel değil.** `.md` raporuna ek not eklendi.
- **Python ortamı eski kopya klasörde.** Kısmen çözüldü (E06): repo içinde
  `.venv` var, ama PyTorch ve ortak kütüphaneleri hâlâ eski ortamdan `.pth`
  kaydıyla yüklüyor. E05 tarzı Laya soruları için eski ortam gerekli.
- **Bağlam farkındalıklı yönlendirme önerisi uygulanmadı.**
  Bkz. `notes/context_aware_routing.md`.
- **Laya'nın zorluk cevabı seçenek sırasına çok duyarlı (E05).** Sıra 1'de
  sorguların yaklaşık %71'i "zor" etiketi alıyor. Gerçek kullanımda tek sıra
  sorulursa sonuç seçilen sıraya bağlı olabilir.
- **Öğrenilen yönlendiriciler yeni veri kümesi ailesine aktarılmıyor (E05).**
  LiveCodeBench ayrılınca bütün yöntemler Best Single'ın altında kaldı.
  Dağılım dışı sorguyu tanıyan bir geri dönüş kuralı gerekli (E06).
  **E06'da da çözülmedi:** tahmin farkına dayalı eşik LiveCodeBench'te A'yı
  %38,58'den %45,40'a çıkardı; Best Single %67,68. E06'nın olasılıkları bu
  kümede kalibre değil.
- **Tez reposu gizli.** Mini Intelligence deposu tez reposuna bağlantı
  veremez. Paketteki bakım araçları (`tools/export_adapter.py`,
  `tools/verify_release.py`) gizli checkpoint ve prompt dosyası olmadan
  çalışmaz.
- **Yerel yayın klasörünün adı değişmedi.** GitHub'daki `Mini-Intelligence`
  deposunun yerel klonu hâlâ `../laya-e06-router` klasöründe.
- ~~**Mini Intelligence README'sindeki bir cümle kayıtla desteklenmiyor.**~~
  **Çözüldü (19 Kasım 2026):** "LiveCodeBench'te Brier skoru sabit bir
  öncülden iyi değildi" cümlesi `Mini-Intelligence` `main` dalında `134b942`
  commit'iyle E06 ek analiz tablosundaki kayıtlı Brier ve log kaybı
  değerleriyle değiştirildi.
- **`v1.0.0` etiketindeki README eski duyarlılık sayılarını içeriyor.**
  Düzeltme yalnız `main` dalında (`08ba723`) ve sürüm notlarında.
- **E06 denetim gözlemleri betikle yeniden üretilmedi.** Sızıntı yok,
  tokenizasyon E05 ile aynı ve LoRA sonrası kosinüs ≥ 0,9989 gözlemleri
  denetim oturumunda yapıldı.
- **E05'te `run.py` ve `knn_baseline.py` için log dosyası yok.** Çalışma
  bilgileri `inference_info.json` ve `knn_summary.json` içinde.
- ~~**Literatür sayıları yeniden üretilmedi.** E05 README'sindeki
  LLMRouterBench Table 13 değerleri makaleden alındı.~~
  **Çözüldü (24 Kasım 2026), karşılaştırılabilirlik yönünden:** koşullar
  birincil kaynaktan ve benchmark kodundan doğrulandı (aynı); değerler Table
  11'dedir ("Table 13" adı yanlıştı). Table 11'in 20 aday satırı bizim
  verimizle yeniden üretildi. Yönlendiricilerin kendisi bizde yeniden
  çalıştırılmadı; bu kısıt kalır ("Daha sonraya bırakılanlar"). Bkz. K26 ve
  `notes/LLMROUTERBENCH_KARSILASTIRILABILIRLIK.md`.
  *5 Aralık 2026:* Avengers, EmbedLLM ve GraphRouter E08'de bizde yeniden
  çalıştırıldı ve Table 11'i yeniden üretti. RouterDC ve MODEL-SAT hâlâ
  yalnız yayımlanan değerleriyle (†) var.
- **E07: kodlayıcı lr'si ızgaranın sınırında.** Aşama 0 ızgaranın en büyük
  değerini (5e-5) seçti; daha büyük lr'ler denenmedi.
- **E07: uzun girdi yardım etmedi.** Tam görünüm için ayrı lr seçilmedi; 512
  konumu aşmayan bir görünüm denenmedi. Nedenler test edilmedi (E07 README, ek
  hesaplar bölüm 6).
- **E07: LiveCodeBench aktarımı kötüleşti.** E07-A %27,87 (E06-A %38,58, Best
  Single %67,68). Dağılım dışı sorguyu tanıyan bir geri dönüş kuralı hâlâ yok.
  *5 Aralık 2026 (E08):* aynı durumda yayımlanmış Avengers %22,46, gte-kNN
  %25,02, gte-başlık %41,90. Sorun yalnız Laya'ya özgü değil.
- **Mini-Intelligence v2 (olası).** E07-A'nın ARC-dışarıda checkpoint'i
  (fp32, ~1,58 GB) Modal Volume'unda; yayın kontrolü, boyut ve lisans kararı
  verilmedi. v1 (E06-B) değişmedi.
- **Demo / gösterge paneli.** Ayrı bir fizibilite çalışması yazılıyor; ayrıca
  commit'lenecek.
- **Ek veri (E08 fikri, ertelendi).** Winogrande 1.267, ArenaHard 750,
  LiveMathBench 121 sorgu, 20 adayın hepsiyle diskte.
  *25 Kasım 2026 notu:* artık **E09 fikri** (K27); metin değiştirilmedi.
- **E07 harcaması iki kaynakta farklı.** `modal billing report` 9,08 $ verdi;
  koordinatörün Modal panelinden bildirdiği tutar 9,28 $'dı. 0,20 $'lık farkın
  kaynağı bulunamadı.
- **E08: çalıştırılmayan ikincil kollar.** GraphRouter'ın sabit görev
  ablasyonu (veri kümesi bilgisinin katkısı) ve EmbedLLM ile GraphRouter'ın
  aktarım çalıştırmaları maliyet yüzünden kesildi (Değişiklik 1).
- **E08: iki seçim ızgaranın kenarında.** Adil Avengers k = 128, gte-kNN
  k = 64 seçti. Ön kayıt ızgarayı sabitlediği için ızgara genişletilmedi.
- **E08 harcaması iki kaynakta farklı.** `modal billing report` 18,08 $
  veriyor (Kasım 0,05 $ + Aralık 18,03 $). Koordinatörün Modal panelinden
  okuduğu Aralık tutarı 18,47 $ (depolama dahil olabilir). İkisi de 24 $'ın
  altında.
- **E08: Modal birimleri silinmedi.** `e08-hf` (gte modeli, 30,5 GB)
  koordinatörün onayıyla silinecek. `e08-runs` ve `e08-io` (gömmeler, özel
  girdiler) duruyor.
