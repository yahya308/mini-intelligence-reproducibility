# E08 — Yayımlanmış LLMRouterBench yönlendiricilerinin bizim ortamımızda yeniden çalıştırılması

> **Güncelleme (25 Kasım 2026, gerçek çalıştırmadan önce eklendi):** testler, girdiler, yerel ve Modal duman testleri ve
> tam boyutlu zaman ölçümü yapıldı; bkz. "Duman testleri ve ölçümler". Gerçek çalıştırmalar henüz yapılmadı.
>
> **Güncelleme (27–28 Kasım 2026, gerçek çalıştırmadan önce):** bağımsız denetim (engelleyici bulgu yok) ve öğrencinin
> onayıyla **Değişiklik 1**: EmbedLLM'in tam aynı sonucu veren hızlı yolu, EmbedLLM ve GraphRouter'ın Modal'da
> paralel çalıştırılması, 20 $ bütçe sınırı, dört kesinti. Bkz. "Ön kayıt" altındaki "Değişiklik 1" ile "Süre ve
> maliyet (Değişiklik 1)".

> **Güncelleme (5 Aralık 2026): gerçek çalıştırmalar bitti.** Üç yönlendirici de Table 11'i ±1 puan içinde
> yeniden üretti. Adil kolda E07-A, Avengers ve EmbedLLM ile aynı düzeyde (fark gösterilemedi), GraphRouter'dan
> sağlam biçimde iyi. Ayrıntılar "Sonuçlar (5 Aralık 2026)" bölümünde. Aşağıdaki ön kayıt metni değiştirilmedi.

> **Durum: önceden kayıt (preregistration).** Bu belge, kod ve testlerle birlikte, hiçbir gerçek çalıştırmadan
> (gömme işi, yönlendirici çalıştırmaları, değerlendirme) önce commit'lendi. Yalnız birim testleri, yerel duman
> testi (rastgele "yerine geçen" gömmelerle), tam boyutlu bir zaman ölçümü ve Modal'da 50 metinlik bir gömme duman
> testi yapılır; sonuçları [çalışma günlüğündedir](CALISMA_GUNLUGU.md). **Sonuçlar: çalıştırılmadı.**

## Amaç

E07-A (Laya kodlayıcısının tam fine-tuning'i, %70,78 / %72,40) LLMRouterBench makalesinin Table 11'indeki
yönlendiricilerle şimdiye kadar yalnız **yayımlanan sayılar** üzerinden karşılaştırıldı (K26,
[karşılaştırılabilirlik notu](../../notes/LLMROUTERBENCH_KARSILASTIRILABILIRLIK.md)). O kıyasın üç zayıf yanı var:
yönlendiriciler bizde çalıştırılmadı, sorgu bazlı çıktıları olmadığı için eşleştirilmiş test yapılamıyor ve dört
değer test kümesinde seçilmiş (†).

E08 ucuz üç yönlendiriciyi (Avengers, EmbedLLM, GraphRouter) **aynı veri, aynı bölmeler ve aynı ortamda** iki kolda
yeniden çalıştırır:

- **(a) Replikasyon kolu:** makalenin yaptığı gibi (resmî adaptörlerin mantığı, makalenin ayarları, testte tepe
  değer seçimi). Soru: kurulumumuz Table 11'i yeniden üretiyor mu?
- **(b) Adil kol:** E07-A ile aynı bilgi kuralı (eğitim yalnız fit satırlarında, bütün seçimler yalnız iç
  doğrulamada, test bir kez). Soru: aynı protokolde E07-A bu yönlendiricilerden iyi mi?

Ayrıca iki kontrol (gte-kNN, donuk gte gömmeleri üzerinde E06/E07 başarı başlığı) "fark gömmeden mi, yönlendiriciden
mi geliyor?" sorusunu ayırır. RouterDC ve MODEL-SAT çalıştırılmaz (maliyet ≈ 150–2.500 $); yayımlanan değerleriyle (†)
ve bir notla raporlanır. Fizibilite çalışması: [FIZIBILITE.md](FIZIBILITE.md) (24 Kasım 2026; öğrenci planı onayladı).

## Ön kayıt (25 Kasım 2026)

Aşağıdaki protokol koordinatörün ilettiği, öğrencinin onayladığı plandır. "Uygulama kararları" alt bölümü planın açık
bıraktığı yerleri, herhangi bir sonuç görülmeden önce, sabitler.

### 1. Girdiler: tek kaynak

- **Girdi dosyası:** `07_deep_finetune_long_context/inputs/e07_inputs.json.xz` (Git'te değil, özel). Her aşama
  dosyayı E07'nin `datasource.load_context`'iyle okur (E06'nın kayıtlı anahtar, sonuç matrisi ve yedi çalıştırmanın
  indis özetleriyle denetlenir) ve sıkıştırılmamış JSON'un SHA-256'sını E07'nin
  `results/inputs_manifest.json`'ıyla karşılaştırır (`724f578e…`; xz `b10639fa…`). 12.653 kayıt (11.481 + ARC 1.172),
  20 ikili sonuç, yedi çalıştırmanın train/test/fit/doğrulama indisleri (E06 `inner_partition`, %15, tam prompt
  metnine göre gruplu).
- **Maliyet (yalnız GraphRouter):** GraphRouter'ın kenar özellikleri [fayda, maliyet, skor]'dur. Girdi dosyasında
  maliyet yok; `bench_costs.py` maliyetleri E06'nın okuduğu yerel sonuç dosyalarından (`data/`) okur, benchmark
  yükleyicisinin dosya seçme kuralını uygular, her kaydın skorunu E07 sonuç matrisiyle karşılaştırır ve her dosyada
  kayıtların artan indis sırasında olduğunu denetler. Çıktı `inputs/e08_costs.npz` (Git'te değil), özet
  `results/costs_manifest.json`.
- **E07-A'nın sorgu bazlı skorları:** E07 `artifacts/routes.csv.gz` (`D423_raw_*`), E07'nin `run_info_eval.json`'daki
  SHA-256'sıyla ve sonuç matrisiyle denetlenir. E07-A yeniden çalıştırılmaz.

### 2. Gömmeler

- **Model:** `Alibaba-NLP/gte-Qwen2-7B-instruct`, revizyon `a8d08b36ada9cacfe34c4d6f80957772a025daf2`. Dosyalar
  indirildikten sonra Hub'ın SHA-256 (LFS) ve git blob kimlikleriyle denetlenir.
- **Yol (birincil varyant):** model kartındaki resmî sentence-transformers yolu: Transformer (uzak kod
  `modeling_qwen.Qwen2Model`, `is_causal=False` = çift yönlü dikkat, SDPA) → son token havuzlama (eklenen EOS
  tokenı) → L2 normalizasyon; **talimat öneki yok** (benchmark API'ye ham metin gönderir); kırpma yok
  (`max_seq_length` 32.768; en uzun metnimiz ≈ 3 bin token); ağırlıklar bfloat16'ya çevrilir. Modal imajında model
  kartının test edildiği sürümler sabitlenir: sentence-transformers 2.7.0, transformers 4.41.2, torch 2.3.1 (cu121),
  Python 3.11 (uzak kod transformers 5.x'te değişen iç API'leri kullanır).
- **Donanım:** Modal, NVIDIA L40S. Model (30,5 GB, F32 safetensors) yalnız CPU kullanan bir fonksiyonla bir Modal
  Volume'una (`e08-hf`) indirilir; indirme için GPU parası ödenmez. Gömme işi `modal deploy` + `spawn` ile başlatılır
  (E07 dersi: `modal run --detach` ile başlatılan düzenleyici istemci kapanınca iptal edildi).
- **Metinler:** yedi çalıştırmanın bütün farklı prompt'ları (12.639) + GraphRouter'ın 20 model, 16 görev (15 + ARC)
  ve 1 sabit görev açıklaması = **12.676 metin**. Liste `--stage texts` ile kurulur (`inputs/e08_texts.jsonl.xz`, Git'te
  değil; özet `results/texts_manifest.json`). Batch'ler uzunluğa göre sıralı, en çok 16.384 dolgulu tokenlık
  (en çok 64 metin).
- **Duyarlılık denetimi (500 metin):** en uzun 50 prompt + 450 rastgele metin (tohum 0) dört ayarla gömülür:
  bf16 uzunluk sıralı batch'ler (birincil ayar), bf16 karışık batch düzeni, bf16 nedensel (causal) dikkat, fp32.
  Birincil ayara göre kosinüs benzerliği (en küçük, %1'lik, ortalama), en yakın komşu uyumu ve k-means (k = 16)
  uyumu (ARI; birincil merkezlere atama uyumu) raporlanır. Betimseldir; hiçbir seçimi değiştirmez.
- **İkinci varyant kuralı:** Avengers replikasyonu toleransın dışında kalırsa (5 seed ortalaması Dataset-Avg, kodun
  kendi ölçüsüyle, Table 11'den 1,0 puandan fazla uzaksa), **nedensel dikkatli bf16 varyantı** bir kez hesaplanır ve
  üç yönlendiricinin replikasyon kolu bu varyantla da çalıştırılır. İki varyant da raporlanır. Adil kol, kontroller
  ve birincil kıyaslar her durumda birincil varyantla yapılır. Not: bu kural baselinelerin girdisini test sonucuna
  bakarak değiştirmek olur; önceden yazıldığı ve baselinelerin lehine olduğu için kabul edildi (FIZIBILITE 2.5).
- **Bütçe:** Modal'da en çok **5 $** (tahmin 1–2 $). Gerçek maliyet `modal billing report` ile kaydedilir. Model
  Volume'u (30,5 GB, ayda GiB başına 0,09 $) gömmeler alındıktan sonra silinir.
- **Saklama:** gömmeler (`embeddings.npy`, float32 12.676 × 3.584, ≈ 182 MB) Git'e girmez:
  `.cache/embeddings/<ad>/` (gitignored) ve Modal Volume `e08-io`. Git'e manifest girer:
  `results/embedding_manifest_<ad>.json` (dosyanın ve dizinin SHA-256'sı, metin listesi özeti, norm denetimi, Modal
  imajının paket listesi, GPU, süre).

### 3. Yönlendiriciler: iki kol

Benchmark kodu (`external/LLMRouterBench`, alt modül `c77cb05`) **değiştirilmez**; her şey sarmalayıcılarla yapılır
(bkz. "Uygulama"). Bütün çalıştırmalar yerel RTX 4070 Laptop'ta (Avengers ve kontroller CPU'da).

#### (a) Replikasyon kolu: makalenin yaptığı gibi (5 resmî bölme)

- Resmî adaptörlerin mantığı, %70/%30 resmî bölmeler (42, 999, 2024, 2025, 3407; girdi dosyasının train/test
  indisleri = `split_by_dataset_then_prompt(0.7)`), prompt düzeyi (adaptörler aynı veri kümesindeki aynı metni tek
  sorguya indirir; skor "son kayıt kazanır" kuralıyla), seçim makaledeki gibi **testte**.
- **Avengers** (`simple_cluster_router.py`): k = 64 (makale Ek B.3), top_k = 1, β = 9, max_router = 1, k-means
  `random_state` = bölme seed'i, `n_init` 10. Kodda seçim adımı yok.
- **EmbedLLM** (`mf.py`, `TextMF`): batch 32.768 (makale), 512 epoch, lr 1e-4, alpha 0,05, weight decay 1e-5 (kod),
  `--model-num 20`, seed 42 (kod). Gömme boyutu **1.024 birincil** (kod varsayılanı), **3.584 ikincil** (makalenin
  "≈12 M eğitilen parametre"siyle tutar). Raporlanan: kodun test tepesi (`best/dataset_avg_accuracy`) ve son epoch.
- **GraphRouter** (`graph_nn.py`, `multi_task_graph_router.py`): "Performance First", **10.000 epoch** (makale),
  `llm_num: 20`, diğerleri `configs/config.yaml` (seed 1881, lr 3e-4, wd 1e-4, `embedding_dim` 8, 32 maskeli geçiş,
  `train_mask_rate` 0,5). Model ve görev açıklamaları bizim yazdığımız, önceden kaydedilen
  [`graphrouter_descriptions.yaml`](graphrouter_descriptions.yaml) dosyasındandır (model kartlarından birer cümle,
  sonuç yok; aime, gpqa, livecodebench, mmlupro görevleri benchmark'ın `adaptor_config.yaml`'ından birebir).
  Raporlanan: kodun en iyi test checkpoint'i ve son epoch.
- **Tolerans** (Table 11 Dataset-Avg'sine göre, 5 seed ortalaması, kodun kendi ölçüsü): **≤ 1,0 puan "yeniden
  üretildi", 1–2 puan "kısmen", > 2 puan "üretilemedi".** EmbedLLM ve GraphRouter için tepe (makalenin seçimi),
  Avengers için tek değer kullanılır. Table 11'in 15 veri kümesi hücresi betimsel olarak karşılaştırılır.
- **Sıra:** Önce Avengers çalıştırılır (testte seçim içermeyen tek yönlendirici: gömme hattının kapı denetimi).
- **İki ölçü:** kodun kendi prompt düzeyi ölçüsü ve kayıt düzeyine geri eşlenmiş ölçü (her kayıt kendi prompt'unun
  seçtiği modelin kendi skorunu alır). İkisi de raporlanır.

#### (b) Adil kol: aynı bilgi (7 çalıştırma)

- Eğitim **yalnız fit** satırlarında, bütün seçimler **yalnız iç doğrulama** satırlarında (E07 ile aynı iç bölme),
  test **bir kez**. Birim: kayıt (11.481 kaydın test kısımları + iki aktarım çalıştırması); tekrar eden prompt'lar
  E07'deki gibi ayrı satırdır.
- **Hiperparametre bütçesi E07'nin aynısı:** küçük ızgaralar yalnız seed 42'nin doğrulamasında seçilir, sonra bütün
  çalıştırmalarda sabit kalır; epoch/checkpoint seçimi her çalıştırmada kendi doğrulamasında yapılır.
  - Avengers: k ∈ {16, 32, 64, 128} × top_k ∈ {1, 3}, β = 9.
  - EmbedLLM: boyut ∈ {1.024, 3.584} × lr ∈ {1e-4, 1e-3}; batch 32.768, en çok 512 epoch.
  - GraphRouter: makale ayarları, ızgara yok; checkpoint doğrulamada seçilir.
- **Seçim ölçütü** her yönlendiricinin kendi ölçütüdür, doğrulamada hesaplanır: Avengers ve EmbedLLM'de Dataset-Avg,
  GraphRouter'da seçilen modelin ortalama skoru (kodun `test_result_for_ckpt`'si). E07-A doğrulama BCE'siyle
  seçilmişti; bu fark yöntemin parçasıdır.
- **GraphRouter'ın veri kümesi bilgisi:** ana sonuç makaledeki gibidir: her sorgu düğümüne veri kümesinin görev
  açıklamasının gömmesi eklenir; yani GraphRouter test anında sorgunun **hangi veri kümesinden geldiğini bilir**
  (E07-A, Avengers ve EmbedLLM bilmez). **Ablasyon (ikincil):** bütün sorgulara tek bir sabit görev metninin vektörü
  verilir (`constant_task`); 7 çalıştırma, adil kolda.

### 4. Kontroller (bizim; yayımlanmış yönlendirici değil)

- **gte-kNN:** kosinüs benzerliği, k ∈ {8, 16, 32, 64} seed 42 doğrulamasında seçilir (eşitlikte küçük k), başarı
  tahmini = komşuların ortalama doğruluğu; eşitlikte fit kümesinde daha başarılı model (E05 kuralı). Komşular yalnız
  fit satırlarından.
- **gte-başlık:** E06/E07'nin 20 çıkışlı başarı başlığı (LayerNorm → 128 → GELU → dropout 0,1 → 20), donuk gte
  gömmeleri üzerinde, E06-A tarifiyle (`train.fit_arm("A")` değiştirilmeden: 16 epoch, batch 128, lr 1e-3, wd 0,01,
  en iyi doğrulama BCE'si). Ham yönlendirme (en yüksek olasılık), E07-A gibi.

### 5. Çalıştırmalar

| Kol | Yönlendirici | Çalıştırma |
|---|---|---|
| Replikasyon | Avengers; EmbedLLM d1024 ve d3584; GraphRouter | 5 resmî bölme (+ seed 42'nin bir tekrarı: gürültü tabanı) |
| Adil | Avengers, EmbedLLM, GraphRouter, GraphRouter-sabit-görev | 5 resmî bölme + LiveCodeBench dışarıda + ARC dışarıda |
| Kontrol | gte-kNN, gte-başlık | aynı 7 çalıştırma |

### 6. Ölçüler ve kıyaslar

- Sample-Avg ve Dataset-Avg (beş resmî bölmenin ortalaması ± SS, ddof = 0, E07 gibi); veri kümesi bazında;
  aktarım (tek veri kümesi).
- **Birincil kıyaslar:** E07-A − Avengers, E07-A − EmbedLLM, E07-A − GraphRouter (adil kol). **Dataset-Avg birincil**,
  Sample-Avg ikincil. Her bölmede eşleştirilmiş %95 bootstrap aralığı: E07'nin `scoring.paired_ci`'si aynen
  (B = 2.000, tohum 0, birim kayıt; Dataset-Avg aralığı veri kümesine göre katmanlı).
- **"Sağlam":** %95 aralık 0'ı aynı yönde **en az 3/5 bölmede** dışlar (E07 `summarize_pairs`).
- **İkincil kıyaslar (betimsel):**
  - test tepesi iyimserliği: (i) replikasyonda tepe − son epoch (kodun ölçüsü); (ii) replikasyon (tepe ve son,
    kayıt düzeyi) − adil kol, aynı test satırlarında eşleştirilmiş;
  - E07-A − gte-başlık (kendi kodlayıcımızın fine-tuning'i donuk 7B gömmeyi geçiyor mu?), E07-A − gte-kNN;
  - kontroller − Best Single (dış eğitim kümesinin en iyi modeli);
  - GraphRouter − GraphRouter-sabit-görev (veri kümesi bilgisinin katkısı);
  - aktarım çalıştırmalarında E07-A − X ve X − Best Single.
- RouterDC ve MODEL-SAT çalıştırılmaz; Table 11 değerleri (†) ve maliyet notuyla verilir.

### 7. Tez ifadesi kuralı (önceden kayıtlı)

Tezde "E07-A, X'ten daha iyi" ancak E07-A − X kıyası **Dataset-Avg'de sağlam** ise yazılır. Değilse "aynı düzeyde"
ya da "fark gösterilemedi" denir. (`summary.json` `primary_wording`.)

### 8. Uygulama kararları (planın açık bıraktığı yerler; sonuç görülmeden sabitlendi)

1. **EmbedLLM'in değerlendirme gürültüsü.** Resmî değerlendirici `net(models, prompts)`'u `test_mode` olmadan çağırır
   (`mf.py` 162); yani eğitimdeki girdi gürültüsü (alpha = 0,05) değerlendirmede de eklenir ve her epoch'un test
   ölçümü rastgeledir. Replikasyon kolu bunu aynen korur (tepe bu gürültülü ölçümlerin en büyüğüdür). Adil kolda
   epoch seçimi de kodun aynı değerlendiricisiyle (doğrulamada) yapılır; **test yönlendirmesi gürültüsüzdür**
   (`test_mode=True`, modelin kendi çıkarım yolu, `mf.py` 57–60). Replikasyon kolu ayrıca tepe ve son durumun
   gürültüsüz test yönlendirmesini betimsel olarak verir.
2. **Replikasyon hükmünün ölçüsü** kodun kendi prompt düzeyi Dataset-Avg'sidir (makalenin sayıları da odur);
   kayıt düzeyi ölçü yanında verilir.
3. **Izgara eşitlik kuralları:** Avengers küçük k, sonra küçük top_k; EmbedLLM küçük boyut, sonra küçük lr; gte-kNN
   küçük k. EmbedLLM ızgara ölçütü doğrulamadaki tepe Dataset-Avg'dir (kodun ölçütü).
4. **Seed 42 çalıştırmasının yeniden kullanımı (adil EmbedLLM):** seçilen ızgara noktasının seed 42 eğitimi ana
   seed 42 çalıştırmasıdır (yeniden eğitilmez; seçilen durumun SHA-256'sı denetlenir). Izgara aşaması test
   satırlarına hiç dokunmaz (bkz. testler).
5. **Maskeleme:** adil kolun ve kontrollerin seçim ve eğitim kodu yalnız, fit ve doğrulama dışındaki satırların
   sonuçları NaN yapılmış bir kopyayı görür (seçim aşamalarında test prompt'ları da boşaltılır). Test satırlarının
   skoru yalnız değerlendirmede, gerçek sonuç matrisinden hesaplanır.
6. **GraphRouter adil kolu:** mesaj geçişi yalnız fit kenarlarında; seçim doğrulama kenarlarında (`data_for_test` :=
   doğrulama verisi); maliyet normalizasyonu fit satırlarından (replikasyonda adaptör gibi bütün satırlardan). Test
   sorgu düğümleri grafta kalır ama hiçbir kenarı görünmez (yöntem transdüktif; özellikleri BatchNorm
   istatistiklerine girer). Seçilen checkpoint test kenarlarını bir kez tahmin eder.
7. **Belirlenimcilik:** GPU aşamalarında `torch.use_deterministic_algorithms(True, warn_only=True)`; PyTorch'un
   deterministik çekirdeği olmayan işlemler (ör. PyG scatter) uyarı verir ve bit düzeyinde tekrarlanmayabilir.
   Bu yüzden replikasyon kolunda seed 42 bir kez tekrarlanır (Avengers, EmbedLLM d1024, GraphRouter) ve iki
   çalıştırmanın farkı "gürültü tabanı" olarak raporlanır. Avengers ve kontroller CPU'da çalışır.
8. **Prompt birleştirme ve sıra:** adaptörlerin "son kayıt kazanır" kuralı ve model sırasına bağlı eşitlik
   kırmaları, benchmark yükleyicisinin yazarların Linux makinesinde vereceği sırayla (veri kümesi, bölme, model;
   dosyada artan kayıt indisi) üretilir.

### Değişiklik 1 (27 Kasım 2026, gerçek çalıştırmadan önce)

Bağımsız denetimden (engelleyici bulgu yok) ve tam boyutlu zaman ölçümünden (yerel GPU'da ≈ 50–53 saat) sonra,
öğrencinin onayıyla (seçenek A) ön kayda eklenen değişiklik. Yukarıdaki metin değiştirilmedi; bu bölüm, herhangi bir
gerçek gömme ya da yönlendirici çalıştırmasından önce commit'lendi.

1. **S1 — EmbedLLM'in tam aynı sonucu veren hızlı yolu.** `mf.py`'nin değerlendiricisi (`evaluator_router`) ve
   karıştırılmayan eğitim DataLoader'ı, aynı sayıları üreten iki eşdeğerle değiştirilir (`embedllm_fast.py`;
   prototip denetçinin):
   - Değerlendirici her sorgu için `TextMF.forward`'un yaptığı işlemleri aynı fonksiyonel çağrılarla ve aynı
     [20] satırlık şekillerle yapar. Böylece çekirdekler, logit'ler ve CUDA RNG çekişleri aynıdır. Sorgu başına GPU'ya
     dört kopya ve üç–dört eşitleme yerine bir kopya yapılır; seçimler fonksiyonun kendisinden alınır (forward hook
     gerekmez).
   - Eğitim yükleyicisi aynı ardışık dilimleri verir. Değerlendirici ve yükleyici ayrıca DataLoader'ın her
     iterasyonda çektiği CPU RNG değerini de aynen çeker.
   - Tek bir GEMM'e toplanmış sürüm bit düzeyinde aynı değildir; **kullanılmaz.**
   - `test_e08_embedllm_fast.py`, gerçek seed-42 satırlarında (rastgele gömmelerle) CUDA'da, deterministik kipte
     resmî yolla karşılaştırır: d1024 4 epoch, d3584 2 epoch; her değerlendirici çağrısından sonra metrikler,
     doğruluk sözlüğü, CPU ve CUDA RNG durumu; sonda izleyici ve en iyi/son durum sözlükleri bit düzeyinde. Test
     gerçek çalıştırmalardan önce Modal'ın GPU türünde bir kez daha çalıştırılır.
   - Ayrıca `mf.py`'nin betik olarak (`runpy`) çalıştırılmasının `run_mf` ile aynı olduğunu bir test gösterir
     (denetim S6).
2. **Donanım: Modal.**
   - EmbedLLM ve GraphRouter Modal'da paralel kaplarda çalışır: deploy + spawn, bilgisayardan bağımsız.
   - Her yönlendirici için tek bir GPU türü, kısa bir ölçümle (L4 ya da L40S; ≤ 0,5 $) ve çalıştırma başına
     maliyete göre seçilir.
   - Kaplar: EmbedLLM'de bir kapta iki çalıştırma (4 CPU, 16 GiB), GraphRouter'da bir çalıştırma.
   - Avengers ve kontroller yerelde kalır.
   - Kaynak, temiz bir commit'in Git nesnelerinden kurulan bir arşivle gider; kapta her dosyanın git blob kimliği
     yeniden hesaplanır, özel girdiler (E07 girdi dosyası, maliyet matrisi, tiktoken dosyası) commit'in
     manifestleriyle denetlenir.
   - Yerelde (Windows) ve Modal'da (Linux) üretilen çalıştırmalar aynı tarifi kullanır; GPU adı her kayıtta yazılıdır.
3. **Bütçe üst sınırı: E08'in bütün Modal işleri için 20 $** (gömme + ölçüm + çalıştırmalar). Başlatıcı tahmini
   gösterir; tahmin (× 1,10), sınırdan o ana kadar harcananı (`modal billing report`) düştükten sonra kalan tutarı
   aşıyorsa başlatmayı reddeder.
4. **Kesintiler** (her biri sonuçlarda maliyet gerekçesiyle "çalıştırılmadı" olarak yazılır):
   - (1) EmbedLLM d1024 ve GraphRouter'ın seed 42 tekrarları; yerlerine 300 epoch'luk bit düzeyinde belirlenimcilik
     denetimi gelir (aynı replikasyon çalıştırması iki kez; seçimler, epoch geçmişi ve durumlar aynı olmalı). Avengers
     tekrarı kalır.
   - (2) GraphRouter'ın sabit görev vektörü ablasyonu.
   - (3) EmbedLLM d3584 replikasyonu. Seed 42 adil ızgarası d3584'ü yine eğitir.
   - (4) EmbedLLM ve GraphRouter'ın adil kol aktarım çalıştırmaları (LiveCodeBench ve ARC dışarıda). Avengers ve
     kontroller yerel ve ucuz oldukları için aktarım çalıştırmalarını korur.
5. **Asla kesilmeyecekler:**
   - Avengers, EmbedLLM d1024 ve GraphRouter'ın 5 seed'lik replikasyonu;
   - üç yönlendiricinin 5 resmî bölmede adil kolu ve EmbedLLM'in seed 42 ızgarası;
   - kontroller.
6. **Avengers kapısı** artık yalnız nedensel dikkat varyantının gömülüp gömülmeyeceğine karar verir. Birincil
   çalıştırmalar kapıyı beklemeden paralel başlayabilir.
7. **Boşluk (denetim S1-emb).** sentence-transformers 2.7.0 her metnin baştaki ve sondaki boşluklarını siler
   (`Transformer.tokenize`: `str(s).strip()`); birincil gömmeler `text.strip()` metinlerinindir, ham metnin değil.
   - 12.676 metnin 3.194'ünde dış boşluk var; silindikten sonra iki metin çakışmıyor.
   - Modal duman testindeki 0,9974 kosinüs bf16'dan değil, bu silmeden geliyordu: elle yol ham metni, ST yolu
     silinmiş metni gömdü; o üç metinden yalnız en uzunu "\n" ile bitiyordu.
   - Gömme işi token sayılarını ve batch'leri artık silinmiş metinler üzerinde hesaplar.
   - Duyarlılık işine beşinci ayar eklendi: "ham metin, elle yol" (model kartının yolu, silme yok).
8. **Dikkat kipi ön denetimi (denetim S2).** transformers 4.41, dolgusuz bir batch'te SDPA'ya maske vermez; SDPA o
   zaman yalnız kendi `is_causal` argümanı doğruysa nedensel çalışır.
   - Gömme ve duyarlılık işleri önce, Modal'daki `modeling_qwen.py`'de `is_causal` satırlarını kaydeder.
   - Sonra bir metni tek başına (dolgusuz), dolgulu bir batch içinde ve `is_causal=True` ile gömer. Birincil ayar,
     tek başına ile dolgulu aynıysa ve nedenselden açıkça farklıysa çift yönlü sayılır. Değilse dikkat açık (eager)
     kipe alınıp yeniden denenir; yine geçmezse iş durur.
   - Önceden indirilmiş kopyaya göre uzak kod SDPA'ya forward argümanını geçiriyor
     (`is_causal=is_causal and attention_mask is None and q_len > 1`; `Qwen2Model.forward` varsayılanı `False`),
     yani sorun beklenmiyor.
   - Ön denetim, gerçek gömme işinin kendisinde çalışır.
9. **Diğer denetim düzeltmeleri:**
   - S3: süreci (pid) artık çalışmayan kilit dosyası bayat sayılıp silinir; pid'i okunamayan kilit asla otomatik
     silinmez (elle: `Remove-Item $env:TEMP/gpu_heavy.lock`).
   - S4: `run_e08.py` (maskeleme, seçim kuralları, prompt → kayıt eşlemesi), `embedllm_fast.py` ve `bench_costs.py`
     yapılandırma özetine girer.
   - S5: aktarım dahil her çalıştırmada yönlendiriciler için de "X − Best Single" hesaplanır (ön kayıt 6).
   - Küçük düzeltmeler: `fair` ve `controls` birincil olmayan gömmeyi reddeder; `load_table` `meta.json`'ın SHA-256'sını
     da denetler; tiktoken'ın cl100k_base dosyası yerel önbellekten `.cache/tiktoken`'a kopyalanır ve Modal'a
     özel girdi olarak gider (hiçbir aşama indirmez).
   - EmbedLLM'in seed 42 adil ızgarası dört bağımsız işe bölündü; seçim, dört nokta bitince yapılır.

### Değişiklik 2 (4 Aralık 2026, gerçek çalıştırmadan önce)

- **Bütçe üst sınırı 20 $'dan 24 $'a çıkar** (E08'in bütün Modal işleri: gömme + ölçüm + çalıştırmalar). Gerekçe:
  Modal ölçümünden (`results/modal_benchmark.json`) sonra `modal_launch.py plan` iki fazın çalıştırmalarını 19,84 $
  (çalıştırma başına %15 pay dahil) tahmin etti; harcanan 0,45 $, uzak S1 testi ≈ 0,10 $ ve gömmeler ≈ 1,0 $ ile
  öngörülen toplam ≈ 21,4 $ oldu ve 20 $'lık sınırı aştı (başlatıcının koruması reddederdi).
- **Öğrenci bunu 4 Aralık 2026'da onayladı** (seçenek D); aylık ücretsiz Modal kredisinin kullanılmasına da izin
  verdi.
- **Donanım değişmez:** ölçümün çalıştırma başına maliyete göre seçtiği gibi iki yönlendirici de NVIDIA L4'te çalışır.
  Ölçüm (saniye/epoch): GraphRouter L4 0,41, L40S 0,23; EmbedLLM tek süreç L4 4,22, L40S 1,86; kap başına iki süreç
  L4 4,16, L40S 2,27. Tahmini maliyet: GraphRouter çalıştırma başına L4'te ≈ 1,08 $, L40S'te ≈ 1,32 $; EmbedLLM
  çalıştırma başına L4'te ≈ 0,33 $, L40S'te ≈ 0,37 $.
- **Başka hiçbir şey değişmez** (protokol, kesintiler, kod; yalnız başlatıcının sınır sabiti 24 $ olur).

## Sonuçlar (5 Aralık 2026)

Bütün çalıştırmalar ön kayıttaki gibi (Değişiklik 1 ve 2 dahil) yapıldı. Sayılar `results/summary.json` ve
`results/tables.md`'den alındı: değerlendirme `run_e08.py --stage eval`, commit `36ea5a5`, temiz ağaç
(`results/run_info_eval.json`). Birim: 11.481 kaydın test kısımları (kayıt düzeyi). Değerler beş resmî bölmenin
ortalaması ± SS'dir (ddof = 0), %. E07-A, E07'nin kayıtlı sorgu bazlı seçimleridir (D423, `routes.csv.gz`). Aralıklar
eşleştirilmiş %95 bootstrap aralığıdır (B = 2.000, tohum 0). "Sağlam": aralık 0'ı aynı yönde en az 3/5 bölmede
dışlar.

### Kısa sonuç

- **Replikasyon:** üç yönlendirici de Table 11'i ±1,0 puan içinde yeniden üretti:
  - Avengers: +0,11;
  - EmbedLLM: +0,59;
  - GraphRouter: +0,61.

  Gömme hattımız, adaptör mantığı ve bölmeler makaleninkilerle uyumlu.
- **Adil kol, birincil kıyaslar** (Dataset-Avg; önceden kayıtlı ifade kuralı, bölüm 7):

  | Kıyas | Fark (puan) | Aralığı 0'ı dışlayan bölme | Kurala göre ifade |
  |---|---:|---:|---|
  | E07-A − Avengers | +0,66 | 1/5 | **"aynı düzeyde / fark gösterilemedi"** |
  | E07-A − EmbedLLM | +0,55 | 0/5 | **"aynı düzeyde / fark gösterilemedi"** |
  | E07-A − GraphRouter | +2,70 | 4/5 | **"E07-A daha iyi (Dataset-Avg'de sağlam)"** |

- **Test tepesi seçimi:** GraphRouter'ın test tepesi, doğrulamada seçilen adil kolundan sağlam biçimde iyi (+1,19
  puan). Makalenin GraphRouter değeri bu seçim yüzünden ≈ 1 puan iyimserdir. Avengers'ta ve EmbedLLM'in tepesinde
  böyle bir fark yok. EmbedLLM'in tepe ile son epoch arasındaki +3,0 puanlık farkı gürültülü değerlendiriciden
  gelir; aşırı öğrenmeden gelmez.
- **Kontroller:** donuk gte gömmesi üzerindeki kNN (71,82) Avengers ve EmbedLLM ile aynı düzeyde.
  - E07-A − gte-başlık Dataset-Avg'de +1,57 puan ama sağlam değil (2/5); Sample-Avg'de +1,46 puan ve sağlam (3/5).
  - Bütün yönlendiriciler ve kontroller Best Single'ı sağlam biçimde geçiyor.
- **Maliyet:** Modal hesaplaması toplam 18,08 $ (sınır 24 $).

### 1. Replikasyon kolu: Table 11 ile karşılaştırma

Değer, kodun kendi prompt düzeyi Dataset-Avg'sidir ve beş seed'in ortalamasıdır. EmbedLLM ve GraphRouter'da
makalenin seçimi olan test tepesi kullanılır; Avengers'ta tek bir değer vardır. Hüküm ön kayıttaki toleransa göredir.

| Yönlendirici | Table 11 | Bizde (kodun ölçüsü) | Fark | Hüküm | Kayıt düzeyi | Son epoch (kodun ölçüsü) |
|---|---:|---:|---:|---|---:|---:|
| Avengers (k 64, top_k 1) | 71,94 | 72,05 ± 0,74 | +0,11 | **yeniden üretildi** | 72,05 | — |
| EmbedLLM (d1024, test tepesi) | 71,24 | 71,83 ± 0,76 | +0,59 | **yeniden üretildi** | 71,83 | 68,81 |
| GraphRouter (test tepesi) | 70,29 | 70,90 ± 0,76 | +0,61 | **yeniden üretildi** | 70,90 | 68,04 |

- **Avengers seed başına:** 70,92, 71,44, 72,69, 72,36 ve 72,84. Kapı geçildi; ikinci varyant kuralı (nedensel
  gömmeler) tetiklenmedi. Bütün kollarda birincil gömmeler kullanıldı.
- **Veri kümesi hücreleri** (betimsel, her yönlendirici için 15 hücre):

  | Yönlendirici | ±1 puan içinde | ±2 puan içinde | En büyük sapmalar |
  |---|---:|---:|---|
  | Avengers | 11/15 | 15/15 | meld −1,68 |
  | EmbedLLM | 3/15 | 10/15 | aime −3,33, medqa +2,83, mmlupro +2,33, gpqa −2,33 |
  | GraphRouter | 8/15 | 12/15 | mbpp +7,65, aime −4,45, medqa +3,14 |

  Ortalama tutuyor; tek tek hücreler, özellikle GraphRouter'ın mbpp hücresi, daha çok sapıyor.

### 2. Adil kol (aynı bilgi kuralı; test bir kez)

Seçimler yalnız seed 42'nin doğrulamasında yapıldı ve sonra bütün çalıştırmalarda sabit kaldı
(`results/selection/`):

- **Avengers:** k = 128, top_k = 3 (doğrulama Dataset-Avg 76,30). Bu ızgaranın kenarıdır; kural gereği ızgara
  genişletilmedi.
- **EmbedLLM:** boyut 3.584, lr 1e-3 (75,43). Diğer noktalar: d1024/1e-4 75,10, d1024/1e-3 74,70, d3584/1e-4 74,44.
  Faz 2'deki beş adil çalıştırma bu noktayla yapıldı (`results/phase2_calls.json`). Seed 42 çalıştırması ızgaranın
  kendi seed 42 eğitimidir (uygulama kararı 4).
- **GraphRouter:** makale ayarları kullanıldı; checkpoint her çalıştırmada kendi doğrulamasında seçildi.
- **gte-kNN:** k = 64 (75,62). Bu da ızgaranın kenarıdır.

| Yöntem | Sample-Avg ± SS | Dataset-Avg ± SS |
|---|---:|---:|
| **E07-A (D423, kayıtlı)** | **70,78 ± 0,58** | **72,40 ± 1,06** |
| Avengers · adil | 70,35 ± 1,08 | 71,74 ± 1,69 |
| EmbedLLM · adil | 70,69 ± 0,47 | 71,85 ± 0,61 |
| GraphRouter · adil | 67,95 ± 0,85 | 69,70 ± 0,95 |
| gte-kNN (kontrol) | 70,67 ± 0,81 | 71,82 ± 0,86 |
| gte-başlık (kontrol) | 69,32 ± 0,68 | 70,83 ± 0,92 |
| Best Single (dış eğitim kümesi) | 66,72 ± 0,87 | 68,01 ± 1,08 |

Veri kümesi bazındaki tablo `results/tables.md`'dedir.

### 3. Birincil kıyaslar: E07-A − X (adil kol)

Her hücrede bölmedeki fark (puan) ve köşeli parantez içinde %95 aralığı var. Kalın hücrelerde aralık 0'ı dışlıyor.

| Kıyas | Ölçü | 42 | 999 | 2024 | 2025 | 3407 | Ortalama | 0'ı dışlayan | Sağlam? |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| E07-A − Avengers | **Dataset-Avg** | +0,87 [−0,54; +2,25] | +0,77 [−0,72; +2,27] | −0,64 [−2,23; +0,86] | **+3,49 [+1,44; +5,55]** | −1,18 [−2,68; +0,21] | +0,66 | 1/5 | hayır |
| | Sample-Avg | +0,99 [−0,09; +2,06] | +0,38 [−0,67; +1,45] | −1,04 [−2,09; +0,00] | **+1,54 [+0,49; +2,55]** | +0,26 [−0,72; +1,28] | +0,42 | 1/5 | hayır |
| E07-A − EmbedLLM | **Dataset-Avg** | −0,42 [−2,10; +1,08] | +0,57 [−0,57; +1,80] | +0,97 [−0,48; +2,48] | +1,49 [−0,19; +3,04] | +0,16 [−0,95; +1,20] | +0,55 | 0/5 | hayır |
| | Sample-Avg | −0,41 [−1,33; +0,58] | −0,17 [−1,10; +0,73] | −0,38 [−1,36; +0,58] | +0,96 [−0,09; +1,97] | +0,43 [−0,52; +1,36] | +0,09 | 0/5 | hayır |
| E07-A − GraphRouter | **Dataset-Avg** | +1,47 [−0,13; +2,93] | **+3,70 [+1,87; +5,56]** | **+2,68 [+1,28; +4,07]** | **+4,17 [+2,23; +6,13]** | **+1,49 [+0,44; +2,55]** | +2,70 | 4/5 (+) | **evet (+)** |
| | Sample-Avg | **+2,41 [+1,28; +3,62]** | **+3,42 [+2,20; +4,72]** | **+2,52 [+1,30; +3,59]** | **+3,45 [+2,18; +4,76]** | **+2,32 [+1,30; +3,33]** | +2,82 | 5/5 (+) | **evet (+)** |

**Önceden kayıtlı tez ifadesi** (bölüm 7; `summary.json`, `primary_wording`):

- **E07-A − Avengers:** "aynı düzeyde / fark gösterilemedi".
- **E07-A − EmbedLLM:** "aynı düzeyde / fark gösterilemedi".
- **E07-A − GraphRouter:** "E07-A daha iyi (Dataset-Avg'de sağlam)".

E07-A'nın Dataset-Avg'si (72,40) tablodaki en yüksek değerdir. Yine de Avengers ve EmbedLLM'e karşı fark bölmeden
bölmeye değişiyor ve kurala göre üstünlük yazılamaz. GraphRouter test anında sorgunun hangi veri kümesinden geldiğini
bilir (görev açıklaması), buna rağmen geride kalıyor. Bu bilginin katkısını ölçecek sabit görev ablasyonu
çalıştırılmadı (Değişiklik 1, kesinti 2).

### 4. Test tepesi iyimserliği (ikincil, betimsel)

**(i) Replikasyonda tepe − son epoch** (kodun ölçüsü, Dataset-Avg): EmbedLLM +3,02 puan, GraphRouter +2,85 puan.

EmbedLLM'deki farkın kaynağı değerlendirme gürültüsüdür. Resmî değerlendirici, eğitimdeki girdi gürültüsünü
(alpha 0,05) testte de ekler (uygulama kararı 1). Aynı iki durumun gürültüsüz yönlendirmesi (kayıt düzeyi,
Dataset-Avg) şöyle:

| Durum | Gürültülü (kodun değerlendiricisi) | Gürültüsüz |
|---|---:|---:|
| Tepe | 71,83 | 72,03 |
| Son epoch | 68,81 | 72,17 |

Tepe, gürültülü ölçümlerin en büyüğünü seçiyor; buna rağmen gürültüsüz son durum tepeden biraz daha iyi. Yani
EmbedLLM'in tepe ile son epoch arasındaki farkı aşırı öğrenmeden değil, gürültülü değerlendirmeden geliyor.

**(ii) Replikasyon − adil kol** (kayıt düzeyi; aynı test satırlarında eşleştirilmiş):

| Kıyas | Δ Dataset-Avg | 0'ı dışlayan | Sağlam? | Δ Sample-Avg | 0'ı dışlayan | Sağlam? |
|---|---:|---:|---|---:|---:|---|
| Avengers: replikasyon − adil | +0,31 | 1/5 (+) | hayır | +0,13 | 0/5 | hayır |
| EmbedLLM: tepe − adil | −0,02 | 0/5 | hayır | −1,03 | 1/5 (−) | hayır |
| EmbedLLM: son − adil | −3,04 | 4/5 (−) | evet (−) | −3,44 | 5/5 (−) | evet (−) |
| EmbedLLM: tepe, gürültüsüz − adil | +0,18 | 0/5 | hayır | +0,30 | 0/5 | hayır |
| EmbedLLM: son, gürültüsüz − adil | +0,32 | 0/5 | hayır | +0,38 | 1/5 (+) | hayır |
| **GraphRouter: tepe − adil** | **+1,19** | **3/5 (+)** | **evet (+)** | **+1,11** | **4/5 (+)** | **evet (+)** |
| GraphRouter: son − adil | −1,66 | 1/5 (−) | hayır | −1,43 | 2/5 (−) | hayır |

GraphRouter tepe − adil kıyasının bölmelerdeki Dataset-Avg farkları: +0,62, +1,74, +1,59, +1,62 ve +0,40; 999, 2024
ve 2025'te aralık 0'ı dışlıyor.

Bu kıyasın sınırı: replikasyon kolu adil koldan üç yönden ayrılır:

- testte seçim yapar;
- iç doğrulama satırlarını da eğitimde kullanır;
- kendi hiperparametrelerini kullanır (Avengers k 64/top_k 1, EmbedLLM d1024/lr 1e-4).

Fark bu üçünün toplamıdır. Yine de GraphRouter'da testte seçilen checkpoint, doğrulamada seçilenden sağlam biçimde
iyi; son epoch ise ondan kötü. Makalenin "test tepesi" işareti (†) GraphRouter için ≈ 1 puanlık bir iyimserliğe
karşılık geliyor.

### 5. Kontroller

| Kıyas | Δ Dataset-Avg | 0'ı dışlayan | Sağlam? | Δ Sample-Avg | 0'ı dışlayan | Sağlam? |
|---|---:|---:|---|---:|---:|---|
| E07-A − gte-başlık | +1,57 | 2/5 (+) | hayır | +1,46 | 3/5 (+) | evet (+) |
| E07-A − gte-kNN | +0,59 | 1/5 (+) | hayır | +0,10 | 1/5 (+) | hayır |
| gte-başlık − Best Single | +2,82 | 3/5 (+) | evet (+) | +2,60 | 5/5 (+) | evet (+) |
| gte-kNN − Best Single | +3,80 | 5/5 (+) | evet (+) | +3,95 | 5/5 (+) | evet (+) |
| Avengers · adil − Best Single | +3,73 | 5/5 (+) | evet (+) | +3,64 | 5/5 (+) | evet (+) |
| EmbedLLM · adil − Best Single | +3,84 | 5/5 (+) | evet (+) | +3,97 | 5/5 (+) | evet (+) |
| GraphRouter · adil − Best Single | +1,69 | 5/5 (+) | evet (+) | +1,24 | 4/5 (+) | evet (+) |

E07-A − gte-başlık kıyasının bölmelerdeki Dataset-Avg farkları:

| Bölme | Fark [%95 aralık] |
|---|---|
| 42 | −0,11 [−1,75; +1,53] |
| 999 | **+3,19 [+1,19; +5,36]** |
| 2024 | +1,26 [−0,56; +3,14] |
| 2025 | **+1,83 [+0,21; +3,52]** |
| 3407 | +1,70 [−0,30; +3,63] |

- **gte-başlık:** Laya kodlayıcısının fine-tuning'i (E07-A), aynı başlığın donuk 7B gömme (gte-Qwen2-7B) üzerindeki
  hâlini Dataset-Avg'de sağlam biçimde geçemedi; Sample-Avg'de geçti.
- **gte-kNN:** donuk gömme üzerinde basit bir kNN (71,82) yayımlanmış yönlendiricilerle aynı düzeyde (Avengers 71,74,
  EmbedLLM 71,85). Bu ikisinin başarısının büyük kısmı gömmeden geliyor.

### 6. Aktarım (bir veri kümesi dışarıda; yalnız Avengers ve kontroller)

EmbedLLM ve GraphRouter'ın aktarım çalıştırmaları maliyet yüzünden kesildi (Değişiklik 1, kesinti 4). Tek veri
kümesinde Sample-Avg = Dataset-Avg.

| Yöntem | LiveCodeBench dışarıda | ARC dışarıda |
|---|---:|---:|
| E07-A | 27,87 | 94,03 |
| Avengers · adil | 22,46 | 93,52 |
| gte-kNN | 25,02 | 93,43 |
| gte-başlık | 41,90 | 93,69 |
| Best Single (dış eğitim kümesi) | 67,68 | 93,77 |

| Kıyas [%95 aralık] | LiveCodeBench | ARC |
|---|---:|---:|
| E07-A − Avengers | **+5,40 [+3,98; +7,01]** | +0,51 [−0,26; +1,28] |
| E07-A − gte-kNN | **+2,84 [+1,61; +4,08]** | +0,60 [−0,43; +1,54] |
| E07-A − gte-başlık | **−14,03 [−16,78; −11,37]** | +0,34 [−0,60; +1,28] |
| Avengers − Best Single | **−45,21 [−48,44; −42,09]** | −0,26 [−1,37; +0,85] |
| gte-kNN − Best Single | **−42,65 [−45,88; −39,43]** | −0,34 [−1,28; +0,60] |
| gte-başlık − Best Single | **−25,78 [−28,44; −23,13]** | −0,09 [−0,85; +0,68] |

- **LiveCodeBench dışarıda:** bütün yönlendiriciler Best Single'ın çok altında. E07'deki dağılım dışı başarısızlık
  yayımlanmış yönlendiricide de var. E07-A Avengers'ı ve gte-kNN'i geçiyor; gte-başlık ise E07-A'dan iyi.
- **ARC dışarıda:** hepsi aynı düzeyde.

### 7. Belirlenimcilik ve gürültü tabanı

- **EmbedLLM ve GraphRouter** (Değişiklik 1, kesinti 1'deki seed 42 tekrarlarının yerine): seed 42, 300 epoch, aynı
  kapta iki kez, NVIDIA L4 (`results/determinism_*.json`).
  - Eğitim geçmişi, test satırları, seçimler ve durum dosyalarının SHA-256'sı **bit düzeyinde aynı** çıktı.
  - Gürültü tabanı bu 300 epoch'luk kısımda sıfır. Tam uzunluktaki çalıştırmalar tekrar edilmedi.
- **Avengers** (yerel CPU): seed 42 tekrarı aynı yönlendirmeleri verdi (uyuşma 1,0; Dataset-Avg iki kez 70,92).
  - **Not:** iki çalıştırmanın k-means merkezleri bit düzeyinde aynı değil (CPU'da OpenMP toplama sırası,
    `summary.json` `repeat_noise_floor`: `centers_identical: false`).
  - Merkezlerdeki fark hiçbir yönlendirmeyi değiştirmedi.

### 8. Çalıştırılmayanlar

- **RouterDC ve MODEL-SAT:** maliyet yüzünden çalıştırılmadı; Table 11 değerleri (†) olarak verilir.
- **Değişiklik 1 kesintileri:**
  - EmbedLLM d3584 replikasyonu;
  - GraphRouter sabit görev ablasyonu;
  - EmbedLLM ve GraphRouter'ın seed 42 tekrarları (yerine 7. bölümdeki belirlenimcilik denetimi yapıldı);
  - EmbedLLM ve GraphRouter'ın aktarım çalıştırmaları.

### 9. Süre ve gerçek maliyet

**Zaman çizelgesi** (Modal, 4 Aralık 2026, UTC):

- **16:53:** faz 1 başlatıldı (`ap-LAg60NGLSBSdHJmJlxUpuJ`, 18 çağrı).
- Çalıştırmalar dalgalar hâlinde başladı. Başlatıcı çıktıktan sonra 11 kap çalışıyordu (10 GPU kabı ve izleyici);
  kalanlar sırada bekledi. Çalışma alanının GPU eşzamanlılık sınırı ≈ 10 kap gibi görünüyor (başlangıç saatlerinden
  çıkarım; Modal'dan doğrulanmadı).
- **17:42:** izleyici faz 2'yi kendisi başlattı (5 adil EmbedLLM çalıştırması, ızgara seçimi d3584 / lr 1e-3).
- **19:22:** son çalıştırma bitti. Toplam ≈ 2,5 saat duvar saati, 19,8 çalıştırma saati.

**Sonuç:** 26 çalıştırmanın hepsi `ok`; yeniden deneme yok.

**Çalıştırma süreleri** (L4, saniye):

| Çalıştırma | Süre |
|---|---|
| GraphRouter replikasyonu | 4.410–4.510 |
| GraphRouter adil | 4.100–4.230 |
| EmbedLLM replikasyonu | 1.590–2.210 |
| EmbedLLM ızgarası | 1.400–2.200 |
| EmbedLLM adil | 1.690–3.040 (kapta iki süreç) |
| Belirlenimcilik, EmbedLLM | 2.418 |
| Belirlenimcilik, GraphRouter | 305 |

**Maliyet** (`modal billing report`, yalnız hesaplama; `logs/eval/billing_*_final.json`):

| Kalem | Uygulama | $ |
|---|---|---:|
| 50 metinlik gömme duman testi (24 Kasım) | e08-gte | 0,05 |
| GPU ölçümü (L4 + L40S) | e08-runs, `ap-EUgSyG6Th9dvQlvAyh4kgC` | 0,39 |
| Uzak S1 testi, L4 (yanlış sha'lı ilk deneme 0,001 $ dahil) | e08-runs | 0,10 |
| Gömmeler (ön denetim + birincil + 500 metinlik duyarlılık, L40S) | e08-gte | 0,77 |
| Faz 1 + faz 2 çalıştırmaları (26) | e08-runs, `ap-LAg60NGLSBSdHJmJlxUpuJ` | 16,78 |
| Logların bulutta sıkıştırılması | e08-logs | < 0,01 |
| **Toplam** | | **18,08** |

- **Tahminle kıyas:** başlatıcı çalıştırmalar için 19,84 $ tahmin etmişti (çalıştırma başına %15 pay dahil; paysız
  ≈ 17,3 $); gerçekte 16,78 $ tuttu. Kalemlerin dağılımı: L4 13,12 $, CPU 2,18 $, bellek 1,48 $.
- **Sınırla kıyas:** sınır 24 $ (Değişiklik 2); kalan ≈ 5,9 $.
- **Panodaki değer:** Modal panosunda Aralık ölçülen harcaması 18,47 $ görünüyor (koordinatörün 5 Aralık okuması;
  depolama da girmiş olabilir). Bununla da toplam 24 $'ın altında.

### 10. Beklenmeyenler ve düzeltmeler

- **`modal_launch.py status`, "0 finished specs" yazdı.** Neden: Modal birim yollarını baştaki "/" olmadan
  listeliyor (`out/<tag>/...`), kod ise `/out/<tag>/` arıyordu. Düzeltme `36ea5a5` (testli):
  - `relative()` iki biçimi de kabul eder;
  - `fetch` önce dosya sayısını ve boyutu yazar, `--dry-run` seçeneği var;
  - 20 MB'den büyük bir indirmeyi reddeder (mobil internet).
- **GraphRouter logları 6,7 MB'tı** (her epoch'ta yinelenen iki PyTorch uyarısı). Loglar bulutta sıkıştırıldı:
  - `modal_logs.py` ile xz, her biri ≈ 2,4 KB; açılan dosyanın SHA-256'sı yerelde doğrulandı;
  - toplam indirme 3,65 MB oldu (`.pth` durumları hiç indirilmedi).
- **EmbedLLM'in gürültülü değerlendiricisi** son epoch değerini ≈ 3,4 puan düşürüyor (bkz. 4. bölüm). Ön kayıtta
  öngörülmüştü; etkinin büyüklüğü beklenmiyordu.
- **Izgaranın kenarı:** adil Avengers (k = 128) ve gte-kNN (k = 64) seçimleri ızgaranın kenarına düştü. Ön kayıt
  ızgarayı sabitlediği için ızgara genişletilmedi.

### Bulgular

1. **Kurulum:** kurulumumuz (gömmeler, adaptör mantığı, bölmeler) Table 11'i yeniden üretiyor; üç yönlendirici de
   ±1 puan içinde. E08'in yönlendirici sayıları Table 11'in yanında kullanılabilir.
2. **Aynı bilgi kuralı:** E07-A Avengers ve EmbedLLM ile **aynı düzeyde** (fark gösterilemedi). GraphRouter'dan ise
   **sağlam biçimde iyi** (+2,70 puan Dataset-Avg, 4/5 bölme).
3. **Test tepesi:** makalenin test tepesi seçimi GraphRouter'ı ≈ 1 puan iyimser gösteriyor. EmbedLLM'in tepe ile son
   epoch arasındaki farkı gürültülü değerlendiricinin ürünüdür.
4. **Gömmenin payı:** donuk 7B gömme üzerinde basit kNN, Avengers ve EmbedLLM kadar iyi. Laya'nın fine-tuning'i aynı
   başlığın donuk 7B gömme üzerindeki hâlini yalnız Sample-Avg'de sağlam biçimde geçiyor.
5. **Dağılım dışı:** LiveCodeBench dışarıda kaldığında bütün yönlendiriciler Best Single'ın çok altında kalıyor.

## Uygulama

- **Benchmark'a dokunulmaz.** `bench_bridge.py`: alt modüle hiç `__pycache__` yazılmaz; `wandb` bellekte bir taslaktır;
  GraphRouter'ın `data_processing.utils` modülü yerine yalnız kullandığı dört dosya yardımcısını (aynı gövdeler)
  içeren bir taslak kullanılır (gerçeği import anında sentence-transformers, bert_score, litellm yükler ve bir model
  indirir); gömmeler önbellekten veren, eksik metinde hata veren bir üreteçle gelir (hiçbir ağ çağrısı yok).
- **Avengers** (`avengers_wrap.py`): adaptörün kendi dönüşümü ve yazıcıları, yönlendiricinin kendi dosya okuyucusu,
  `build_cluster_model` ve `evaluate_routing`. Tek fark gömme kaynağı: sınıf düzeyindeki `_global_embedding_cache`
  doldurulur ve `_create_embedding_generator` önbellek üretecini döndürür.
- **EmbedLLM** (`embedllm_wrap.py`): `mf.py`'nin `__main__` adımları aynı süreçte, aynı sırayla; tohumlar her
  çalıştırmadan önce import anındaki duruma (42) getirilir. `mf.evaluator_router` yalnız ölçmek için sarılır: her
  değerlendirmede seçilen modeller bir forward hook'la kaydedilir (aynı logit farkının argmax'ı). Replikasyon
  dosyaları adaptörün `_write_data_csv` ve `generate_question_embeddings` (önbellek üreteciyle) yöntemleriyle yazılır.
- **GraphRouter** (`graphrouter_wrap.py`): adaptörün CSV'si bizim verimizde ≈ 34 GB eder ve 15 GB RAM'e sığmaz.
  `ArrayGraphRouter`, `graph_router_prediction`'ın yalnız veri yükleme ve CSV ayrıştırma adımlarını dizilerle
  değiştirir (aynı sayılar); bölme, form_data, model, eğitim ve checkpoint seçimi orijinaldir. Değerlendirmenin iki
  yardımcısındaki kenar döngüsü (`for i in range(len(mask))`, her epoch'ta iki kez) aynı değerleri veren vektörel
  sürümle değiştirildi; 10.000 epoch'ta süreye egemen olurdu.
- **Kontroller** (`controls.py`), **puanlama** (`scoring_e08.py`: E07 `scoring.paired_ci` / `summarize_pairs`,
  `shared/metrics.py`), **gömmeler** (`embeddings.py`, `embed_modal.py`, `embed_spawn.py`), **maliyetler**
  (`bench_costs.py`), **ortak altyapı** (`e08_common.py`: E07 `pipeline`/`datasource` ve E06 `provenance`
  yeniden kullanılır; kilit).
- **Düzenleyici** (`run_e08.py`): aşamalar `texts`, `costs`, `embed-import`, `replicate`, `fair`, `controls`,
  `eval`, `logs`, `smoke`, `probe`. Ana aşamalar Git ağacında izlenen bir değişiklik varsa ya da alt modül temiz
  `c77cb05` değilse çalışmaz; her çalıştırma atomik yazılır ve yapılandırma özeti (ayarlar, girdi/gömme/maliyet
  özetleri, `e08_common.RUN_SOURCES`'taki kaynak dosyaların SHA-256'ları, sürümler, aygıt) aynıysa atlanır; ağır
  aşamalar dizüstünün ortak kilidini (`%TEMP%\gpu_heavy.lock`) alır.

## Ortam

- Ayrı ortam: `adaptive-llm-routing\.venv-e08` (Python 3.12.10, gitignored). PyTorch 2.14.0+cu130 ve ortak paketler,
  E06'daki yeni ortam gibi, `thesis-cuda.pth` kaydıyla eski ortamın (`..\LLMRouterBench\.venv`) `site-packages`
  klasöründen yüklenir; eski ortam silinirse bu ortam da çalışmaz. Bu ortama yalnız **torch-geometric 2.8.1** ve
  bağımlılığı **pyparsing 3.3.3** kuruldu. `wandb` kurulmadı (taslak). Tam liste:
  [`results/env_e08_pip_freeze.txt`](results/env_e08_pip_freeze.txt).
- Modal istemcisi: ayrı `modal-client\.venv` (modal 1.6.4). Modal imajındaki paketler her gömme çıktısının
  `meta.json`'ına yazılır.

## Testler

| Dosya | İçerik |
|---|---|
| `test_e08_alignment.py` | Metin listesi (sayılar, belirlenimcilik, dosya gidiş-dönüşü, kurcalanmış metnin reddi, duman alt kümesi); her kaydın gömme satırı SHA-256 ile; tekrar eden prompt'lar tek satır; gömme içe aktarma denetimleri; 12.639 prompt'un EmbedLLM CSV gidiş-dönüşü |
| `test_e08_leakage.py` | Yedi çalıştırmada fit/doğrulama/test ayrık ve prompt'a göre gruplu; kNN komşuları, Avengers merkezleri, gte-başlık ve GraphRouter'ın görünen kenarları yalnız fit'ten (fit dışı satırlar zehirlenince sonuç aynı); EmbedLLM CSV'lerinde test yok |
| `test_e08_fair_selection.py` | Test satırlarının sonuçları karıştırılınca Avengers ızgarası, EmbedLLM ızgarası, gte-kNN k seçimi ve GraphRouter checkpoint'i birebir aynı; eşitlik kuralları; maskeleme |
| `test_e08_graphrouter_equiv.py` | Küçük alt kümede (≈ 50 sorgu, gerçek kod yolu, küçük CSV) orijinal adaptör + `graph_router_prediction` ile dizi sarmalayıcısı: veri çerçevesi, diziler, maskeler, etiketler, metrikler ve bütün ağırlıklar bit düzeyinde aynı; vektörel yardımcılar orijinallerle aynı |
| `test_e08_avengers_equiv.py` | Küçük alt kümede orijinal `convert()` + değiştirilmemiş `SimpleClusterRouter.run_routing()` ile sarmalayıcı: aynı dosyalar, merkezler, yönlendirmeler ve metrikler; tekrar eden prompt'un kayıtlara eşlenmesi |
| `test_e08_embedllm.py` | Adaptör dosyaları (son kayıt kazanır, soru tensörü), izleyici = `mf.py`'nin kendi tepesi, prompt düzeyi yeniden hesap, taze süreç tohumlaması (iki çalıştırma aynı), gürültüsüz çıkarım |
| `test_e08_scoring.py` | E07-A `routes.csv.gz`'den 70,78 / 72,40; Best Single 66,72 / 68,01 ve E07'nin kayıtlı sütunu; bootstrap E07'ninki; tolerans ve tez ifadesi kuralları; Table 11 sabitleri |
| `test_e08_orchestration.py` | `run_e08.py`'de model kodu yok; kaynak özetleri; `embed_modal.py` yalnız stdlib + modal; önceden kayıtlı açıklamalar (4 görev birebir); kilit (bekleme, yabancı kilide dokunmama); kirli ağaç ve alt modül korumaları; özetle atlama; taslaklar ve alt modülün temiz kalması |
| `test_e08_embedllm_fast.py` (Değişiklik 1; CUDA, yavaş) | Hızlı yol = resmî yol, gerçek seed-42 satırlarında (8.031 + 3.450 prompt), d1024 4 epoch ve d3584 2 epoch: her değerlendirici çağrısından sonra metrikler, doğruluk sözlüğü, CPU/CUDA RNG; sonda izleyici, `mf.py`'nin kendi tepesi, en iyi ve son durum sözlükleri bit düzeyinde |
| `test_e08_cloud.py` (Değişiklik 1) | Kaynak arşivi (yalnız commit'in blob'ları, < 2 MB, dosya dosya doğrulama, kurcalamanın yakalanması); özel girdi denetimleri; iş planı ve kesintiler; maliyet tahmini, bütçe koruması, GPU seçimi; Modal dosyalarının içe aktarmaları ve imaj sürümlerinin yerel sürümler olması; uzaktaki işçinin küçük alt kümede uçtan uca çalışması ve özetle atlama; ızgara eksikse adil EmbedLLM'in reddi; 5 epoch'luk belirlenimcilik denetimi; ölçüm betiği; Modal birim yollarının başlatma köküne göre çözülmesi ve sıkıştırılmış logların ham logun yerine indirilmesi (5 Aralık 2026) |

Resmî çalıştırma (`cabfaa4`, 28 Kasım 2026): on dosyada 83 testin hepsi geçti (`logs/phase0b/`).

Değişiklik 1 ile eklenenler: `test_e08_embedllm.py`'de `mf.py`'nin betik olarak (`runpy`, ayrı süreç) çalıştırılması = `run_mf` (resmî ve hızlı yol; bit düzeyinde); `test_e08_orchestration.py`'de bayat kilit (ölü pid) silinir, canlı ya da pid'siz kilit beklenir; kesintiler; `fair`/`controls` birincil olmayan gömmeyi reddeder.

Test ve duman testi sonuçları çalışma günlüğünde ve `logs/` klasöründedir.

## Dosyalar

- `run_e08.py`, `e08_common.py`, `bench_bridge.py`, `embeddings.py`, `bench_costs.py`, `avengers_wrap.py`,
  `embedllm_wrap.py`, `graphrouter_wrap.py`, `controls.py`, `scoring_e08.py`: yukarıda.
- `embed_modal.py`, `embed_spawn.py`: Modal uygulaması ve deploy edilmiş uygulamada başlatıcı.
- Değişiklik 1: `embedllm_fast.py` (S1), `e08_cloud.py` (kaynak arşivi, doğrulama, plan, maliyet, bütçe koruması;
  yalnız standart kütüphane), `modal_runs.py` (Modal uygulaması: paralel çalıştırma kapları, faz 2 izleyicisi, ölçüm,
  uzak test), `modal_launch.py` (yerel başlatıcı: push, plan, launch, status, fetch), `e08_remote.py` (kapta bir
  çalıştırma), `e08_bench.py` (GPU seçimi için ölçüm), `modal_logs.py` (5 Aralık 2026: büyük logları bulutta
  xz'le sıkıştırır; indirme küçük kalır).
- `graphrouter_descriptions.yaml`: önceden kayıtlı model ve görev açıklamaları.
- `test_e08_*.py`, `e08_testkit.py`: testler.
- `FIZIBILITE.md`: fizibilite çalışması (24 Kasım 2026, değiştirilmeden kopyalandı).
- `results/`: manifestler, seçimler (`selection/`), çalıştırma kayıtları (`runs/`), `summary.json`, `tables.md`,
  `run_info_*.json`, `env_e08_pip_freeze.txt`. `artifacts/routes_e08.csv.gz`: kayıt bazlı seçimler ve skorlar
  (prompt metni yok). `.cache/` ve `inputs/` Git'e girmez.
- Çalıştırmadan sonra (5 Aralık 2026): `results/remote/` (Modal çalıştırmalarının durum kayıtları),
  `results/determinism_*.json`, `results/phase2_calls.json`, `logs/modal_real_136d2d8/` (Modal çalıştırma logları;
  GraphRouter'ınkiler `.log.xz`), `logs/launch/` (başlatma, kap listesi, faturalar), `logs/local/` (Avengers ve
  kontroller), `logs/eval/` (indirme, değerlendirme, son faturalar).

## Yeniden çalıştırma (PowerShell, proje kökünden)

```powershell
cd <LOCAL_WORKSPACE>\adaptive-llm-routing
$e08 = "thesis\experiments\08_baseline_routers"
$py = ".venv-e08\Scripts\python.exe"
New-Item -ItemType Directory -Force $env:TEMP\e08_runs | Out-Null
# 0. Testler (CPU)
foreach ($t in "alignment","leakage","fair_selection","graphrouter_equiv","avengers_equiv","embedllm","scoring","orchestration") {
  cmd /c "$py -X utf8 -B $e08\test_e08_$t.py > %TEMP%\e08_runs\test_e08_$t.log 2>&1" }
# 1. Girdiler (CPU; temiz ağaç); çıktı manifestleri commit'lenir
cmd /c "$py -X utf8 $e08\run_e08.py --stage texts > %TEMP%\e08_runs\texts.log 2>&1"
cmd /c "$py -X utf8 $e08\run_e08.py --stage costs > %TEMP%\e08_runs\costs.log 2>&1"
# 2. Gömmeler (Modal; modal-client ortamı)
$env:PYTHONIOENCODING = "utf-8"; $m = "..\modal-client\.venv\Scripts"
& $m\modal.exe run $e08\embed_modal.py::upload --which full
& $m\modal.exe run $e08\embed_modal.py::download
& $m\modal.exe deploy $e08\embed_modal.py
& $m\python.exe -I $e08\embed_spawn.py embed --name primary
& $m\python.exe -I $e08\embed_spawn.py sensitivity --name sens500
#    (işler bitince)
& $m\modal.exe run $e08\embed_modal.py::fetch --name primary
& $m\modal.exe run $e08\embed_modal.py::fetch --name sens500
& $m\modal.exe app stop e08-gte
cmd /c "$py -X utf8 $e08\run_e08.py --stage embed-import --embeddings primary --source $e08\.cache\embeddings\primary > %TEMP%\e08_runs\import_primary.log 2>&1"
cmd /c "$py -X utf8 $e08\run_e08.py --stage embed-import --embeddings sens500 --source $e08\.cache\embeddings\sens500 > %TEMP%\e08_runs\import_sens500.log 2>&1"
# 3. Replikasyon kolu: önce Avengers (kapı), değerlendir, sonra diğerleri (GPU)
cmd /c "$py -X utf8 $e08\run_e08.py --stage replicate --router avengers > %TEMP%\e08_runs\replicate_avengers.log 2>&1"
cmd /c "$py -X utf8 $e08\run_e08.py --stage eval > %TEMP%\e08_runs\eval_gate.log 2>&1"
cmd /c "$py -X utf8 $e08\run_e08.py --stage replicate --router embedllm > %TEMP%\e08_runs\replicate_embedllm.log 2>&1"
cmd /c "$py -X utf8 $e08\run_e08.py --stage replicate --router graphrouter > %TEMP%\e08_runs\replicate_graphrouter.log 2>&1"
# 4. Adil kol
foreach ($r in "avengers","embedllm","graphrouter","graphrouter_const") {
  cmd /c "$py -X utf8 $e08\run_e08.py --stage fair --router $r > %TEMP%\e08_runs\fair_$r.log 2>&1" }
# 5. Kontroller (CPU), 6. değerlendirme, 7. loglar
cmd /c "$py -X utf8 $e08\run_e08.py --stage controls > %TEMP%\e08_runs\controls.log 2>&1"
cmd /c "$py -X utf8 $e08\run_e08.py --stage eval > %TEMP%\e08_runs\eval.log 2>&1"
$py -X utf8 $e08\run_e08.py --stage logs --log-subdir run_local
```

Bir aşama yarıda kalırsa aynı komut yeniden çalıştırılır; bitmiş çalıştırmalar atlanır. İkinci varyant gerekirse:
`embed_spawn.py embed --name causal --causal`, `fetch`, `embed-import --embeddings causal`, sonra üç
`replicate` komutu `--embeddings causal` ile (çıktılar `variants/causal/` altında).

## Yeniden çalıştırma (Değişiklik 1: Modal + yerel, PowerShell, proje kökünden)

Yukarıdaki yerel komutlar geçerlidir; EmbedLLM ve GraphRouter artık Modal'da çalışır. Kod donduruldu: aşağıdaki
adımların hepsi aynı temiz commit'ten yapılır (`<sha>`). Bütün Modal adımları wifi ister; telefon internetinde
yerelden yalnız küçük dosyalar gider (kaynak arşivi ≈ 0,3 MB, özel girdiler ≈ 4,6 MB, metin dosyası 2,3 MB).

```powershell
cd <LOCAL_WORKSPACE>\adaptive-llm-routing
$e08 = "thesis\experiments\08_baseline_routers"; $py = ".venv-e08\Scripts\python.exe"
$env:PYTHONIOENCODING = "utf-8"; $m = "..\modal-client\.venv\Scripts"
# 1. Kaynak + özel girdiler -> e08-runs; GPU ölçümü (<= 0,5 $) ve S1 testi Modal GPU'sunda
& $m\modal.exe deploy $e08\modal_runs.py
& $m\python.exe -I $e08\modal_launch.py push
& $m\modal.exe run $e08\modal_runs.py::bench --commit <sha> --gpus L4,L40S
& $m\python.exe -I $e08\modal_launch.py bench-summary
& $m\modal.exe run $e08\modal_runs.py::tests --commit <sha> --gpu <EmbedLLM için seçilen GPU>
# 2. Gömmeler (dikkat ön denetimi işin içinde)
& $m\modal.exe run $e08\embed_modal.py::upload --which full
& $m\modal.exe deploy $e08\embed_modal.py
& $m\python.exe -I $e08\embed_spawn.py embed --name primary
& $m\python.exe -I $e08\embed_spawn.py sensitivity --name sens500
#    (işler bitince)
& $m\modal.exe run $e08\embed_modal.py::fetch --name primary
& $m\modal.exe run $e08\embed_modal.py::fetch --name sens500
& $m\modal.exe app stop e08-gte
cmd /c "$py -X utf8 $e08\run_e08.py --stage embed-import --embeddings primary --source $e08\.cache\embeddings\primary > %TEMP%\e08_runs\import_primary.log 2>&1"
cmd /c "$py -X utf8 $e08\run_e08.py --stage embed-import --embeddings sens500 --source $e08\.cache\embeddings\sens500 > %TEMP%\e08_runs\import_sens500.log 2>&1"
#    (results/embedding_manifest_primary.json commit'lenir; push bu commit'le yinelenir: <sha2>)
& $m\python.exe -I $e08\modal_launch.py push --commit <sha2>
# 3. Modal: EmbedLLM + GraphRouter, faz 1 (faz 2'yi izleyici kendisi başlatır); bütçe koruması
& $m\python.exe -I $e08\modal_launch.py plan --phase 0
& $m\python.exe -I $e08\modal_launch.py launch --phase 1 --commit <sha2> --yes
# 4. Yerel (Modal beklerken): Avengers (kapı) ve kontroller
cmd /c "$py -X utf8 $e08\run_e08.py --stage replicate --router avengers > %TEMP%\e08_runs\replicate_avengers.log 2>&1"
cmd /c "$py -X utf8 $e08\run_e08.py --stage fair --router avengers > %TEMP%\e08_runs\fair_avengers.log 2>&1"
cmd /c "$py -X utf8 $e08\run_e08.py --stage controls > %TEMP%\e08_runs\controls.log 2>&1"
# 5. Sonuçları indir (yalnız küçük JSON/npz/log; .pth asla), değerlendir, uygulamayı durdur, birimleri sil
& $m\python.exe -I $e08\modal_launch.py status --tag real_<sha2 ilk 7>
& $m\modal.exe run $e08\modal_logs.py --tag real_<sha2 ilk 7>     # 1 MB'tan büyük logları bulutta xz'le
& $m\python.exe -I $e08\modal_launch.py fetch --tag real_<sha2 ilk 7> --dry-run
& $m\python.exe -I $e08\modal_launch.py fetch --tag real_<sha2 ilk 7>
cmd /c "$py -X utf8 $e08\run_e08.py --stage eval > %TEMP%\e08_runs\eval.log 2>&1"
& $m\modal.exe app stop e08-runs
```

Avengers kapısı (Değişiklik 1, madde 6): kodun ölçüsüyle 5 seed ortalaması Table 11'den 1,0 puandan fazla uzaksa
nedensel varyant gömülür (`embed_spawn.py embed --name causal --causal`) ve üç replikasyon bu varyantla yinelenir:
Avengers yerelde (`--embeddings causal`), EmbedLLM ve GraphRouter replikasyonu Modal'da (ayrı bir `--tag`). Adil kol
ve kontroller birincil varyantla kalır.


## Tahmini süre ve maliyet (fizibiliteden; ölçümler günlükte)

| İş | Yer | Tahmin |
|---|---|---|
| Gömmeler + duyarlılık | Modal L40S | 25–40 dk GPU, 1–2 $ (üst sınır 5 $) |
| Avengers (replikasyon + ızgara + 7 adil) | CPU | < 1 sa |
| EmbedLLM (11 replikasyon + 4 ızgara + 6 adil) | RTX 4070 | çalıştırma başı 20–50 dk |
| GraphRouter (6 replikasyon + 14 adil) | RTX 4070 | çalıştırma başı 15–40 dk |
| Kontroller, değerlendirme | CPU | dakikalar |

## Duman testleri ve ölçümler (25 Kasım 2026, gerçek çalıştırmadan önce)

Ayrıntılar [çalışma günlüğünde](CALISMA_GUNLUGU.md) (adım 8–14), loglar `logs/phase0/`'da. Yukarıdaki ön kayıt metni
değiştirilmedi.

- **Testler:** sekiz dosyada 59 testin hepsi geçti (`780e0e0`; metin dosyası testi `14cecb0`'da).
- **Girdiler:** 12.676 metin (`results/texts_manifest.json`); 320 sonuç dosyasından maliyet matrisi, bütün skorlar E07
  sonuç matrisiyle aynı, bütün dosyalar artan indis sırasında (`results/costs_manifest.json`).
- **Yerel duman testi** (RTX 4070, ≈ 150 kayıt, rastgele gömmeler, kısaltılmış ayarlar): üç replikasyon, dört adil kol,
  iki kontrol ve değerlendirme uçtan uca 47 sn'de tamamlandı; seed 42 tekrarları bit düzeyinde aynı
  (`results/smoke_report_local.json`).
- **Tam boyutlu zaman ölçümü** (`results/probe_timing.json`): EmbedLLM 11,1 sn/epoch (d1024) ve 13,4 sn/epoch (d3584),
  GraphRouter 0,35 sn/epoch, Avengers replikasyonu 22 sn. Bu hızlarla yerel GPU işi **≈ 50–53 saat** tutar
  (EmbedLLM ≈ 31–33 sa, GraphRouter ≈ 19–20 sa); yukarıdaki fizibilite tahmini (8–17 sa) iyimserdi. Süreyi EmbedLLM'in
  resmî değerlendiricisinin her epoch'ta sorgu başına ayrı ileri geçişi ve GraphRouter'ın 10.000 × 35 ileri geçişi
  belirler; ikisi de yöntemin aslına uygunluk için korunur.
- **Modal duman testi** (gerçek model, 50 metin, L40S): indirme Hub'a göre doğrulandı (30,46 GB, 170 sn); model 18 sn'de
  yüklendi, 50 metin (39.500 token) 5,6 sn'de gömüldü (7.043 token/sn); bütün metinler EOS ile bitiyor, havuzlama son
  token, SDPA, bf16. Model kartının elle yolu ile sentence-transformers çıktısı aynı (kosinüs 1,0000, en uzun metinde
  0,9974: bf16 batch etkisi; duyarlılık işi ölçecek). İki uygulama düzeltmesi gerekti (`f4d9504`: transformers 4.41'in
  uzak kod ön denetiminden yalnız `flash_attn` çıkarıldı, dikkat SDPA; `bac8fdb`: dönüş değeri düz JSON). Harcama
  ≈ 0,05 $. Tam liste için tahmin ≈ 12–24 dk GPU, ≈ 0,5–0,8 $.

## Süre ve maliyet (Değişiklik 1, 27–28 Kasım 2026, gerçek çalıştırmadan önce)

Yerel ölçüm (`--stage probe`, RTX 4070 Laptop, deterministik kip, rastgele gömmeler, tam boyutlu seed 42; hızlı
EmbedLLM yolu): EmbedLLM d1024 **3,15 sn/epoch** (resmî yol 11,1), d3584 **4,97 sn/epoch** (13,4), GraphRouter
**0,34 sn/epoch**, Avengers replikasyonu 24 sn (temiz ağaçtan yinelenen ölçüm, `cabfaa4`: 3,90 / 4,25 / 0,35
sn/epoch, 19 sn; dizüstünde ≈ %20 değişkenlik). Denetçinin profil ölçümü: resmî yolda sürenin ≈ %18–20'si
eğitim DataLoader'ının örnek başına toplama işidir, kalanı değerlendiricinin sorgu başına döngüsü (≈ 0,8–0,97
ms/sorgu). Aynı GPU'da iki EmbedLLM süreci toplam iş hacmini ≈ 1,5 kat artırır; GraphRouter GPU'yu tek başına
doldurur (ikisi birlikte ya da EmbedLLM ile yan yana daha yavaş).

Modal tahmini (kesin GPU seçimi ve sayılar ölçümden sonra `modal_launch.py plan`; tablo yerel hızları L4 benzeri
sayar):

| Adım | Ne | Tahmini $ |
|---|---|---:|
| Şimdiye kadar | 50 metinlik gömme duman testi | 0,05 |
| Ölçüm | L4 ve L40S, tek süreç ve iki süreç, GraphRouter 300 epoch, EmbedLLM 6 epoch | ≤ 0,5 (≈ 0,3) |
| Uzak S1 testi | `test_e08_embedllm_fast.py` EmbedLLM'in GPU türünde | ≈ 0,1 |
| Gömmeler | birincil (12.676 metin) + 500 metinlik duyarlılık (5 ayar) + ön denetim, L40S | ≈ 1 |
| EmbedLLM faz 1 | 5 replikasyon (d1024) + 4 ızgara noktası, 5 kap (ikişer) | ≈ 3,5–4 |
| EmbedLLM faz 2 | 5 adil çalıştırma (seed 42 ızgaradan), 3 kap | ≈ 1,3 |
| Belirlenimcilik | EmbedLLM ve GraphRouter, 300 epoch × 2 | ≈ 0,7 |
| GraphRouter | 5 replikasyon + 5 adil, 10 kap, 10.000 epoch | ≈ 9–12 |
| **Toplam** | | **≈ 16–19 (üst sınır 20)** |

GraphRouter maliyeti en büyük kalemdir; ölçüm L40S'te çalıştırma başına ≈ 1 $'ın üstünü gösterirse toplam sınıra
yaklaşır ve başlatıcı reddeder. O durumda kesilmeyecek işler kesilmez; sınır yalnız öğrencinin onayıyla değişir.
Yerelde kalan işler (Avengers: replikasyon + tekrar + ızgara + 7 adil; kontroller: 7 + 7) birkaç dakikadır.

**Düzeltme (27 Kasım 2026, denetim S1-emb):** "Duman testleri ve ölçümler" bölümündeki "kosinüs ... en uzun metinde
0,9974: bf16 batch etkisi" yorumu yanlıştır. Fark, sentence-transformers'ın metnin dış boşluklarını silmesinden
gelir: elle yol ham metni, sentence-transformers silinmiş metni gömdü ve üç metinden yalnız en uzunu "\n" ile
bitiyordu (Değişiklik 1, madde 7). Eski metin olduğu gibi bırakıldı.


## Bilinen riskler

- **Gömme sayıları yazarlarınkinden farklı olabilir** (API'nin motoru, dikkat kipi, hassasiyeti bilinmiyor). En büyük
  replikasyon riski; azaltma: duyarlılık denetimi, Avengers kapısı, ikinci varyant kuralı.
- **Eksik ayarlar:** Avengers top_k/β, EmbedLLM boyutu, GraphRouter açıklama metinleri makalede yok; seçimlerimiz
  yukarıda sabitlendi.
- **Tepe değer gürültülüdür:** 512 (EmbedLLM, ayrıca gürültülü değerlendirme) ya da 10.000 (GraphRouter)
  değerlendirmenin en büyüğü iyimserdir; değerlendirme takvimi aynen korunur.
- **Sürümler yazarlarınkinden yeni** (scikit-learn 1.9.1, torch 2.14, PyG 2.8.1, numpy 2.5); küçük sayısal farklar
  beklenir. GPU'da bazı işlemler bit düzeyinde tekrarlanmaz (gürültü tabanı raporlanır).
- **Bilgi farkı:** GraphRouter veri kümesi kimliğini görür; adil kolda bile E07-A'dan fazla bilgi taşır.
- **Donanım:** E07-A L40S'te, E08 yönlendiricileri RTX 4070'te üretilir; metriğin tanımını etkilemez.
