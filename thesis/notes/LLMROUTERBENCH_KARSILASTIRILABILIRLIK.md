# LLMRouterBench yönlendiricileriyle karşılaştırılabilirlik denetimi

**Tür:** Doğrulama notu (sonradan yapılan denetim)
**Tarih:** 24 Kasım 2026
**İlgili:** E05 README Bulgu 9, E06 README Bulgu 6, E07 README "Literatür bağlamı",
[`EXPERIMENTS.md`](../EXPERIMENTS.md) "Açık konular" ve K26

Bu not, tezde bağlam olarak verilen yayımlanmış yönlendirici değerlerinin (RouterDC, GraphRouter,
EmbedLLM, MODEL-SAT, Avengers) bizim sonuçlarımızın yanına konup konamayacağını birincil kaynaktan
denetler. Hiçbir deney sonucunu değiştirmez.

## Kısa sonuç

- **Tablo numarası yanlıştı.** Değerler makalenin **Table 11**'indedir (Ek, PDF s. 18). Table 13
  maliyet tablosudur. Repodaki "Table 13" adı yanlış; değerler (61,33 / 70,29 / 71,24 / 71,88 /
  71,94) doğru. [P-T11], [P-T13]
- **Koşullar aynı.** Aday havuzu (20 model), veri kümeleri (15), bölme fonksiyonu, %70/%30 oranı,
  beş seed (42, 999, 2024, 2025, 3407), beş seed ortalaması ve metrik (AvgAcc = bizim Dataset-Avg)
  bizimkiyle aynı. [P-3.1], [P-3.2], [P-3.4], [P-B.2], [R-split], [T-config]
- **Sayısal kanıt.** Bizim verimiz ve bölmelerimizle Table 11'in 20 aday satırını yeniden
  hesapladık: 300 hücrenin 299'u yuvarlama içinde aynı; 20 satırın hepsinde Avg aynı. Best Single
  (Qwen3-8B) %68,01 ve Oracle %91,64 birebir aynı. [C]
- **Uyarılar.** (1) Yönlendiriciler bizde yeniden çalıştırılmadı. (2) Dört yönlendiricinin değeri
  "test kümesindeki en yüksek skor"dur (RouterDC, EmbedLLM, GraphRouter, MODEL-SAT); Avengers bu
  işareti taşımaz. Bizim bütün seçimlerimiz eğitim bölmesinde yapılır. (3) Makalede aralık ya da
  standart sapma yok; anlamlılık testi yapılamaz. (4) Donanım ve yönlendiricinin girdisi farklı.
  [P-F4], [R-peak], [T-sel]
- **Hüküm.** Bizim Dataset-Avg değerlerimiz Table 11'in Avg sütununun yanına "aynı protokol,
  yayımlanan değerler, yeniden çalıştırılmadı" etiketiyle konabilir. Üstünlük ya da anlamlılık
  iddiası yapılamaz. E07-A (%72,40) Avengers'ın (%71,94) 0,46 puan üstünde; bu fark bizim bölmeler
  arası standart sapmamızın (1,06 puan) yarısından küçük. Doğru ifade "aynı düzeyde"dir.

## Kaynaklar

| Kısaltma | Kaynak |
|---|---|
| [P] | Hao Li, Yiqun Zhang, Zhaoyan Guo, Chenxu Wang, Shengji Tang, Qiaosheng Zhang, Yang Chen, Biqing Qi, Peng Ye, Lei Bai, Zhen Wang, Shuyue Hu. *LLMRouterBench: A Massive Benchmark and Unified Framework for LLM Routing.* arXiv:2601.07206v1, 12 Ocak 2026. Özet: <https://arxiv.org/abs/2601.07206>; HTML: <https://arxiv.org/html/2601.07206v1>; PDF: <https://arxiv.org/pdf/2601.07206v1>. **Erişim: 24 Kasım 2026.** Özet sayfasında yalnız v1 var ("[v1] Mon, 12 Jan 2026 05:01:15 UTC"). Sayfa numaraları PDF'nin (21 sayfa) sayfa numaralarıdır. HTML ve PDF'deki tablo numaraları ve değerleri aynıdır. |
| [R] | Benchmark kodu: `external/LLMRouterBench` alt modülü, commit `c77cb05` (<https://github.com/ynulihao/LLMRouterBench>). Satır numaraları bu commit'tedir. |
| [T] | Tez reposu: `thesis/config/llmrouterbench_performance.yaml`, `thesis/shared/benchmark.py`, `thesis/shared/metrics.py`, `thesis/EXPERIMENTS.md`, E07 README. |
| [C] | Bu denetimin betiği ve çıktısı: [`tools/check_llmrouterbench_table11.py`](../tools/check_llmrouterbench_table11.py) (commit `0165f40`), [`notes/llmrouterbench_table11_check.json`](llmrouterbench_table11_check.json) (çalıştırma 24 Kasım 2026, `git.commit` alanı `0165f40`, `dirty: false`). GPU kullanmaz. |

## 1. Tablo numarası

- [P §4.2, PDF s. 5, HTML `#S4.SS2`]: "The reported results are averaged across runs; Appendix
  Tables 11, 12, and 13 additionally report per-dataset results averaged over five runs with
  different random seeds."
- [P-T11] Table 11 başlığı (PDF s. 18, HTML `#A2.T11`): "The performance of all base models and
  routing methods on each dataset under the routing for performance-oriented setting. All results
  are computed on the 30% test split and averaged over five random seeds used in Experiments."
  Son sütun "Avg": RouterDC 61.33, EmbedLLM 71.24, GraphRouter 70.29, Model-SAT 71.88,
  Avengers 71.94.
- [P-T13] Table 13 başlığı (PDF s. 20, HTML `#A2.T13`): "Inference cost comparison for all base
  models and routing methods across different datasets (Unit: $/1M tokens)." Yani Table 13 doğruluk
  değil, maliyet tablosudur. Table 12 performans–maliyet ayarının doğruluk tablosudur (PDF s. 19).
- Aynı beş değer iki yerde daha geçer: Figure 4'ün "AvgAcc" paneli (PDF s. 6, HTML `#S4.F4`: 61.33,
  71.24, 70.29, 71.88, 71.94) ve Table 10'un "gte-Qwen2-7B-instruct" satırı (PDF s. 17, HTML
  `#A2.T10`: GraphRouter 70.29, EmbedLLM 71.24, Avengers 71.94).
- Makalenin kendi tutarlılığı: Table 11'in beş yönlendirici satırında Avg, 15 hücrenin ortalamasına
  yuvarlama içinde eşittir. Bu, Avg'nin 15 veri kümesinin eşit ağırlıklı ortalaması olduğunu
  sayıyla da gösterir. [C `paper_avg_column_check`]
- "Table 13" adının nereden geldiği bulunamadı. E05 README Bulgu 9 sayıların "planlama
  incelemesinden alındı"ğını söyler. Benchmark README'sindeki tablo görsellerinin numaraları da
  makaleden farklıdır: README'de "Table 6: Performance Setting" adlı görsel ([R] `README.md` satır
  118, `assets/Table6.png`) makalenin Table 4'üdür. Tezde yalnız makalenin numarası kullanılmalıdır.

## 2. Makalenin değerlendirme protokolü (alıntılar)

| Konu | Alıntı | Yer |
|---|---|---|
| Aday havuzu | "For the performance-oriented setting, we construct a pool of 20 state-of-the-art ∼7B lightweight LLMs, such as DS-Qwen3 and Qwen3-8B (see Appendix Table 7 for details)" | [P-3.1] §3.1, PDF s. 3 |
| Aday listesi | Table 7: "Model pool for the performance-oriented setting: open-source models around 7B parameters." 20 model | PDF s. 16, `#A2.T7` |
| Veri kümeleri | "For lightweight models under the performance-oriented setting, we select 15 datasets, excluding excessively challenging datasets on which all models perform uniformly poorly" | [P-3.2] §3.2, PDF s. 4 |
| Boyutlar | Table 9, "Routing for Performance-Oriented Datasets": 15 veri kümesi, "Total 11,480"; Table 2: "Prompts 11,480", "Instances 229,600" | PDF s. 17 (`#A2.T9`), s. 5 (`#S3.T2`) |
| Bölme | "The Adaptor converts the standardized format into algorithm-specific inputs for each routing method, maintaining consistent train-test splits given the same random seed." | [P-3.3] §3.3, PDF s. 4 |
| Oran ve seed | "(i) All experiments are conducted using a 70% training and 30% test split, repeated five times with different random seeds (42, 999, 2024, 2025, and 3407)." | [P-B.2] Ek B.2, PDF s. 13, `#A2.SS2` |
| Ortalama | "The reported results are averaged across runs" ve Table 11 başlığı "averaged over five random seeds" | §4.2 PDF s. 5; Table 11 PDF s. 18 |
| Metrik | "The Average Accuracy (AvgAcc) for each routing method a is then given by AvgAcc = 1/\|D\| Σ_{d∈D} Acc(a,d)." Acc(a,d) "computed based on the correctness of the answers produced by the model selected by a for each query in d" | [P-3.4] §3.4, PDF s. 4, `#S3.SS4` |
| Random | "(1) Random Router (R) randomly selects a model from the candidate pool per instance;" | §3.4, PDF s. 4 |
| Best Single | "(2) Best Single (B) selects a single model with the highest average accuracy across all datasets in hindsight;" | §3.4, PDF s. 4 |
| Oracle | "(3) Oracle (O) selects, for each instance, a model that yields a correct prediction if such a model exists in hindsight, choosing the one with minimum cost when multiple exist." | §3.4, PDF s. 4 |
| Dataset Oracle | "the Dataset Oracle (the hatched bar in Fig. 4), which assigns each dataset to the single model with the highest accuracy on that dataset." | §4.2.1, PDF s. 6 |
| Test kümesinde seçim | Figure 4 dipnotu: "†Peak score on the test set." Göstergede † işareti RouterDC, EmbedLLM, GraphRouter ve MODEL-SAT'ta var; Avengers'ta ve Dataset Oracle'da yok | [P-F4] Figure 4, PDF s. 6, `#S4.F4` (şekil arXiv HTML'deki SVG'den görüntülenerek okundu) |
| Avengers | "Query embeddings are generated using gte-qwen2-7B-instruct, and k-means clustering is applied with k=64. This method involves no neural network training." | Ek B.3, PDF s. 14 |
| Gömme | "(ii) Embedding-dependent methods uniformly utilize gte-qwen2-7B-instruct Li et al. (2023) embeddings." | Ek B.2, PDF s. 13 |
| Aday cevapları | "All ∼7B open-source models are deployed on NVIDIA A800-80G GPUs using vLLM 0.8.4 for efficient batched inference." "All model generations use temperature 0.2 and top_p 1.0" "requests exceeding this limit are marked as failures and assigned a score of 0." | Ek B.1, PDF s. 13, `#A2.SS1` |
| Eğitim donanımı | RouterDC: "Training is conducted using DeepSpeed with distributed multi-GPU parallelism across eight NVIDIA A800-80G GPUs" | Ek B.3, PDF s. 13 |

## 3. Benchmark kodu ile karşılaştırma

- **Yapılandırma.** Bizim `thesis/config/llmrouterbench_performance.yaml` dosyamız, benchmark'ın
  `config/baseline_config.yaml` dosyasıyla aynıdır; tek fark `results_dir` yoludur (`results/bench`
  yerine `data/llmrouterbench/bench`). 15 veri kümesi ve 20 model listesi birebir aynıdır (24 Kasım
  2026, `diff` ile denetlendi). [R], [T-config]
- **Bölme fonksiyonu.** `baselines/data_loader.py` satır 336–449 (`split_by_dataset_then_prompt`):
  kayıtları önce veri kümesine, sonra prompt metnine göre gruplar; `random.seed(random_seed)` bir kez
  çağrılır (satır 381); her veri kümesinde `n_train = int(len(unique_prompts) * train_ratio)` (satır
  421). Aynı prompt'un bütün kayıtları aynı tarafa düşer. [R-split]
- **Yönlendirici adaptörleri aynı fonksiyonu kullanır:** `adaptors/routerdc_adaptor.py` 105,
  `embedllm_adaptor.py` 151, `graphrouter_adaptor.py` 246, `modelsat_adaptor.py` 106,
  `avengerspro_adaptor.py` 80 (ve FrugalGPT, HybridLLM, RouteLLM adaptörleri). [R]
- **Bizim kodumuz aynı fonksiyonu çağırır:** `thesis/shared/benchmark.py` `test_keys()`;
  `TRAIN_RATIO = 0.7`, `SPLIT_SEEDS = [42, 999, 2024, 2025, 3407]`. E05–E07 bu bölmelerin E03'te
  kaydedilen üyeliğini kullanır (E05 `bench_inputs.load_test_masks`, E06 `data.load_data`, E07
  `datasource.py`). Denetim betiği, `test_keys()` ile yeniden üretilen beş test kümesinin E03'ün
  kayıtlı bölmeleriyle (`03_benchmark_informed/artifacts/per_query_scores.csv`) aynı olduğunu
  doğruladı (beş seed'de `same_as_e03_saved_split: true`). [T], [C]
- **Koddaki varsayılan 0,8'dir, makaledeki 0,7.** `split_by_dataset_then_prompt`'un varsayılanı
  `train_ratio: float = 0.8` (satır 339), adaptörlerin `--split-ratio` varsayılanı da 0,8 (ör.
  `avengerspro_adaptor.py` 274). README'nin "Quick Start" örneği `--seed 42 --split-ratio 0.7`
  kullanır (README satır 176–177). Depodaki örnek Avengers yapılandırması
  (`baselines/AvengersPro/config/simple_config_small_models.json`) `seed42_split0.8` yolunu ve
  `"n_clusters": 30` değerini gösterir; makale k=64 der. Yani depo, Table 11'i üreten çalıştırma
  yapılandırmalarını içermez; oran için tek kaynak makaledir (B.2). [R]
- **0,7'nin kullanıldığına dair depodaki tek kayıt** performans–maliyet ayarındaki RouteLLM
  sonuçlarıdır: `baselines/RouteLLM/results/mf_results_seed{42,999,2024,2025,3407}.json`. Seed 42
  dosyasında livecodebench doğruluğu %83,596 = 265/317; 317 = 1.055 − int(1.055 × 0,7). 0,8 ile test
  kümesi 211 sorgu olurdu. Bu, bizim ayarımız değildir; yalnız yazarların bu beş seed'i ve 0,7'yi
  kullandığını destekler. [R]
- **Yönlendiricilerin performans ayarındaki logları depoda yok:** `baselines/EmbedLLM/logs`,
  `baselines/GraphRouter/logs`, `baselines/AvengersPro/logs`, `baselines/AvengersPro/results`
  klasörleri boştur. [R]
- **Test kümesinde seçim kodda da görülür** ([R-peak]):
  - EmbedLLM `algorithm/mf.py` satır 498: "Track best test accuracy using dataset-level average
    accuracy"; en iyi değer `best/dataset_avg_accuracy` olarak kaydedilir (satır 514).
  - GraphRouter `model/graph_nn.py` satır 125: "data_validate is kept for compatibility but will be
    empty (validation set removed)"; satır 207: `if test_result_for_ckpt > best_test_result:`; satır
    275: "BEST TEST CHECKPOINT METRICS (used for model selection)".
  - RouterDC `train_router_mdeberta_7b.py` satır 603–612: "Use test_dataset_avg as the metric",
    "Track best model based on dataset-level average".
  - MODEL-SAT `scripts/train.sh` satır 9: `VAL_FILE=${VAL_FILE:-"./data/seed42/test.json"}` (doğrulama
    dosyası olarak test dosyası).
- **Random Router örneklenir:** `baselines/aggregators.py` satır 241 `_sample_random_router_once`,
  satır 264 `rng = random.Random(random_seed)`, satır 280 `rng.choice(records)`. Her sorgu için tek
  bir rastgele seçim yapılır; beklenen değer değildir. [R]

## 4. Sayısal denetim: bizim verimizle Table 11

Betik [C], resmî bölmelerle her aday modelin her veri kümesindeki test doğruluğunu hesaplar, beş
seed'in ortalamasını alır ve Table 11 ile karşılaştırır.

| Ölçüm | Makale (Table 11) | Bizim verimiz | Sonuç |
|---|---:|---:|---|
| Aday hücreleri (20 model × 15 veri kümesi) | 300 hücre | 299'u ±0,005 içinde | Aynı (tek istisna aşağıda) |
| Aday satırlarının Avg'si | 20 değer | 20'si iki ondalıkta aynı | Aynı |
| Best Single (Qwen3-8B) Avg | 68,01 | 68,01 (68,0125) | Aynı |
| Oracle Avg | 91,64 | 91,64 (91,6369) | Aynı |
| Dataset Oracle, makalenin tanımı | 73,10 | 73,10 (73,1042) | Aynı |
| Dataset Oracle, bizim tanımımız | — | 73,74 (73,7391) | Tanım farklı |
| Random | Random Router 48,79 (örneklenmiş) | Random Expected 48,22 (beklenen değer) | Tanım farklı |
| Sorgu sayısı | 11.480 (Table 2, Table 9) | 11.481 | Yalnız sayım farkı |
| Bölme başına test sorgusu | belirtilmemiş | 3.450, 3.450, 3.450, 3.448, 3.449 | — |

Açıklamalar:

- **Tek farklı hücre: Qwen2.5-Coder, HumanEval.** Makale 76,40, biz 76,00. Her bölmede 50 HumanEval
  test sorgusu var; beş bölmenin birinde tek bir cevabın farklı olması tam 0,40 puan eder
  (1/50/5). Makalenin kendi Avg sütunu bu satırda 15 hücrenin ortalamasıyla tutarsız: basılan Avg
  47,50, hücrelerin ortalaması 47,53. Bizim hücrelerimizin ortalaması 47,50'dir. Hücre büyük
  olasılıkla makalede bir yazım hatasıdır (aynı sütunda Fin-R1 ve Dataset Oracle 76,40); bu kesin
  değildir. Table 11'in başka hiçbir satırında bu tutarsızlık yok. [C `model_cells_outside_tolerance`,
  `paper_avg_column_check`]
- **Sorgu sayısı.** Fark MMLU-Pro'dadır: bizde 1.001 kayıt (1.000 farklı prompt), Table 9'da 1.000.
  Table 9 diğer veri kümelerinde kayıt sayısını verir (ör. FinQA 1.147 kayıt, 1.138 farklı prompt;
  KORBench 1.250 kayıt, 1.248 prompt). Table 11'in 20 MMLU-Pro hücresi bizim hesabımızla yuvarlama
  içinde aynıdır; fark değerlendirmeyi görünür biçimde etkilemiyor. [C `dataset_sizes`]
- **Dataset Oracle.** Makale, beş seed ortalaması alınmış tablodan her veri kümesi için en iyi modeli
  seçer (Table 11'de Dataset Oracle hücreleri her sütunun en büyük aday değeridir; ör. AIME 78,89 =
  Intern-S1-mini). Biz her bölmede test kümesinin en iyi modelini seçip sonra ortalama alıyoruz
  (`shared/metrics.py` `reference_scores`). İkisi de bizim verimizden yeniden üretildi (73,10 ve
  73,74). E07 README'deki "%73,10 hiçbir dosyada geçmez" cümlesinin açıklaması budur: %73,10
  makalenin Table 11'indeki ve Figure 4'ündeki Dataset Oracle'dır.
- **Oracle.** Bizim Query Oracle'ımızın Dataset-Avg'si (%91,64; E07 README "Oracle değerleri")
  makalenin Oracle'ıyla aynıdır.

Bu denetim aday modellerin satırlarını doğrular. Aday satırları Table 11 başlığına göre "30% test
split"te ve "five random seeds" ortalamasıyla hesaplanmıştır; bizim bölmelerimizle birebir
çıkmaları, bölmelerin aynı olduğunun güçlü bir dolaylı kanıtıdır. Yönlendirici satırları için doğrudan
denetim yapılamadı (bölüm 7).

## 5. Koşul tablosu

| Koşul | Makale | Biz | Durum | Kaynak |
|---|---|---|---|---|
| Aday havuzu | 20 model, ~7B (Table 7) | Aynı 20 model | aynı | [P-3.1], Table 7; [T-config]; [C] (betik 20 adın eşleştiğini denetler) |
| Veri kümeleri | 15 (Table 9) | Aynı 15 | aynı | [P-3.2], Table 9; [T-config] |
| Sorgu sayısı | 11.480 | 11.481 (MMLU-Pro 1.001 kayıt) | farklı (yalnız sayımda; Table 11 hücreleri aynı) | Table 2, Table 9; [C] |
| Aday cevapları (veri) | A800, vLLM 0.8.4, temperature 0.2 | Benchmark'ın kayıtlı sonuçları | aynı (aday satırları yeniden üretildi) | [P] B.1; [C] |
| Bölme yöntemi | Aynı seed'le tutarlı bölme; adaptörler `split_by_dataset_then_prompt` | Aynı fonksiyon (`shared/benchmark.py`) | aynı | [P-3.3]; [R-split]; [T] |
| Eğitim/test oranı | %70 / %30 | 0,7 | aynı | [P-B.2]; [T] `TRAIN_RATIO` |
| Seed'ler | 42, 999, 2024, 2025, 3407 | Aynı | aynı | [P-B.2]; [T] `SPLIT_SEEDS` |
| Tekrar ve ortalama | Beş çalıştırmanın ortalaması | Beş bölmenin ortalaması | aynı | [P] §4.2, Table 11 başlığı; [T] |
| Metrik | AvgAcc = veri kümesi doğruluklarının eşit ağırlıklı ortalaması | Dataset-Avg (`metrics.dataset_avg`) | aynı | [P-3.4]; [T] |
| Sample-Avg | Yok | Var | karşılığı yok (yalnız Dataset-Avg kıyaslanır) | [P-T11]; [T] |
| Skor ve başarısız istek | Doğruluk; başarısız istek 0 | Benchmark skoru; eksik skor 0 | aynı | [P] B.1; [T] `build_routing_frame` |
| Best Single | Qwen3-8B, 68,01 | Qwen3-8B, 68,01 | aynı | [P-T11]; [C]; E07 README |
| Oracle | 91,64 | 91,64 | aynı | [P-T11]; [C] |
| Dataset Oracle | 73,10 (ortalama tablodan en iyi model) | 73,74 (her bölmede en iyi model); makale tanımıyla 73,10 | farklı tanım | [P-T11]; [C]; [T] `reference_scores` |
| Random | Örneklenmiş Random Router, 48,79 | Beklenen değer, 48,22 | farklı tanım | [P-3.4]; [R] `aggregators.py` 241; [C] |
| Testin kullanımı | RouterDC, EmbedLLM, GraphRouter, MODEL-SAT: "Peak score on the test set"; Avengers işaretsiz | Bütün seçimler (eşik, epoch, lr, karışım ağırlığı) eğitim bölmesinde; test yalnız ölçüm | farklı (dört değerin lehine) | [P-F4]; [R-peak]; [T-sel] |
| Yönlendiricilerin çalıştırılması | Yayımlanan değerler | Bizde yeniden çalıştırılmadı; depoda bu çalıştırmaların yapılandırması ve logları yok | doğrulanamadı | [R]; bölüm 7 |
| Belirsizlik | Table 11'de yalnız ortalama; standart sapma ya da aralık yok | Bölmeler arası standart sapma ve eşleştirilmiş bootstrap | farklı (anlamlılık testi yapılamaz) | [P-T11]; [T] |
| Yönlendiricinin girdisi | gte-qwen2-7B-instruct gömmeleri | Laya kodlayıcısı (sorgunun ilk 211 + son 212 tokenı) | farklı (yöntemin parçası) | [P] B.2 (ii); E06/E07 README |
| Donanım | A800 (RouterDC ve MODEL-SAT için 8 × A800-80G) | E06: RTX 4070 Laptop; E07: NVIDIA L40S, bf16 | farklı (doğruluk tanımını etkilemez) | [P] B.1, B.3; [T] EXPERIMENTS.md dipnot ⁵ |

[T-sel]: `EXPERIMENTS.md` Özet dipnotları ⁴ ve ⁵ ("eğitim bölmesinden öğrenilir; sonuçlar yalnız
testte ölçülür") ve K11.

## 6. Hüküm

**Evet, bizim Dataset-Avg değerlerimiz Table 11'in Avg sütununun yanına konabilir.** Protokolün
bütün koşulları (aday havuzu, veri kümeleri, bölme fonksiyonu, oran, seed'ler, beş seed ortalaması,
metrik) makalede ve kodda bizimkiyle aynı; aday satırlarının yeniden üretilmesi bunu sayıyla
destekliyor.

| Yöntem | Dataset-Avg (%) | Kaynak | Not |
|---|---:|---|---|
| RouterDC | 61,33 | Table 11 | † test kümesindeki en yüksek skor |
| Best Single (Qwen3-8B) | 68,01 | Table 11 = bizim | aynı değer |
| GraphRouter | 70,29 | Table 11 | † |
| EmbedLLM | 71,24 | Table 11 | † |
| **E06-B** (Mini-Intelligence v1) | **71,35** | E06 README | bizim; ± 1,11 |
| MODEL-SAT | 71,88 | Table 11 | † |
| Avengers | 71,94 | Table 11 | işaretsiz; sinir ağı eğitimi yok |
| **E07-A** | **72,40** | E07 README | bizim; ± 1,06 |
| Dataset Oracle (makalenin tanımı) | 73,10 | Table 11 = bizim | bağlam |
| Oracle | 91,64 | Table 11 = bizim | üst sınır |

Uyarılar (tezde mutlaka yazılmalı):

1. **Yeniden çalıştırılmadı.** Yönlendirici değerleri makaleden alınmıştır; bizde aynı bölmelerde
   çalıştırılmadı. Sorgu bazında çıktıları olmadığı için eşleştirilmiş kıyas yapılamaz.
2. **Aralık yok.** Makale yalnız ortalama verir. Bizim Dataset-Avg standart sapmamız beş bölmede
   yaklaşık 1 puandır (E07-A 1,06). E07-A − Avengers = +0,46, E07-A − MODEL-SAT = +0,52 puan; ikisi de
   bu sapmanın altında. E06-B EmbedLLM (+0,11) ile MODEL-SAT (−0,53) arasındadır. Bu yüzden
   "daha iyi" değil, "aynı düzeyde" denmelidir.
3. **Dört değer iyimser.** RouterDC, EmbedLLM, GraphRouter ve MODEL-SAT'ın değerleri test kümesinde
   seçilmiş checkpoint'lerdendir (Figure 4 †, kod). Bu, kıyası onların lehine çarpıtır. Test
   bilgisini kullanmayan tek yayımlanmış yönlendirici Avengers'tır; en temiz kıyas odur.
4. **Farklı donanım ve girdi.** Yönlendiriciler farklı gömme modeli ve donanımla eğitildi; bizim E06
   ve E07 sonuçlarımız da farklı GPU'larda üretildi. Aday cevapları ve doğruluk tanımı aynı olduğu
   için bu, metriğin anlamını değiştirmez; yalnız yöntem farkıdır.
5. **Yalnız Dataset-Avg.** Makalede Sample-Avg karşılığı yok.
6. **Tablo adı:** "Table 13" değil, "Table 11".

Tez için önerilen cümle: "LLMRouterBench'in performans ayarında (20 aday, 15 veri kümesi, resmî %70/%30
bölmeler, beş seed) yayımlanan değerlerle (Li vd., 2026, Table 11) aynı protokolde, E07-A'nın
Dataset-Avg'si %72,40'tır; en iyi yayımlanan yönlendirici Avengers %71,94'tür. Yayımlanan değerler
yeniden çalıştırılmadı ve aralıkları yoktur; dördü test kümesindeki en yüksek skordur. Fark bizim
bölmeler arası standart sapmamızdan küçüktür; bu nedenle E07-A bu yönlendiricilerle aynı düzeydedir."

## 7. Doğrulanamayanlar

- **Yönlendirici değerlerinin kendisi.** Bizde yeniden çalıştırılmadı. Depoda bu çalıştırmaların
  yapılandırmaları ve logları yok; örnek Avengers yapılandırması makaleden farklı (0,8 ve k=30;
  makale %70/%30 ve k=64).
- **Yönlendiricilerin gerçekten aynı bölmelerde çalıştırıldığı.** Makalenin beyanı (B.2, Table 11
  başlığı), adaptörlerin kodu ve aday satırlarının birebir yeniden üretilmesi bunu güçlü biçimde
  destekler; yönlendirici çıktıları yayımlanmadığı için doğrudan denetlenemedi.
- **Qwen2.5-Coder HumanEval hücresinin nedeni** (makalede yazım hatası mı, veri sürümü farkı mı).
- **"Table 13" adının kaynağı.**
- **Sonraki sürümler.** Denetim v1'e dayanır; makalenin yeni bir sürümü tablo numaralarını
  değiştirebilir.

## 8. Repodaki etkiler

- E05 README (Bulgu 9, "Sınırlılıklar"), E06 README (Bulgu 6), E07 README ("Literatür bağlamı",
  "Oracle değerleri", "Bulgular" 7, "Sınırlılıklar") ve `EXPERIMENTS.md`'ye (kronolojik kayıt, K26,
  teknik notlar, açık konular) bu nota bağlanan tarihli notlar eklendi. Eski metin değiştirilmedi;
  `EXPERIMENTS.md`'deki açık konu üstü çizilerek "çözüldü" diye işaretlendi.
- E07'nin önceden kayıtlı bölümleri (README "Değerlendirme" ve "E07-A ve E07-B" ön kaydı) ve üretilmiş
  çıktılar (`results/tables.md`, `results/e07b_tables.md`, `results/posthoc.md`, `summary.json`
  dosyaları, loglar) "Table 13" adını taşır; kural gereği değiştirilmedi.
- E07 kodundaki `TABLE13` sabiti (`scoring.py` satır 27; `run_e07b.py` ve `posthoc_analysis.py`
  bunu kullanır) ve `table13_dataset_avg*` JSON anahtarları değiştirilmedi. Değerler doğrudur; yalnız
  ad yanlıştır.

## 9. Yeniden üretme

Repo kökünden (CPU, yaklaşık 1,5 dakika; benchmark verisini yükleyen başka betikle aynı anda
çalıştırmayın):

```powershell
.venv\Scripts\python.exe -X utf8 thesis/tools/check_llmrouterbench_table11.py
```

Çıktı: `thesis/notes/llmrouterbench_table11_check.json`.
