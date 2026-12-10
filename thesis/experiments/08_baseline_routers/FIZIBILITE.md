# E08 Fizibilite: Yayımlanmış LLMRouterBench yönlendiricilerini kendimiz çalıştırmak

**Tarih:** 24 Kasım 2026
**İncelenen repo:** `adaptive-llm-routing`, main `4fa3aec`. Benchmark alt modülü `external/LLMRouterBench` commit `c77cb05`.
Yukarı akış (GitHub) `811df08`'de; aradaki iki commit yalnız README ve LICENSE değiştiriyor, kod aynı.
**Nasıl yapıldı:** Yalnız okuma. Tez reposunda hiçbir dosya değiştirilmedi. GPU işi, bulut harcaması ya da `pip install` yapılmadı.
Yapılanlar şunlar:
- Kod ve dokümanlar okundu.
- `pip show` ile ortamlar denetlendi.
- E07 girdi dosyası üzerinde birkaç saniyelik CPU sayımı yapıldı (Ek A).
- Hugging Face ve GitHub API'lerinden dosya listeleri alındı.
- Makalenin (arXiv 2601.07206v1) HTML ekleri okundu.

**Okuyucu:** Tez öğrencisi ve danışman

---

## Yönetici özeti

**Soru:** Table 11'deki yönlendiricileri (Avengers, MODEL-SAT, EmbedLLM, GraphRouter, RouterDC) aynı ortamda ve protokolde
kendimiz çalıştırıp E07-A ile sorgu bazında yan yana koyabilir miyiz?

**Cevap: Beşin üçü için evet, ucuz. İki tanesi bu bütçeyle yapılamaz.**

| Yönlendirici | Girdi | Hesaplama | Seçim testte mi? | Yerelde olur mu? | Tahmini maliyet / süre |
|---|---|---|---|---|---|
| **Avengers** | gte-Qwen2-7B gömmeleri; k-means (k=64); kümede en iyi model | CPU, dakikalar | **Hayır.** Kodda seçim yok. Ama top_k ve β makalede yazmıyor | **Evet** (gömmeler hazırsa) | 0 $; bütün çalıştırmalar < 1 sa CPU |
| **EmbedLLM** | gte gömmeleri (3.584 boyut) + matris ayrıştırma (≈3,7 M parametre; makale "≈12 M" diyor) | Küçük GPU ya da CPU | **Evet.** 512 epoch'un test Dataset-Avg'sinin en yükseği (`mf.py` 497–525) | **Evet** (4070) | 0 $; çalıştırma başı 20–40 dk; 12 çalıştırma ≈ 4–8 sa GPU |
| **GraphRouter** | gte gömmeleri + model ve görev açıklamalarının gömmeleri. **Veri kümesinin kimliği girdide** | Küçük GPU (≈0,1 M parametre, 10.000 epoch) | **Evet.** Her epoch testte ölçülür, en iyi test checkpoint'i saklanır (`graph_nn.py` 121–127, 156, 207, 275) | **Evet, ama** resmî adaptörün CSV'si ≈ 34 GB, RAM'e sığmaz. Sarmalayıcı yazmak ve `torch_geometric` kurmak gerekir | 0 $; çalıştırma başı 15–40 dk; ≈ 14 çalıştırma ≈ 4–9 sa GPU |
| **RouterDC** | gte-Qwen2-7B'nin **tam fine-tuning'i** (7,6 milyar parametre). Dosya adında "mdeberta" geçse de durum bu | 8 × A800-80G, DeepSpeed | **Evet.** `test_dataset_avg` (603–613) | **Hayır** | ≈ 150–300 $ (çoklu H100) |
| **MODEL-SAT** | Qwen2.5-7B-Instruct + gte-Qwen2-7B, ikisi birlikte fine-tune edilir (≈14 milyar parametre) | 8 × A800, DeepSpeed ZeRO-2 | **Evet.** `VAL_FILE=./data/seed42/test.json` (`train.sh` 9) | **Hayır** | ≈ 1.000–2.500 $ |

**Kilit bulgular**

1. **Önceden hesaplanmış gömme yok.**
   - Veri klasöründe yalnız 700 JSON dosyası var.
   - HF veri kümesi `NPULH/LLMRouterBench` yalnız şunları içeriyor: `bench-release.tar.gz` (1,28 GB), `LICENSE`, `download.md`.
   - Repoda da gömme yok.
   - Yazarlar gömmeleri **kendilerine ait bir Volcengine API ucundan** almış ve bir MySQL önbelleğinde tutmuş (`config/embedding_config.yaml`).
   - Bu yüzden gömmeleri kendimiz hesaplamalıyız. Laptopta olmaz; Modal L40S'te **≈ 1–2 $** (üst sınır 5 $), toplam süre yaklaşık 1 saat.
2. **Testte seçim kodda açıkça var.** Dört yönlendiricinin kodunda checkpoint ya da adım seçimi test kümesinde yapılır (Bölüm 1). Avengers'ta seçim adımı yok.
3. **Table 11'i üreten çalıştırma ayarları repoda yok.**
   - Avengers örnek ayarı k=30 ve %80 bölme kullanır. Ayrıca var olmayan bir dosyaya işaret eder: `config/embedding_config_qwen3.yaml`.
   - GraphRouter'ın açıklama dosyası yalnız 13 ticari modeli ve 15 veri kümesinin 4'ünü kapsar. Kod varsayılanı 2.000 epoch, makale 10.000 der.
   - RouterDC'nin `train_scripts/` klasörü ve `ds_config.json` dosyası yok.
   - EmbedLLM'de makale batch'i 32.768, kod varsayılanı 2.048.
4. **GraphRouter test sorgusunun hangi veri kümesinden geldiğini bilir.** Her sorgu düğümüne veri kümesi açıklamasının gömmesi eklenir (`graph_nn.py` 17–23). E07-A, Avengers ve EmbedLLM bu bilgiyi görmez. Adil kıyasta bu not edilmeli.
5. **Değerlendirme birimi farklı.**
   - Adaptörler aynı metni taşıyan kayıtları tek "prompt" yapar. Toplam 14 tekrar grubu var; 6'sında 20 modelin skorları kayıtlar arasında farklı (finqa 5, korbench 1).
   - E07 ise 11.481 kaydın her birini ayrı değerlendirir.
   - Etki çok küçük. Yine de adil kolda kayıt düzeyinde çalışılmalı; replikasyonda prompt düzeyinden kayda geri eşlenmeli.
6. **Bütçe.** Ucuz üç yönlendiricinin toplamı yaklaşık **7–9 ajan-günü**, **8–17 sa yerel GPU** ve **1–5 $ Modal** tutar. RouterDC ve MODEL-SAT'ı yeniden çalıştırmak bütçenin 10–100 katı. Bu ikisi için yayımlanan değerler (†) kalmalı.

**Öneri:**
- **Aşama 1:** gömmeleri hesapla. Sonra Avengers, EmbedLLM ve GraphRouter'ı iki kolda çalıştır:
  - (a) **replikasyon**: makaledeki gibi, test kümesinde tepe değer seçimiyle;
  - (b) **adil kıyas**: E07'nin aynı iç %85/%15 bölmesiyle, seçim yalnız doğrulamada.
- İki ucuz kontrol de eklenebilir: gte-kNN ve E07 başlığının donuk gte gömmeleri üzerinde eğitilmesi.
- **Aşama 2 (ağır):** önerilmez. İstenirse RouterDC'nin orijinal kodlayıcılı (mDeBERTa-v3-base) sürümü yerelde 0 $'a yapılabilir. Bu sürüm Table 11'in replikasyonu sayılmaz.

---

## 1. Benchmark'ın sağladığı yönlendiriciler

README "10 yönlendirici" der (`README.md` 41, 56):
- RouterDC, EmbedLLM, MODEL-SAT, Avengers, HybridLLM, FrugalGPT, RouteLLM, GraphRouter, Avengers-Pro, OpenRouter.

Kodda bunların karşılığı şöyle:
- `baselines/` altında 8 algoritma klasörü var. AvengersPro klasörü Avengers ve Avengers-Pro'yu birlikte içerir; Best-route-llm klasörü HybridLLM'dir.
- `baselines/adaptors/` altında 9 adaptör var. Dokuzuncusu `routerembedding_adaptor.py`; yalnız veri hazırlar ve algoritma klasörü yok.
- OpenRouter ticari bir hizmettir ve kodu yoktur.

Table 11'deki (performans ayarı) beş yönlendirici şunlardır: RouterDC, EmbedLLM, GraphRouter, MODEL-SAT ve Avengers. Makale (Ek B.3) bunları performans ayarının yönlendiricileri olarak sayar.

### 1.1 Ortak noktalar (bütün adaptörler)

- **Bölme:** Hepsi `BaselineDataLoader.split_by_dataset_then_prompt`'u çağırır. Avengers 80, EmbedLLM 151, GraphRouter 246, MODEL-SAT 106, RouterDC 105. Varsayılan oran 0,8'dir; `--split-ratio 0.7` verilmelidir. Bu bölme E03 ve E07'nin test kümeleriyle aynıdır (karşılaştırılabilirlik notunda doğrulandı).
- **Gömme:** Adaptörler gömmeyi `generators.factory.create_generator` üzerinden **OpenAI uyumlu bir API'den, metin metin** ister:
  - `generators/generator.py` 457–593;
  - API ucu `config/embedding_config.yaml`'da (Volcengine, `HUOSHAN_API_KEY`, MySQL önbelleği);
  - talimat (instruction) eklenmez;
  - tiktoken ile son 25.000 token tutulur. Bizim en uzun sorgumuz 2.809 token olduğundan kırpma hiç olmaz.
- **İçe aktarma zinciri:** `baselines/adaptors/__init__.py` bütün adaptörleri birlikte içe aktarır. Bu yüzden yalnız Avengers adaptörünü çalıştırmak için bile torch, pandas, openai, tiktoken, tenacity, loguru ve pyyaml gerekir. Bunların hepsi ortamlarımızda kurulu.
- **Windows:** Veri JSON'ları kodlama belirtilmeden açılır. `-X utf8` şart; tez kuralı zaten bunu ister.

### 1.2 Kurulu paketler (`pip show`)

- NEW `.venv` torch'u ve diğer paketleri OLD ortamdan `.pth` ile alır. Bu yüzden iki ortamın paket listesi aynıdır.
- **Kurulu:** torch 2.14.0+cu130, transformers 5.17.0, scikit-learn 1.9.1, numpy 2.5.3, pandas 2.2.3, pyarrow, loguru, tiktoken 0.14, openai 2.54, tenacity, httpx, PyMySQL, PyYAML, datasets 5.0.1, joblib, scipy.
- **Kurulu değil:** `torch_geometric`, `deepspeed`, `wandb`, `sentence-transformers`, `accelerate`, `peft`, `bitsandbytes`, `flash-attn`, `matplotlib`, `seaborn`.
- Modal istemci ortamında yalnız `modal 1.6.4` var.

### 1.3 Avengers (AAAI'26)

- **Ne:** Eğitim sorgularının gömmelerini k-means ile kümeler. Her kümede eğitim doğruluğuna göre modelleri sıralar. Test sorgusunu en yakın kümenin en iyi modeline gönderir. Sinir ağı eğitimi yoktur.
- **Giriş noktaları:**
  - Adaptör: `python -m baselines.adaptors.avengerspro_adaptor --config … --seed S --split-ratio 0.7`. `train.jsonl`, `test.jsonl` ve `baseline_scores.json` yazar.
  - Yönlendirici: `python -m baselines.AvengersPro.simple_cluster_router --config <json> --output <json>`.
  - Çekirdek kod: k-means 343–347 (`random_state=seed`, `n_init=10`); yönlendirme 485–533.
- **Hiperparametreler:**
  - Makale (Ek B.3): "k-means clustering is applied with k=64".
  - Örnek ayar `config/simple_config_small_models.json`: `n_clusters: 30`, `top_k: 1`, `beta: 9.0`, `max_router: 1`, yol `seed42_split0.8`.
  - **top_k ve β makalede yok.** top_k=1 ise β'nın etkisi olmaz.
- **Girdi:** gte-Qwen2-7B gömmeleri, L2 normalize (`Normalizer`, 336–337). Gömme önbelleği hazır doldurulabilir: sınıf düzeyindeki `_global_embedding_cache` (81–82, 234–236).
- **Testte seçim:** Kodda yok. Tek seçim k'dır ve makale k=64 der. k'nın nasıl seçildiği yazmıyor; repoda bir küme ablasyonu var (`ablation/run_cluster_ablation.py`). Figure 4'te Avengers † taşımaz.
- **Hesaplama:** 8.000 × 3.584 matriste k-means. CPU'da saniyeler ile 1 dakika arası. Yerelde olur.
- **Bilinen sorunlar:**
  - Örnek ayar var olmayan `config/embedding_config_qwen3.yaml` dosyasına işaret eder. Dosya açılmaya çalışılınca hata olur.
  - Bu dosyanın adı Qwen3-Embedding'i çağrıştırıyor. Bazı çalıştırmalarda başka bir gömme modeli kullanılmış olabilir. Makale gte-Qwen2-7B der. Bu bir belirsizlik.
  - Sorgu `(dataset, prompt)` olarak gruplanır; tekrarlar tek satıra iner.

### 1.4 EmbedLLM (ICLR'25)

- **Ne:** Her model için öğrenilen bir vektör ile sorgu gömmesinin izdüşümü çarpılır. Doğrusal bir sınıflayıcı "bu model bu soruyu çözer mi?" diye tahmin eder. Yönlendirme logit farkının en büyük olduğu modeli seçer. Modelin adı `TextMF`, `mf.py` 33–61.
- **Giriş noktaları:**
  - Adaptör: `python -m baselines.adaptors.embedllm_adaptor …`. `question_order_ours.csv`, `train_ours.csv` ve `test_ours.csv` yazar, ayrıca API'den `question_embeddings.pth` üretir.
  - Eğitim: `algorithm/mf.py --eval-mode router`.
- **Varsayılanlar ve makale:**
  - Kod varsayılanları (`mf.py` 649–653): embedding-dim 1.024, alpha 0,05, batch 2.048, 512 epoch, lr 1e-4.
  - Makale (Ek B.3): "batch size increased to 32,768", "~12M trainable parameters".
  - Varsayılan boyutla parametre sayısı ≈ 3,7 M. Makaledeki ≈ 12 M, embedding-dim ≈ 3.300–3.584 ile tutar. Yani boyut belirsiz.
  - `--model-num` varsayılanı 112. 20 verilmeli; verilmezse yalnız sayaç dizisi büyür, sonuç değişmez.
- **Girdi:** Sabit (eğitilmeyen) gte-Qwen2-7B gömme tablosu. `text_dim=3584` koda gömülü (34).
- **Testte seçim (kanıt):**
  - 397–399: `best_test_accuracy` takibi başlar.
  - 489–490: her epoch'ta test kümesinde yönlendirme değerlendirilir.
  - 498: "# Track best test accuracy using dataset-level average accuracy".
  - 499: `if dataset_avg_acc > best_test_accuracy:`.
  - 514: `"best/dataset_avg_accuracy"`; 518–521: en iyi model `_best.pth` olarak kaydedilir.
  - Yayımlanan değer 512 epoch'un test tepesidir.
  - **Doğrulamayla seçim için:** test yükleyicisi yerine iç doğrulama yükleyicisi verilir; seçilen epoch'un durumu saklanır ve test yalnız bir kez ölçülür. Algoritma koduna dokunmadan bir sarmalayıcıyla yapılabilir.
- **Hesaplama:**
  - Model küçük; gömme tablosu 11.481 × 3.584 fp32 ≈ 165 MB. 8 GB GPU'ya rahat sığar.
  - Süreyi her epoch'taki değerlendirme belirler: eğitim kümesi (≈ 8.000 sorgu) ve test (3.450), her sorgu için ayrı bir ileri geçiş. 512 epoch'ta toplam ≈ 5,9 M küçük ileri geçiş eder.
  - 4070'te çalıştırma başı tahminen 20–40 dk; CPU'da 1–2 sa. Değerlendirme vektörleştirilirse dakikalara iner; sayılar aynı kalır.
- **Bilinen sorunlar:**
  - `import wandb` en üstte (7) ve `wandb.init` (678) var; wandb kurulu değil. Taslak (stub) bir modül ya da `WANDB_MODE=disabled` gerekir.
  - `train()` global `args`'a bakar (`args.train_data_path`); yalnız betik olarak çalışır.
  - README `environment.yml`'den söz eder ama dosya yok.
  - `knn.py` bir yönlendirici değil, modele göre doğruluk tahmincisidir. Ayrıca bozuk: `args.train_csv` diye bir argüman yok.
  - Adaptör prompt'ları **yalnız metne göre** gruplar. Bizim veride iki veri kümesinde ortak metin yok (Ek A), yani bu sorun çıkarmaz.

### 1.5 GraphRouter (ICLR'25)

- **Ne:** Sorgu, görev (veri kümesi) ve model düğümlerinden oluşan bir graf kurulur. Kenar özellikleri skor ve maliyettir. Bir GNN (`GeneralConv` × 2) her (sorgu, model) kenarının "en iyi model" olma olasılığını tahmin eder. Graf transdüktiftir: test sorguları grafta düğüm olarak bulunur ama skor kenarları görünmez.
- **Giriş noktaları:**
  - Adaptör: `python -m baselines.adaptors.graphrouter_adaptor --baseline-config … --graphrouter-config … --embedding-config … --seed S`.
  - Eğitim: `run_exp.py --config_file configs/<…>.yaml`.
- **Ayarlar:**
  - `configs/config.yaml`: seed 1881, `train_epoch: 2000`, `llm_num: 13`, lr 3e-4, wd 1e-4, `embedding_dim: 8`, `batch_size: 32` (her epoch'ta 32 maskeli ileri geçiş), `split_ratio: [0.7, 0.0, 0.3]`.
  - Makale: "increase the number of training epochs to 10,000", "≈0.1M parameters", birden çok en iyi modeli birlikte işaretleyen (multi-hot) etiketler. Multi-hot kodda var: `multi_task_graph_router.py`'deki "PATCH".
- **Girdi:**
  - Sorgu gömmesi (gte);
  - görev açıklamasının gömmesi, yani **veri kümesi kimliği**;
  - modelin metin açıklamasının gömmesi.
- **Testte seçim (kanıt):**
  - `model/graph_nn.py` 121–127: "data_validate is kept for compatibility but will be empty (validation set removed). Model selection is now based on test set performance."
  - 156: "# Evaluate on test set for model selection".
  - 207: `if test_result_for_ckpt > best_test_result:`. Ölçüt, seçilen modelin ortalama skoru; yani Sample-Avg'ye denk.
  - 275: "BEST TEST CHECKPOINT METRICS (used for model selection)".
  - Config 24: "Removed validation set, merged into test set".
  - **Doğrulamayla seçim için:** grafa açık fit/doğrulama/test maskeleri verilir ve seçim doğrulama kenarlarında yapılır. `mask_validate` kodda zaten var ama kullanılmıyor. Yalnız `split_data` (oranla, sırayla bölen kod) bir sarmalayıcıda yeniden yazılmalı. Çünkü E06'nın iç bölmesi veri kümesine göre katmanlı değil.
- **Hesaplama:**
  - Model ≈ 0,1 M parametre. Graf ≈ 11.500 sorgu düğümü ve ≈ 230.000 kenar.
  - 10.000 epoch × (32 + 4) ileri geçiş. 4070'te tahminen 15–40 dk; CPU'da saatler.
  - Bellek ≈ 1 GB GPU.
- **Bilinen sorunlar (önemli):**
  - **Açıklamalar eksik.** `configs/adaptor_config.yaml` yalnız 13 ticari modelin açıklamasını içerir; 20 küçük modelin hiçbiri yok. Görevlerden yalnız aime, gpqa, livecodebench ve mmlupro var; 11 veri kümesi ve ARC eksik. Adaptör eksik açıklamada `KeyError` verir.
  - README'nin işaret ettiği `adaptor_config_seed_42.yaml` ve `config_seed_42_PF.yaml` yok. Yazarların kullandığı açıklama metinleri bilinmiyor.
  - Etkisi muhtemelen küçük: 20 farklı açıklama vektörü öğrenilen bir doğrusal katmandan geçer. Pratikte modelin kimliği gibi davranır; görev vektörü de veri kümesinin kimliği gibi.
  - **Bellek patlaması.** Adaptör her (sorgu, model) satırına 3.584 sayılık gömmeyi metin olarak iki kez yazar: ≈ 229.000 satır × 2 × ~75 KB ≈ **34 GB CSV**. `prepare_data_for_GNN` bütün satırları `json.loads` ile Python listelerine çevirir: ≈ 1,6 milyar Python float'ı, 50 GB'tan fazla RAM. 15 GB RAM'li laptopta olmaz. Çözüm: aynı sayıları doğrudan dizi olarak kuran bir sarmalayıcı. Küçük bir alt kümede orijinal yolla bit bit karşılaştırılarak doğrulanır.
  - `run_exp.py` 15'te `wandb.login(key='')` var. wandb kurulu değil. Sarmalayıcı `graph_router_prediction`'a taslak bir wandb nesnesi verebilir; sınıf wandb'yi parametre olarak alıyor.
  - `torch_geometric` kurulu değil. `GeneralConv` saf Python'dur, uzantı paketi gerekmez. torch 2.14 ile uyumu denenmemiş; risk var.
  - CUDA'da scatter işlemleri deterministik değildir. Çalıştırmalar bit düzeyinde tekrarlanmaz.

### 1.6 RouterDC (NeurIPS'24)

- **Ne:** Bir kodlayıcı ve her model için öğrenilen bir vektör kullanılır. İki karşıtlı (contrastive) kayıpla, sorgu–model ve sorgu–küme, en uygun modele yakınlaştırılır. Küme kimlikleri adaptörde gte gömmeleriyle k-means'ten gelir.
- **Kod:** `train_router_mdeberta_7b.py`. Adı yanıltıcı:
  - 456: `MODEL_NAME = "/fs-computility-new/Uma4agi/shared/models/gte_Qwen2-7B-instruct"`. Yazarların küme sunucusundaki sabit bir yol.
  - 463–465: bütün parametreler `requires_grad = True`.
  - 478: `hidden_state_dim=3584`, son token havuzlama.
  - Makale: "~7B trainable parameters", 8 × A800-80G, cihaz başına batch 8.
- **Testte seçim (kanıt):**
  - 581: eğitim değerlendirmesi; 586: test değerlendirmesi.
  - 603: "# Use test_dataset_avg as the metric".
  - 612–613: "# Track best model based on dataset-level average", `if average > max_average`.
- **Hesaplama:**
  - 7,6 milyar parametrenin AdamW ile tam fine-tuning'i ≈ 120 GB optimizer durumu demek. En az 2–4 × H100-80GB ve ZeRO-3 gerekir.
  - Adım sayısı bilinmiyor; `train_scripts/` yok. Kod varsayılanı 1.000 adım × 64 örnek × 512 token. Her 50 adımda bütün eğitim ve test kümelerinde değerlendirme var.
  - Tahmin ≈ 3·10¹⁸ FLOP; bu çalıştırma başı ≈ 3–5 H100-saati, yani ≈ 12–20 $ eder. İki kol, 5–6'şar çalıştırma: **≈ 150–300 $**.
- **Bilinen sorunlar:**
  - `train_scripts/` ve `ds_config.json` yok.
  - `init_process_group(backend='nccl')` (425): yalnız Linux'ta çalışır.
  - deepspeed ve wandb kurulu değil.
  - `training_samples_per_dataset=1000`: her veri kümesi 1.000 örneğe tekrarlanır ya da **kırpılır** (`RouterDataset` 49–52).
- **Not:** Yayımlanan değer 61,33. Beşin en düşüğü; yeniden çalıştırmanın getirisi de düşük.

### 1.7 MODEL-SAT (AAAI'25)

- **Ne:** Her (sorgu, model) çifti için bir LLM'e (Qwen2.5-7B-Instruct) "bu model bu soruyu çözer mi? Yes/No" sorulur. Modelin "yetenek tanımı", gte-Qwen2-7B ile gömülüp bir MLP ile LLM'in girdi uzayına taşınır. Yetenek tanımı MMLU-Pro eğitim doğruluklarından üretilen bir cümledir (`generate_model_descriptions.py`).
- **Kod ve ayar:**
  - `model_sat_train.py`, `scripts/train.sh`.
  - 1.000 adım yalnız projektör eğitilir; sonra LLM ve gömme modeli de açılır (lr 1e-6). Projektör lr 1e-5, 5 epoch.
  - 8 GPU, cihaz başına batch 4, bf16, ZeRO-2. Makale "≈14B trainable parameters" der.
- **Testte seçim (kanıt):**
  - `scripts/train.sh` 9: `VAL_FILE=${VAL_FILE:-"./data/seed42/test.json"}`.
  - `model_sat_train.py` 770–778: her 3.000 adımda checkpoint kaydedilir ve "validation" (yani test) kümesinde ölçülür. README "2.000" der; kod 3.000.
  - Yayımlanan değer bu ölçümlerin tepesi.
- **Hesaplama:**
  - ≈ 160.000 (sorgu, model) çifti × 5 epoch ≈ 800.000 dizi, ortalama ≈ 480 token. İki 7B model birlikte eğitilir; her 3.000 adımda 69.000 çiftlik değerlendirme yapılır.
  - Toplam ≈ 3·10¹⁹ FLOP. Seed başına ≈ 30 H100-saati, yani ≈ 120 $. İki kol ve 5 seed: **≈ 1.000–2.500 $**. 8 × 80 GB bellek gerekir.
- **Bilinen sorunlar:**
  - Model yolları yer tutucu (`/path/to/...`).
  - `num_proc=32`, NCCL ve deepspeed gerekir.
  - Sorgu kırpılmaz (`truncation=False`).

### 1.8 Table 11'de olmayanlar

| Yönlendirici | Durum |
|---|---|
| HybridLLM (`Best-route-llm`) | İkili yönlendirici; adaptör tam 2 model ister. Makalede Qwen3-235B ile GPT-5 arasında. gte-7B fine-tuning'i, 8 GPU. Performans ayarına uymaz |
| FrugalGPT | İkili kademeli yapı; gte-7B puanlayıcı fine-tuning'i. Performans–maliyet ayarı |
| RouteLLM (MF) | Hafif (≈ 460 bin parametre) ama ikili (güçlü/zayıf). 20 modelli yönlendirmeye uymaz |
| Avengers-Pro | Avengers'ın maliyetli sürümü (`balance_cluster_router.py`); performans ayarında Avengers'la neredeyse aynı |
| OpenRouter | Ticari API; kodu yok |
| `routerembedding_adaptor` | Yalnız veri hazırlar; algoritması yok |

**Sonuç:** Repoda 20 modelli performans ayarına uyan "ucuz ek" (kNN ya da MLP yönlendirici) yok. EmbedLLM'in `knn.py`'ı yönlendirici değil.

---

## 2. Gömme planı

### 2.1 Ne gömülecek

| Metin | Sayı |
|---|---:|
| 15 veri kümesinin farklı (veri kümesi, prompt) metinleri | 11.467 |
| ARC-Challenge (aktarım çalıştırması) | 1.172 |
| GraphRouter: 20 model açıklaması + 16 görev açıklaması (15 + ARC) | 36 |
| **Toplam** | **≈ 12.675** |

- Uzunluk (E07 girdi dosyasının 12.653 satırı, tiktoken cl100k): toplam ≈ **5,04 M token**. Ortalama 398, medyan 257, %95'lik 1.176, en uzun **2.809**.
- Benchmark'ın kırpma eşikleri (25.000 ya da 7.500 token, sondan tutulur) hiç devreye girmez. Qwen tokenizer'ında toplamın ≈ 5–6 M token olması beklenir.

### 2.2 Model

- `Alibaba-NLP/gte-Qwen2-7B-instruct`, revizyon `a8d08b36ada9cacfe34c4d6f80957772a025daf2` (sabitlenmeli).
- 7.612.620.288 parametre. Dosyalar **F32 safetensors, toplam 30,46 GB indirme**.
- Gizli boyut 3.584. `is_causal: false` (çift yönlü dikkat). sentence-transformers modülleri: Transformer → son token havuzlama → L2 normalize. Varsayılan talimat yok (`default_prompt_name: null`).
- Uzak kod (`modeling_qwen.py`, `trust_remote_code`) kullanılır. Model kartı transformers 4.39–4.41 ve sentence-transformers 2.7.0 ile test edilmiş. **transformers 5.x ile bozulabilir;** Modal imajında eski sürüm sabitlenmeli.

### 2.3 4070 neden olmaz

- bf16/fp16 ağırlıklar ≈ **15,2 GB**; 8 GB VRAM'e sığmaz.
- CPU'da bf16 için 15,2 GB RAM gerekir, var olan ≈ 15 GB. fp32 30 GB ister. CPU'da hız da günlerle ölçülür.
- 4-bit NF4 (≈ 5 GB) sığar ama **sayıları değiştirir.** k-means atamaları ve EmbedLLM girdileri kayar; replikasyon için kabul edilemez. Yalnız keşif amaçlı olabilir.

### 2.4 Modal planı (önerilen)

1. **İndirme (yalnız CPU fonksiyonu):** modeli bir Modal Volume'una indir. 30,5 GB indirirken GPU parası ödenmez. Birkaç dakika, ≈ 0,1 $.
2. **Gömme (L40S, 1,95 $/sa):**
   - Modeli bf16 yükle (3–5 dk).
   - Metinleri uzunluğa göre sırala ve sabit token bütçeli batch'lerle göm.
   - Hesap ≈ 5,5 M token × 15,2 GFLOP ≈ 8·10¹⁶ FLOP. L40S'te etkin ≈ 100–150 TFLOPS ile **10–20 dk**.
   - Çıktı float32 [N, 3.584], L2 normalize.
3. **Duyarlılık denetimi (aynı iş, 500 metinlik katmanlı alt küme):**
   - (i) fp32 ve bf16;
   - (ii) çift yönlü ve nedensel (causal) dikkat;
   - (iii) iki farklı batch düzeni.
   - Kosinüs benzerliği ve k-means atama uyumu raporlanır. +5–10 dk.
4. **Tahmini maliyet:** 25–40 dk GPU ≈ 0,8–1,3 $; CPU ve RAM payı ≈ 0,2 $ (E07'deki ≈ 0,17 $/sa). **Beklenen ≈ 1–2 $; ön kayıtta üst sınır 5 $.** A100-40GB da olur (2,10 $/sa, benzer süre).
5. **`--detach` ile çalıştırılır.** İş başladıktan sonra bilgisayarı kapatmanın güvenli olduğu kullanıcıya söylenir. E07'nin `cloud/modal_e07.py` düzeni (imaj, Volume, detach, sonuç çekme) yeniden kullanılabilir.

### 2.5 Ön kayıt için gömme kararı

- **Birincil varyant:** model kartındaki resmî sentence-transformers yolu:
  - çift yönlü dikkat, son token havuzlama, L2 normalize;
  - **talimat yok** (benchmark API'ye ham metin gönderir);
  - bf16 ağırlık; kırpma yok.
- **Neden belirsizlik var:** Yazarların API'sinin hangi motorla (vLLM, TEI, başka bir şey), hangi dikkat kipiyle ve hangi hassasiyetle çalıştığı bilinmiyor. vLLM dokümanı gte-Qwen2-7B için çift yönlü dikkatin elle açılması gerektiğini söyler (`--hf-overrides '{"is_causal": false}'`); varsayılan nedenseldir.
- **Kural:** Avengers replikasyonu toleransın dışında kalırsa ikinci varyant (nedensel dikkat) yalnız bir kez denenir. İki varyant da raporlanır. Bu kural ön kayıtta yazılır.
- **Not:** Bu seçim baselinelerin girdisini test sonucuna bakarak ayarlamak olur. Ancak kural önceden yazılıyor ve baselinelerin **lehinedir** (E07-A'nın değil).

### 2.6 Saklama ve besleme

- **Dosyalar:**
  - `gte_qwen2_7b.npy` (≈ 181 MB float32);
  - her metnin SHA-256'sı;
  - bir manifest: model revizyonu, paket sürümleri, dtype, dikkat kipi, havuzlama, batch düzeni, GPU, süre, çıktı SHA-256'sı.
- 181 MB, GitHub'ın 100 MB sınırını aşar. Dosya gitignored `data/` altında ve Modal Volume'unda durur; repoya yalnız manifest girer. Bkz. açık soru 8.
- **Alt modüle dokunulmaz.** Gömmeler sarmalayıcılarla verilir:
  - Avengers: `_global_embedding_cache` önceden doldurulur;
  - adaptörlerde `create_generator`, önbellekten okuyan ve eksik metinde hata veren bir üreteçle değiştirilir; ağ çağrısı olmaz;
  - EmbedLLM `.pth` dosyası ve GraphRouter dizileri önbellekten kurulur.

---

## 3. Adil protokol tasarımı (ön kayıt taslağı)

### 3.0 Ortak girdi: tek doğruluk kaynağı

- `thesis/experiments/07_deep_finetune_long_context/inputs/e07_inputs.json.xz` kullanılır:
  - `json_sha256 724f578e…`, `keys_sha256 d1f3da93…`, `prompts_sha256 10366436…`, `score_matrix_sha256 c0e85ce8…`;
  - 12.653 satır, 20 ikili sonuç;
  - yedi çalıştırmanın train, test, fit ve doğrulama indeksleri. Bunlar E06'nın `inner_partition`'ıdır: %15, tam prompt metnine göre gruplu, seed = bölme seed'i; aktarımlarda 42.
- Bölme boyutları:

| Çalıştırma | Eğitim (fit) | Doğrulama | Test |
|---|---:|---:|---:|
| Resmî bölmeler (5 seed) | 6.825–6.830 | 1.203–1.206 | 3.448–3.450 |
| LiveCodeBench dışarıda | 8.862 | 1.564 | 1.055 |
| ARC dışarıda | 9.759 | 1.722 | 1.172 |

- E07-A'nın sorgu bazlı skorları `artifacts/routes.csv.gz`'deki `D423_raw_score` sütunudur. Bu çalışmada yeniden hesaplandı: **Sample-Avg 70,78, Dataset-Avg 72,40.**

### 3.1 (a) Replikasyon kolu: makalenin yaptığı gibi

- **Amaç:** Kurulumumuzu doğrulamak. Bizim veri, bölme ve gömmelerimizle Table 11'e yaklaşabiliyor muyuz?
- **Resmî adaptörler** kullanılır: `--split-ratio 0.7`, seed'ler 42, 999, 2024, 2025, 3407; gömmeler önbellekten. Eğitim bütün dış eğitim kümesinde (%70) yapılır. **Seçim, makaledeki gibi testte.**
  - **Avengers:** k=64, top_k=1, β=9, max_router=1, seed = bölme seed'i.
  - **EmbedLLM:** `--eval-mode router --batch-size 32768 --num-epochs 512 --learning-rate 1e-4 --alpha 0.05 --model-num 20`. Birincil `--embedding-dim 1024` (kod varsayılanı); ikincil 3.584 ("≈12 M parametre" ile tutar). Kaydedilenler: `best/dataset_avg_accuracy` (test tepesi) ve son epoch.
  - **GraphRouter:** "Performance First", **10.000 epoch**, `llm_num: 20`, diğerleri `config.yaml`'daki gibi (seed 1881). Açıklama metinlerini biz yazarız ve önceden kaydederiz: model kartlarından birer cümle, benchmark sonucu içermez. Kaydedilenler: en iyi test checkpoint'inin Dataset-Avg'si ve son epoch.
- **Tolerans (öneri):**

| Fark (5 seed ortalaması Dataset-Avg − Table 11 Avg) | Hüküm |
|---|---|
| ≤ 1,0 puan | "yeniden üretildi" |
| 1,0–2,0 puan | "kısmen" |
| > 2,0 puan | "üretilemedi" |

- Toleransın gerekçesi:
  - Bizim bölmeler arası standart sapmamız ≈ 1,06.
  - Makalenin Table 10'unda gömme modelini değiştirmek (gte → MiniLM) Avengers'ı 0,91, EmbedLLM'i 0,29, GraphRouter'ı 2,24 puan değiştirmiş.
  - Ayrıca 15 veri kümesi hücresi tek tek, betimsel olarak karşılaştırılır.
- **Sıra:** Önce Avengers çalıştırılır. Testte seçim içermeyen tek yönlendirici o; gömme hattının en temiz denetimi odur.
- **Ölçü:** Hem kodun kendi ölçüsü (prompt düzeyi) hem kayıt düzeyine geri eşlenmiş ölçü raporlanır. Tekrar grupları 14; fark yüzde birin altında beklenir.

### 3.2 (b) Adil kıyas kolu: aynı bilgi

- **Eğitim** yalnız **fit** satırlarında. **Bütün seçimler** yalnız **doğrulama** satırlarında. **Test** seçilen durumla **bir kez** ölçülür. Bu kural E07-A ile birebir aynıdır.
- **Birim:** kayıt (11.481 + aktarım). Tekrarlar E07'deki gibi ayrı satırdır.
- **Seçim ölçütü:** Her yönlendiricinin **kendi doğal ölçütü**, test yerine doğrulamada hesaplanır:
  - EmbedLLM: doğrulama Dataset-Avg'si;
  - GraphRouter: doğrulamada seçilen modelin ortalama skoru.
  - E07-A ise doğrulama BCE'siyle seçildi. Bu fark yöntemin parçasıdır ve yazılır.
- **Hiperparametre bütçesi E07'nin aynısı.** E07'de lr yalnız seed 42'nin iç doğrulamasında seçildi; epoch her çalıştırmada kendi doğrulamasında seçildi. Baselinelere de aynısı verilir: tek küçük ızgara, yalnız seed 42 doğrulamasında seçilir, sonra bütün çalıştırmalarda sabit kalır.
  - Avengers: k ∈ {16, 32, 64, 128} × top_k ∈ {1, 3}, β = 9. CPU'da dakikalar.
  - EmbedLLM: embedding-dim ∈ {1.024, 3.584} × lr ∈ {1e-4, 1e-3}, batch 32.768, en çok 512 epoch. Epoch her çalıştırmada doğrulamayla seçilir.
  - GraphRouter: makale ayarı, ızgara yok; checkpoint her çalıştırmada doğrulamayla seçilir. İsteğe bağlı lr ∈ {3e-4, 1e-3}.
- **GraphRouter'ın veri kümesi bilgisi:** Ana çalıştırma makaledeki gibidir (görev düğümü var). İsteğe bağlı ve ucuz bir ablasyon da yapılabilir: bütün sorgulara aynı görev vektörü verilir. Bu sürüm E07-A ile aynı bilgiyi görür. Ablasyon ön kayıtta "ikincil" diye işaretlenir.

### 3.3 Ölçüler ve istatistik

- **Ana tablo:** Her yönlendiricinin 5 resmî bölmede Sample-Avg ve Dataset-Avg'si (ortalama ± standart sapma); veri kümesi başına tablo (15 sütun).
- **Eşleştirilmiş bootstrap:** E07-A − X, her bölmede ayrı. E07 `scoring.paired_ci` aynen kullanılır: B = 2.000, seed 0, birim sorgu. Sample-Avg aralığı katmansız, Dataset-Avg aralığı veri kümesine göre katmanlı yeniden örneklemeyle.
- **Sağlamlık kuralı:** %95 aralık 0'ı aynı yönde **en az 3/5 bölmede** dışlarsa sonuç "sağlam"dır (`summarize_pairs`, `ROBUST_MIN_SPLITS = 3`).
- **Birincil kıyaslar (önceden):** E07-A − Avengers, E07-A − EmbedLLM, E07-A − GraphRouter, adil kolda, **Dataset-Avg** (Table 11 ile aynı ölçü). Sample-Avg ikincil. Diğer bütün kıyaslar keşif amaçlıdır.
- **"Test tepesi iyimserliği"** (ikincil, betimsel):
  - (i) Replikasyon kolunda test tepesi − son epoch. Aynı eğitim verisinde yalnız seçimin etkisini verir.
  - (ii) Replikasyon (son epoch) − adil kol. Veri boyutu (%100 ve %85) ile doğrulamada seçimin birlikte etkisini verir.
  - Bu, Table 11'deki † işaretinin sayısal karşılığıdır.
- **Aktarım (isteğe bağlı ama ucuz, önerilir):** LiveCodeBench dışarıda ve ARC dışarıda çalıştırmaları üç yönlendirici için de yapılır. Dışarıda tutulan kümede doğruluk, E07-A ve Best Single'a karşı bootstrap'la raporlanır. GraphRouter için ARC görev açıklaması gerekir; önceden yazılır.

### 3.4 Belirlenimcilik, sürümler, kayıt (tez kuralları)

- **Önce kod ve ön kayıt commit'lenir, sonra çalıştırılır.** Her çıktı JSON'unda şunlar bulunur:
  - git commit ve "dirty" bayrağı (çalışmanın başında okunur);
  - alt modül commit'i (`c77cb05`);
  - E07 girdi dosyasının ve gömme dosyasının SHA-256'sı;
  - `pip freeze` ve Modal imaj tanımı.
- **Seed'ler:**
  - Avengers'ta k-means `random_state` = bölme seed'i. CPU'da iki kez çalıştırılıp bit düzeyinde aynılık denetlenir.
  - EmbedLLM ve GraphRouter'da kodun kendi seed'i. GraphRouter 1881'i sabit kullanır.
  - GPU'daki deterministik olmayan işlemler (PyG scatter, gömme katmanının geri yayılımı) yazılır. Seed 42 bir kez tekrarlanır ve çalıştırmalar arası fark "gürültü tabanı" olarak raporlanır.
- **Sorgu bazlı çıktı:** Her yönlendirici ve her çalıştırma için bir CSV: `split_id`, `dataset_id`, `split`, `record_index`, seçilen model, skor. E07'nin `routes.csv.gz` biçimiyle eşleşir; panoda da kullanılabilir.
- **Belgeler:** README (ön kayıt + sonuçlar), `CALISMA_GUNLUGU.md`, `EXPERIMENTS.md` kronolojisi ve K-kaydı, testler (`test_e08_*.py`), loglar, GitHub'a push.
- **Ortam:** Tez ortamını bozmamak için ayrı bir `.venv-e08` önerilir (aynı `.pth` düzeniyle torch). Gerekenler: `torch_geometric`; wandb için taslak modül ya da paket. Kurulum öğrencinin onayına bağlı.

---

## 4. Hangi yönlendiriciler? Öneri

| Yönlendirici | Öneri | Gerekçe |
|---|---|---|
| Avengers | **Dahil (iki kol)** | En güçlü yayımlanan değer (71,94); testte seçim yok; neredeyse bedava; gömme hattının denetimi |
| EmbedLLM | **Dahil (iki kol)** | Ucuz; test tepesi seçimi kodda açık; iyimserlik ölçülebilir |
| GraphRouter | **Dahil (iki kol)** | Ucuz ama 1,5–2 günlük sarmalayıcı işi var: açıklamalar, bellek, maskeler. Veri kümesi bilgisini gördüğü not edilmeli |
| RouterDC | **Hariç** (yayımlanan değer †) | 7,6 milyar parametrenin tam fine-tuning'i; ≈ 150–300 $; eğitim betikleri eksik; zaten en zayıf (61,33). İsteğe bağlı: orijinal kodlayıcılı sürüm (aşağıda) |
| MODEL-SAT | **Hariç** (yayımlanan değer †) | İki 7B modelin birlikte fine-tuning'i; 8 × 80 GB; ≈ 1.000–2.500 $; aylık bütçenin 50–125 katı |
| Ek kontrol: **gte-kNN** | Önerilir | Repoda yok, kendi kodumuz (E05'teki TF-IDF kNN'nin gte sürümü). "Gömme kalitesi mi, yönlendirici mi?" sorusunu ayırır. k doğrulamada seçilir. Dakikalar sürer |
| Ek kontrol: **gte-MLP** (E07'nin 20 çıkışlı başarı başlığı, donuk gte gömmeleri üzerinde) | Önerilir | E07'nin donuk kollarıyla (F423) birebir aynı tarif, yalnız girdi farklı. Laya ile gte'nin aynı protokolde kıyası. GPU'da < 1 sa |
| İsteğe bağlı: **RouterDC-mDeBERTa** | Öğrenci isterse | RouterDC makalesinin kendi kodlayıcısı (mDeBERTa-v3-base, ≈ 280 M). 4070'te çalıştırma başı ≈ 30–60 dk, 0 $. NCCL ve deepspeed yerine sarmalayıcı gerekir. **Table 11'in replikasyonu değildir**, ayrı adla raporlanır |

---

## 5. Toplam tahmin ve aşamalı plan

| Aşama | İş | Ajan-günü | Yerel GPU | Modal $ |
|---|---|---:|---:|---:|
| 0. Hazırlık | Ön kayıt README; GraphRouter açıklamaları; sarmalayıcılar (gömme önbelleği, sorgu bazlı çıktı, GraphRouter dizileri ve maskeleri, EmbedLLM doğrulama seçimi); testler; `.venv-e08`; commit | 2 | — | — |
| 1a. Gömmeler | Modal: indirme, L40S'te gömme, duyarlılık denetimi; manifest; doğrulama | 0,5–1 | — | 1–2 (üst sınır 5) |
| 1b. Avengers | 5 replikasyon + ızgara + 7 adil çalıştırma; **kapı denetimi** | 0,5 | 0 (CPU < 1 sa) | — |
| 1c. EmbedLLM | 5–10 replikasyon + 4 ızgara + 7 adil çalıştırma | 1 | 4–8 sa | — |
| 1d. GraphRouter | 5 replikasyon + 7 adil (+ isteğe bağlı görev ablasyonu) | 1,5–2 | 4–9 sa | — |
| 1e. Ek kontroller | gte-kNN, gte-MLP | 0,5–1 | < 1 sa | — |
| 1f. Puanlama ve yazım | bootstrap, tablolar, README sonuçları, EXPERIMENTS.md, push | 1–1,5 | — | — |
| **Aşama 0+1 toplam** | | **≈ 7–9** | **≈ 8–17 sa** | **≈ 1–5** |
| 2 (isteğe bağlı) | RouterDC-mDeBERTa (12 çalıştırma) | 2 | 8–12 sa | 0 |
| 2 (önerilmez) | RouterDC-gte replikasyonu ve adil kol | 3–4 | — | 150–300 |
| 2 (önerilmez) | MODEL-SAT | 4–6 | — | 1.000–2.500 |

**Sıra:** 0 → 1a → 1b. Avengers kapıyı geçmezse gömme varyantı kuralı uygulanır (2.5) → 1c ve 1d paralel planlanır, ama GPU'da tek ağır iş kuralıyla sırayla → 1e → 1f.

---

## 6. Replikasyonu bozabilecek şeyler (riskler)

1. **Gömme sayıları farklı olabilir.** API'nin motoru, dikkat kipi, hassasiyeti ve normalizasyonu bilinmiyor. En büyük risk bu.
   - Azaltma: duyarlılık alt kümesi, Avengers kapısı, ikinci varyant kuralı.
2. **Eksik ya da çelişkili ayarlar.**
   - Avengers top_k ve β; örnek ayarın Qwen3 gömme dosyasına işaret etmesi.
   - EmbedLLM embedding-dim (1.024 mi, ≈12 M parametreye uyan bir değer mi) ve epoch sayısı.
   - GraphRouter açıklama metinleri.
   - RouterDC ve MODEL-SAT adım sayıları.
3. **"Tepe" değerin kendisi gürültülü.** 512 ya da 10.000 değerlendirmenin en büyüğü iyimserdir. Bizim tepemizin aynı ölçüde iyimser olması için değerlendirme takvimi aynen korunmalı.
4. **Kütüphane sürümleri.** scikit-learn 1.9.1 k-means'i, PyG `GeneralConv`, torch 2.14 ve numpy 2.5 yazarlarınkinden yeni. Küçük sayısal farklar beklenir.
5. **Değerlendirme birimi.** Tekrar grupları tek satıra iniyor; 6 grupta skorlar farklı. Etki çok küçük ama tolerans hesabında anılmalı.
6. **GPU'da deterministik olmayan işlemler.** GraphRouter ve EmbedLLM bit düzeyinde tekrarlanmaz.
7. **Bellek ve platform tuzakları.**
   - GraphRouter CSV'si (≈ 34 GB) ve onun ayrıştırılması.
   - wandb girişi; Windows'ta UTF-8.
   - NCCL ve deepspeed (yalnız Linux).
   - `transformers` 5.x ile gte'nin uzak kodunun uyumsuzluğu (Modal imajında sabitlenir).
8. **Veri sürümü.** Düşük risk: Table 11'in 20 aday satırı bizim verimizle 300 hücrenin 299'unda birebir tuttu. HF'deki veri arşivi Aralık 2025'ten beri değişmedi; yalnız LICENSE eklendi.
9. **Bilgi farkı.** GraphRouter veri kümesi kimliğini görür. Adil kolda bile E07-A'ya göre ek bilgi taşır; sonuç yorumlanırken anılmalı.

---

## 7. Öğrenciye açık sorular

1. **Kapsam:** Üç yönlendirici (Avengers, EmbedLLM, GraphRouter) yeniden çalıştırılsın, RouterDC ve MODEL-SAT için yayımlanan değerler (†) kalsın. Bu yeterli mi? RouterDC-mDeBERTa sürümü de istenir mi?
2. **Ad çakışması:** `EXPERIMENTS.md`'de "E08 fikri (ek veri: Winogrande, ArenaHard, LiveMathBench), ertelendi" diye bir kayıt var. Bu deney E08 mi olsun, ertelenen fikir mi yeniden adlandırılsın?
3. **Replikasyon toleransı:** ±1,0 puan "yeniden üretildi", 1–2 puan "kısmen" uygun mu?
4. **Gömme:** Birincil varyant resmî sentence-transformers yolu mu olsun (çift yönlü dikkat, talimat yok, bf16)? İkinci varyant kuralı (yalnız Avengers kapısı başarısızsa) kabul mü?
5. **Adil kolda hiperparametre bütçesi:** "Makale ayarları + doğrulamada checkpoint seçimi + seed 42 doğrulamasında küçük ızgara" uygun mu? Bu, E07'nin kendi bütçesinin aynısı.
6. **GraphRouter'ın veri kümesi bilgisi:** Ana sonuç makaledeki gibi mi olsun? "Görev düğümü sabit" ablasyonu da istenir mi?
7. **Ek kontroller:** gte-kNN ve gte-MLP (E07 başlığı donuk gte üzerinde) eklensin mi? Bunlar "yayımlanmış yönlendirici" değil, E08'in kontrolleri olarak raporlanır.
8. **Gömme dosyası:** 181 MB, GitHub'ın sınırını aşar. Yalnız manifest ve SHA-256 mı commit'lensin? Yoksa Git LFS ya da bir HF veri kümesi mi kullanılsın?
9. **Aktarım çalıştırmaları** (LiveCodeBench ve ARC dışarıda) baselineler için de yapılsın mı? Ucuz ve önerilir.
10. **Kurulum onayı:** Ayrı bir `.venv-e08` ortamına `torch_geometric` (ve ister wandb ister taslak modül) kurulmasına izin var mı?
11. **Karar kuralı ve tez cümlesi:** Adil kolda E07-A − X sağlam pozitif çıkarsa "aynı protokolde, aynı bilgiyle daha iyi" denebilir. Sağlam değilse "aynı düzeyde". Ön kayıtta bu cümleler şimdiden sabitlensin mi?

---

## Ek A. Bu çalışmada yapılan CPU denetimleri (salt okuma)

- **Kullanılan dosya:** E07 girdi dosyası, `inputs/e07_inputs.json.xz`. Betikler repo dışında: `<LOCAL_APPDATA>\Temp\e08_study\peek.py` ve `stats.py`; `python -X utf8 -I` ile çalıştırıldı.

**Satırlar ve etiketler**
- 12.653 satır (11.481 + ARC 1.172).
- 20 ikili sonuç; değerler yalnız {0, 1}.

**Tekrar grupları**
- Aynı veri kümesinde aynı metin: emorynlp 1, finqa 9, korbench 2, meld 1, mmlupro 1. Toplam 14 grup (28 kayıt).
- Skorların kayıtlar arasında farklı olduğu gruplar: 6 (finqa 5, korbench 1).
- Birden çok veri kümesinde geçen metin: 0.

**Uzunluk (cl100k)**
- Toplam 5.036.275 token. Ortalama 398, medyan 257, %95'lik 1.176, en çok 2.809.
- En uzun ortalamalar: finqa 978, korbench 912, livecodebench 559.

**E07-A, `routes.csv.gz`'den yeniden hesap**
- D423_raw: Sample-Avg 70,78, Dataset-Avg 72,40.
- D423_gate: 70,40 / 72,08.
- Best Single: 66,72 / 68,01.

**Dış kaynaklar**
- HF API `NPULH/LLMRouterBench`: yalnız `.gitattributes`, `LICENSE`, `bench-release.tar.gz` (1.283.503.080 bayt), `download.md`. Son commit 2 Kasım 2026, "Add MIT LICENSE".
- HF API `Alibaba-NLP/gte-Qwen2-7B-instruct`: 7.612.620.288 F32 parametre, 7 safetensors parçası, toplam ≈ 30,46 GB; `is_causal: false`; son token havuzlama + Normalize.
- GitHub `ynulihao/LLMRouterBench`: `c77cb05...811df08` arasında yalnız `LICENSE` eklenmiş, `README.md` ve `README_zh.md` değişmiş.
- Açık konular (issue) yalnız lisans ve quick start üzerine; replikasyonla ilgili kayıt yok.
- Makale (arXiv 2601.07206v1), Ek B.2–B.3 ve Table 10'dan okunanlar:
  - EmbedLLM: batch 32.768, ≈ 12 M parametre.
  - GraphRouter: 10.000 epoch, ≈ 0,1 M parametre.
  - Avengers: k=64, eğitim yok.
  - RouterDC: gte-7B kodlayıcı, 8 × A800, cihaz başına batch 8.
  - MODEL-SAT: Qwen2.5-7B + gte-7B, 1.000 adım ısınma, lr 1e-6 / 1e-5.
  - Table 10 (nli-bert / MiniLM / gte):
    - GraphRouter 69,60 / 68,05 / 70,29;
    - EmbedLLM 70,55 / 70,95 / 71,24;
    - Avengers 70,43 / 71,03 / 71,94.
- vLLM dokümanı (gte-Qwen2-7B için `--hf-overrides '{"is_causal": false}'`):
  - <https://docs.vllm.ai/en/v0.6.5/models/supported_models.html>
  - <https://docs.vllm.ai/en/v0.8.4/models/supported_models.html>

## Ek B. Dosya ve satır referansları (alt modül `c77cb05`)

| Konu | Yer |
|---|---|
| Gömme API'si ve önbellek | `config/embedding_config.yaml`; `generators/generator.py` 457–593; `generators/factory.py` |
| Bütün adaptörleri içe aktarma | `baselines/adaptors/__init__.py` 15–24 |
| Avengers | `baselines/AvengersPro/simple_cluster_router.py` 81–82, 230–248, 308–372, 485–533; `config.py` 42–75; `config/simple_config_small_models.json` |
| EmbedLLM | `baselines/EmbedLLM/algorithm/mf.py` 7, 33–61, 391–540 (özellikle 497–525), 649–663, 678; adaptör `embedllm_adaptor.py` |
| GraphRouter | `model/graph_nn.py` 9–23, 121–127, 156, 207, 275; `model/multi_task_graph_router.py` (`split_data`, `prepare_data_for_GNN`); `configs/config.yaml` 13–24; `configs/adaptor_config.yaml`; `run_exp.py` 15–16; adaptör `graphrouter_adaptor.py` |
| RouterDC | `baselines/RouterDC/train_router_mdeberta_7b.py` 37–52, 425, 456–466, 478–501, 581–622; adaptör `routerdc_adaptor.py` |
| MODEL-SAT | `baselines/MODEL-SAT/scripts/train.sh` 9, 21–29; `model_sat_train.py` 441–487, 641–685, 690–733, 770–778 |
| Tez tarafı | `thesis/experiments/06_model_success_prediction/train.py` 36, 71–79 (`inner_partition`); `07_…/datasource.py` 66–76; `07_…/scoring.py` 26, 60–113; `thesis/shared/metrics.py` |
