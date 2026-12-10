# E07 — Laya'nın derin fine-tuning'i ve uzun girdi

> **Durum: önceden kayıt (preregistration).** Bu belge, kod ve testlerle birlikte, hiçbir gerçek çalıştırmadan
> (aşama 0, kollar, değerlendirme) önce commit'lendi. Yalnız birim testleri, duman testleri (smoke test) ve bir
> bulut hız ölçümü çalıştırıldı. Donanım ve derin kol kararı 20 Kasım 2026'da, gerçek çalıştırmadan önce verildi
> (aşağıdaki kutu). **Sonuçlar: çalıştırılmadı.**

## Amaç

Kullanıcı E06'dan sonra iki şey istedi:

1. **Gerçek, derin bir fine-tuning.** E06-B yalnız son katmandaki tek bir matrise (son MLP'nin `Wo`'su) rank 8
   LoRA ekledi. B − A farkı +0,02 puandı; hiçbir bölmede anlamlı değildi. Adaptör temsili çok az değiştirdi
   (CLS kosinüsü ≥ 0,9989). E06 README'si bunu bir sınırlılık olarak yazdı: "daha geniş fine-tuning denenmedi".
2. **423 tokendan uzun girdi.** E05/E06 sorgunun yalnız ilk 211 ve son 212 tokenını gördü. 11.481 bench
   sorgusunun %34,9'u (4.004) bundan uzundur; finqa'da %97, korbench'te %87, livecodebench'te %78, bbh'de %51.
   Laya'nın kodlayıcısı ModernBERT-large'dır ve 8.192 konuma kadar çalışabilir.

E07 bu iki etkiyi ayrı ayrı ve birlikte ölçer: **{dondurulmuş, derin} × {423 görünümü, tam görünüm}**.

## Fizibilite pilotu (19–20 Kasım 2026, keşif amaçlı)

Protokolden önce, repo dışında (`%TEMP%\e07_pilot\`) commit'lenmemiş betiklerle bir pilot yapıldı. Betikler
[`pilot/`](pilot/), ölçümler [`results/pilot/`](results/pilot/) klasöründedir. Resmî hat bu betikleri
kullanmaz. Donanım: RTX 4070 Laptop (8 GB; kullanılabilir yaklaşık 6,7–6,9 GB), 16 GB RAM.

### Uzunluklar (Laya tokenı, özel tokenlar hariç; [`length_stats.md`](results/pilot/length_stats.md))

| Küme | Sorgu | Medyan | p90 | En uzun | > 423 | > 1022 | > 2046 | 423'te görülen token payı |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 15 bench veri kümesi | 11.481 | 294 | 997 | 2.600 | %34,9 (4.004) | %9,5 | %0,6 (68) | %66,2 |
| finqa | 1.147 | 930 | 1.272 | 2.075 | %96,9 | %35,7 | %0,5 | %44,9 |
| korbench | 1.250 | 957 | 1.561 | 2.600 | %86,8 | %44,2 | %4,8 | %42,0 |
| livecodebench | 1.055 | 549 | 843 | 1.524 | %77,7 | %3,8 | 0 | %69,8 |
| bbh | 1.080 | 432 | 958 | 1.662 | %51,2 | %7,4 | 0 | %66,4 |
| ARC-Challenge | 1.172 | 108 | 144 | 235 | 0 | 0 | 0 | %100 |

Hiçbir sorgu 4.094 tokendan uzun değildir. ARC'de 423 ve tam görünüm aynıdır.

### Kodlayıcı ([`context_checks.json`](results/pilot/context_checks.json))

- ModernBERT-large, 28 katman, 1.024 gizli boyut, `max_position_embeddings` 8.192, SDPA dikkat. Katmanların
  üçte ikisi 128 tokenlık kayan pencere kullanır. Bu Windows kurulumunda flash-attention çekirdeği yoktur;
  bellek-verimli (mem-efficient) çekirdek çalışır.
- `agent.model.encoder` doğrudan çağrılınca (E06 böyle yapar) 512 token sınırı yoktur; 8.200 token da sonlu
  çıktı verdi.
- En uzun 64 sorguda tam görünümün CLS'si ile 423 görünümünün CLS'si arasındaki kosinüs: ortalama 0,966,
  en küçük 0,944. Uzun girdi temsili gerçekten değiştiriyor.
- bf16 autocast'te bir kısa sorgu uzun bir sorguyla aynı batch'e dolguyla konunca CLS 0,17'ye kadar değişti
  (fp32'de ≤ 3e-5). Bu yüzden değerlendirme batch'leri sabittir (uzunluğa göre sıralı, 8'li).

### Bellek ve hız ([`estimates.md`](results/pilot/estimates.md))

| Yapılandırma | Görünüm | Eğitim (sorgu/sn) | Değerlendirme (sorgu/sn) | En yüksek ayrılan bellek | Resmî bir bölmenin bir epoch'u |
|---|---|---:|---:|---:|---:|
| LoRA r16, 28 katman, fp32 temel, dinamik GC, mikro-batch ≤ 2.048 token | 423 | 31,0 | 66,0 | 4,77 GiB | ≈ 4,0 dk |
| Aynı | tam | 18,1 | 35,9 | 4,83 GiB | ≈ 6,9 dk |
| Dondurulmuş çıkarım (12.639 girdi, batch 8) | 423 | — | 152 sn toplam | 1,62 GiB | — |
| Dondurulmuş çıkarım | tam | — | 243 sn toplam | 2,41 GiB | — |

Dinamik gradyan checkpoint (GC) yalnız 2.048'den fazla dolgulu tokenı olan mikro-batch'lerde açılır;
2.048 sınırıyla bu yalnız tek başına 2.048 tokendan uzun sorgularda olur. Deterministik mod
(`torch.use_deterministic_algorithms(True)`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`) kodlayıcı üzerinden geri
yayılımda çalıştı; aynı girdide gradyanlar bit düzeyinde aynıydı ([`misc_checks.json`](results/pilot/misc_checks.json)).

### Reddedilen seçenekler (bu 8 GB GPU için)

- **Tam fine-tuning (fp32 ana ağırlık + fp32 AdamW).** 395 milyon parametrenin ağırlık, gradyan ve iki Adam
  durumu tek başına yaklaşık 5,9 GiB eder. Pilotta gerçekçi mikro-batch ayarlarının çoğu bellek dışına çıktı
  ([`finetune_full32_gc1.json`](results/pilot/finetune_full32_gc1.json)). E07'nin kendi duman testinde de ilk
  AdamW adımında 6,76 GiB sınırına takıldı (aşağıda "Testler").
- **bf16 saklanan temel ağırlıklar.** fp32 yerine bf16 saklanan ağırlıklar (autocast aynı) 256 sorguda CLS'yi
  en fazla 0,40, ortalama 0,010 değiştirdi; en küçük kosinüs 0,9987 ([`misc_checks.json`](results/pilot/misc_checks.json)).
  Bu, E06-B'nin bütün etkisi kadardır (kosinüs ≥ 0,9989). Temel ağırlıklar fp32 kalır.
- **Saf bf16 tam fine-tuning (fp32 ana kopya olmadan).** lr 2e-5'te AdamW adımı ağırlık elemanlarının yalnız
  %5'ini değiştirdi; kalan güncellemeler bf16 yuvarlamasında kayboldu ([`bf16_update_check.json`](results/pilot/bf16_update_check.json)).

## Deney öncesi protokol

### 2 × 2 tasarım

| Kol | Kodlayıcı | Görünüm | Ne ölçer |
|---|---|---|---|
| **F423** | dondurulmuş | E06'nın 423 görünümü | E06-A'nın aynısı (yeniden çalıştırma ve aynılık kontrolü) |
| **Ffull** | dondurulmuş | tam görünüm | Yalnız uzun girdinin etkisi |
| **D423** | derin fine-tuning | 423 görünümü | Yalnız derin fine-tuning'in etkisi |
| **Dfull** | derin fine-tuning | tam görünüm | İkisi birlikte |

Dört kol aynı 20 çıkışlı başarı tahmin katmanını (E06 `SuccessHead`: LayerNorm → 128 → GELU → dropout 0,1 → 20),
aynı CLS temsilini (`final_norm`'dan sonraki CLS) ve aynı yedi çalıştırmayı kullanır.

### Girdi görünümleri (`views.py`)

- Tokenizasyon E06'nınkidir: `[MASK]` boşlukla değiştirilir, özel token eklenmez. Kodlayıcı girdisi
  `[CLS] görünüm [SEP]`'dir.
- **423 görünümü:** E05 `input_design.query_views` değiştirilmeden: 423 tokendan uzunsa ilk 211 + son 212 token.
  Her aşama 12.653 kaydın token kimliklerini yeniden üretir ve E06'nın kayıtlı özetiyle
  (`features_info.json` `headtail_ids_sha256`) karşılaştırır; farklıysa durur.
- **Tam görünüm:** bütün içerik tokenları, kesme yok. Koruma: içerik 4.094 tokendan uzunsa ilk 2.047 + son 2.047
  token. Bu veride hiç tetiklenmez; aşamalar sayıyı kaydeder ve sıfır değilse durur.

### Dondurulmuş kollar: F423 ve Ffull (`frozen_arms.py`)

- **Özellik çıkarımı E06 `extract.py`'nin adım adım aynısıdır:** aynı girdiler bir kez kodlanır, ayrı girdiler
  uzunluğa göre sıralanıp 8'li batch'lerle bf16 autocast altında kodlanır, son MLP fp32 çalışır, son MLP'ye giren
  CLS artığı yakalanır ve E06 `encoder.load_final_mlp` ile fp32'de yeniden hesaplanır. E06'nın eşik
  kontrolleri aynen uygulanır.
- **Başlık eğitimi E06 `train.fit_arm("A", ...)` ile, değiştirilmeden:** 16 epoch, batch 128, AdamW (lr 1e-3,
  weight decay 0,01), tohum 42, en düşük doğrulama BCE'li ilk epoch, E06'nın eşik seçimi.
- **F423 aynılık kontrolü:** F423, E06-A'nın yeniden çalıştırılmasıdır. Beklenen sonuç bit düzeyinde aynılıktır.
  `frozen` aşaması özellikleri E06'nın yerel önbelleğiyle bit düzeyinde karşılaştırır
  (`features_423_info.json`), her bölmede olasılıkları, eşiği ve epoch'u E06'nın kayıtlarıyla karşılaştırır.
  Değerlendirme 19.474 test satırında en büyük mutlak olasılık farkını ve seçim farklarını raporlar. Aynı
  değilse nedeni araştırılır ve yazılır. Not: başka bir GPU türünde veya fp16'da bit düzeyinde aynılık
  beklenmez; o durumda fark yalnız raporlanır.
- **Bulutta:** E06'nın yerel özellik önbelleği (`06_model_success_prediction/.cache/features_headtail.npz`) Git'te
  değildir ve buluta taşınmaz. Bu yüzden bulutta özelliklerin bit düzeyindeki karşılaştırması ve duman testinin
  E06 batch karşılaştırması yapılamaz (`features_423_info.json` ve `smoke_report.json`'da `available: false`);
  yalnız olasılıkların, eşiğin ve epoch'un E06'nın kayıtlı `artifacts/e06_probabilities.npz` ve
  `training_info.json` dosyalarıyla karşılaştırması çalışır.

### Derin kollar: D423 ve Dfull (`deep_model.py`, `deep_train.py`)

İki derin varyant uygulandı. Hangisinin kullanılacağı aşağıdaki karar kutusunda belirlenir. Bir 2 × 2'nin iki
derin kolu aynı varyantı kullanır.

**Varyant `lora` (yedek plan; ilk verilen tarif).**

- LoRA rank 16, alpha 32 (ölçek 2), **28 katmanın hepsinde** `attn.Wqkv`, `attn.Wo`, `mlp.Wi`, `mlp.Wo`
  matrislerine: 7.196.672 LoRA parametresi + E06 başlığı 135.828 = 7.332.500 eğitilen parametre.
- A Kaiming-uniform (a = √5), B sıfır; adım 0'da kodlayıcı dondurulmuş kodlayıcının aynısıdır (test 1).
- LoRA dropout 0,05 (adaptör girdisinde).
- Geri kalan her şey donuk: gömmeler, normalizasyonlar, temel ağırlıklar fp32.
- Kodlayıcı öğrenme oranı aşama 0'da {1e-4, 2e-4, 5e-4} arasından seçilir.
- Weight decay 0,01 bütün eğitilen parametrelere (LoRA ve başlık) uygulanır; E06'nın kuralı.

**Varyant `full` (tam fine-tuning; bulut GPU'su için).**

- Kodlayıcının bütün 394.781.696 parametresi (gömmeler dahil) ve E06 başlığı eğitilir.
- fp32 ana ağırlıklar ve fp32 AdamW durumları; hesaplama autocast ile.
- Kodlayıcı öğrenme oranı aşama 0'da {1e-5, 2e-5, 5e-5} arasından seçilir.
- Weight decay 0,01; kodlayıcıdaki LayerNorm ağırlıklarına uygulanmaz (kodlayıcıda bias yoktur). Başlıkta E06
  kuralı korunur (bütün parametrelere). LoRA varyantının kuralı değişmez.
- Her çalıştırma ağırlıklara Laya'nın sabitlenmiş checkpoint dosyasından yeniden başlar (`restore_pretrained`;
  dosyadaki fp16 tensörler laya.load gibi fp32'ye çevrilir, test 1c bunun bit düzeyinde aynı olduğunu denetler).

**İki varyantta ortak tarif.**

- **Temsil:** `final_norm`'dan sonraki CLS. Kodlayıcı autocast ile (`--amp bf16` ya da `fp16`), başlık fp32.
- **Optimizasyon:** AdamW (betas 0,9/0,999, eps 1e-8), başlık lr 1e-3, kodlayıcı lr aşama 0'dan. Global
  gradyan normu 1,0'da kırpılır. fp16'da `torch.amp.GradScaler` kullanılır.
- **Takvim:** 5 epoch için planlanan adımların %6'sı boyunca doğrusal ısınma, sonra 5. epoch'un sonunda 0'a
  doğrusal düşüş. Adım s için çarpan: s < W ise (s+1)/W, değilse (T − s)/(T − W); T = 5 epoch'luk adım sayısı,
  W = ⌈0,06 T⌉. Erken durdurmada takvim değişmez. Çarpan iki parametre grubuna da uygulanır: başlığın lr'si de
  ısınır ve düşer (E06'da başlık lr'si sabitti, 1e-3).
- **Batch'ler (`bucketing.py`):** mantıksal batch 16 sorgu. Her epoch'ta uygun sorgular bölmenin RNG'siyle
  karıştırılır, 1.024'lük parçalara bölünür, her parça uzunluğa göre sıralanır, 16'lık batch'lere kesilir ve
  bütün batch'lerin sırası yeniden karıştırılır. Her mantıksal batch en fazla 2.048 dolgulu tokenlık
  mikro-batch'lere bölünür (daha uzun tek bir sorgu kendi mikro-batch'idir); gradyanlar biriktirilir. Kayıp =
  BCE toplamı / (mantıksal batch'teki sorgu × 20); yani mantıksal batch'in ortalama BCE'si (test 3).
- **Gradyan checkpoint:** yalnız 2.048'den fazla dolgulu tokenı olan mikro-batch'lerde açılır (transformers'ın
  non-reentrant checkpoint'i; test 2). Eşik komut satırından değiştirilebilir (`--gc-tokens`); sonucu
  değiştirmez, yalnız bellek/hız dengesini değiştirir. Bir 2 × 2'nin bütün aşamalarında aynı değer kullanılır.
- **Epoch'lar:** en fazla 5. Her epoch'tan sonra doğrulama BCE'si sabit batch düzeniyle (uzunluğa göre sıralı,
  8'li) hesaplanır. En iyi durum (en düşük doğrulama BCE'si, eşitlikte ilk epoch) saklanır. 2 epoch üst üste
  iyileşme olmazsa durulur ve en iyi durum geri yüklenir (test 6). Geri yüklenen durum doğrulama logit'lerini
  yeniden üretmek zorundadır.
- **Determinizm ve tohumlar:** deterministik algoritmalar açık, fp32 matris çarpımında TF32 yok. Başlık:
  `torch.manual_seed(42)` sonra E06 `SuccessHead` (E06 `fit_arm` ile aynı; derin kolların başlangıç başlığı
  F423'ünkiyle aynıdır). LoRA A: 42 tohumlu bir CPU üreteci. Dropout: ilk epoch'tan önce `torch.manual_seed(42)`.
  Batch sırası: bölmenin tohumu (iki aktarım çalıştırmasında 42, E06 gibi).
- **Son katmanın MLP'si (uygulama seçimi):** E06'da olduğu gibi son katmanın (27) MLP'si fp32 hesaplanır. Bu
  MLP yalnız CLS konumunda hesaplanır: MLP ve `final_norm` konum bazında çalışır ve yönlendirici yalnız son CLS'yi
  okur; CLS çıktısı ve bütün gradyanlar tüm tokenlarda hesaplamayla aynıdır. LoRA'nın son katmandaki `mlp.Wi` ve
  `mlp.Wo` adaptörleri de bu fp32 yolda çalışır. CLS dışındaki konumların son katman çıktısı kullanılmaz.
- **Bellek sınırı:** yerel GPU'da ayırıcı, başlangıçta ölçülen boş VRAM'in 150 MiB altında sınırlanır
  (`torch.cuda.set_per_process_memory_fraction`). Taşma, sessizce paylaşılan sistem belleğine kaymak yerine
  bellek hatası verir. Bulutta `--vram-cap none` ya da GiB değeri verilebilir.
- **Eşikli sürüm:** her kol için E06'nın kuralıyla (doğrulamada seçilen eşik; %85 eğitim kısmının Best Single'ı)
  hesaplanır.

### Aşama 0: kodlayıcı öğrenme oranının seçimi (yalnız doğrulama)

- Seed 42 resmî bölmesinin iç eğitim/doğrulama ayrımında (6.825 / 1.206 sorgu) D423, seçilen derin varyantın
  ızgarasındaki her lr ile yukarıdaki tarifin tamamıyla eğitilir.
- En iyi epoch'taki doğrulama BCE'si en düşük olan lr seçilir; eşitlikte küçük olan. Bu lr, iki görünümdeki
  bütün derin çalıştırmalarda kullanılır. Sonuç `results/lr_selection.json`'a yazılır.
- **Test satırlarına dokunulmaz:** aşama 0 başlamadan seed 42'nin eğitim ve doğrulama satırları dışındaki bütün
  sonuçlar bellekte NaN yapılır ve sonuç sütunları silinir; veri nesnesi yalnız bu satırların istenmesine izin
  verir; aşamada test tahmini yapan kod yoktur (test 7). Not: E06'nın yükleyicisi skor matrisini denetlerken
  bütün sonuçları diskten okur; maskeleme bundan hemen sonra, model kodundan önce yapılır.
- **Yeniden kullanım:** seçilen lr'nin seed 42 D423 çalıştırması, ana D423-42 çalıştırması olarak **yalnız**
  eğitim yapılandırmasının bütün özeti (`train_hash`: ayarlar, satır özetleri, etiket özeti, token özeti,
  kaynak kod özetleri, sürümler, GPU, hassasiyet) aynıysa ve LoRA checkpoint'i değişmemişse kullanılır.
  Kullanılınca checkpoint doğrulama logit'lerini yeniden üretmek zorundadır ve kayıtta
  `reused_training_from` alanı bulunur. Tam fine-tuning'de aşama 0 checkpoint saklamaz; D423-42 yeniden eğitilir
  (deterministik olduğu için aynı sonucu vermesi beklenir; duman testinde verdi).

### Çalıştırmalar

Her kol için 7 çalıştırma, E06'daki gibi kurulur: beş resmî `split_by_dataset_then_prompt` bölmesi (tohumlar
42, 999, 2024, 2025, 3407) ve iki aktarım: LiveCodeBench dışarıda, ARC-Challenge dışarıda. İç %85/%15 bölme
E06'nın `inner_partition`'ıdır. Her girdi kaynağı E06'nın kayıtlı anahtar, sonuç matrisi ve satır özetleriyle
denetlenir (`datasource.py`). Toplam 4 × 7 = 28 çalıştırma (+ aşama 0'ın 3 çalıştırması).

### Değerlendirme (`scoring.py`)

E06'nın değerlendirme kodu ve kuralları kullanılır (aynı bootstrap: 2.000 örneklem, tohum 0; aynı metrikler):

- Beş resmî bölmede Sample-Avg ve Dataset-Avg (ortalama ± SS ve bölme bazında); her bölmede eşleştirilmiş
  %95 bootstrap aralığı; veri kümesi bazında doğruluk.
- **Yeni "girdisi değişen" alt kümesi:** içeriği 423 tokendan uzun sorgular. Her kolun bu alt kümede ve
  tümleyeninde doğruluğu ve C1–C5'in iki taraftaki farkları.
- LiveCodeBench ve ARC aktarımı; Brier skoru ve log kaybı; eşikli sürümler ve eşiğin değiştirdiği kararlar.
- **Önceden belirlenen kıyaslar** (birincil metrik ham yönlendirmenin Sample-Avg'si; Dataset-Avg ve eşikli
  sürümler ikincil):

  | Kıyas | Fark | Soru |
  |---|---|---|
  | C1 | D423 − F423 | Derin fine-tuning, aynı girdiyle |
  | C2 | Ffull − F423 | Uzun girdi, dondurulmuş kodlayıcıyla |
  | C3 | Dfull − D423 | Uzun girdi, derin fine-tuning'le |
  | C4 | Dfull − E06-B | Yeni tarif, yayımlanan E06 tarifine göre (E06-B E06'nın kayıtlı yönlendirmelerinden) |
  | C5 | Dfull − F423 | İkisi birlikte |

  Her kıyas için beş bölmenin ortalama farkı ve aralığı sıfırın üstünde / altında kalan bölmeler raporlanır.
- **Karar kuralı:** bir etki ancak %95 aralığı beş resmî bölmenin **en az 3'ünde aynı yönde** sıfırı dışarıda
  bırakıyorsa "sağlam" sayılır.
- **İkincil kıyaslar:** her kol (ham ve eşikli) E05 hibriti, E05 kNN · baş, E05 kNN · baş+son ve Best Single'a
  karşı; kaynaklar E06'nınkiler (E06 `reference_outcomes` ile yeniden hesaplanır ve E06'nın kayıtlı sorgu
  puanlarıyla aynı olduğu denetlenir). LLMRouterBench makalesinin yayımlanan Dataset-Avg değerleri yalnız bağlam
  olarak verilir, anlamlılık iddiası yapılmaz (E05 README Bulgu 9, "Table 13": RouterDC %61,33, GraphRouter
  %70,29, EmbedLLM %71,24, MODEL-SAT %71,88, Avengers %71,94; bu repoda yeniden üretilmedi).
- **Yayın adayı (önceden belirlendi, testle seçilmez):** beş resmî bölmede en iyi epoch doğrulama BCE'sinin
  ortalaması en düşük olan kol.
- **Geçmesi gereken değerler (E06):** E06-A %70,08 / %71,27, E06-B %70,10 / %71,35, Best Single (Qwen3-8B)
  %66,72 / %68,01 (Sample-Avg / Dataset-Avg). Aktarım: LiveCodeBench A %38,58, B %36,49, Best Single %67,68;
  ARC A %93,94, B %93,69, Best Single %93,77.

### Donanım ve hassasiyet tutarlılığı

Bir 2 × 2'nin dört kolu aynı GPU türünde ve aynı hassasiyette (`--amp`) üretilir. Her çıktı GPU adını,
hassasiyeti, derin varyantı ve `--gc-tokens` değerini kaydeder; bir aşama, aynı çıktı klasöründe bunlardan biri
farklı bitmiş bir çıktı bulursa çalışmayı reddeder. GPU adı **tam olarak** aynı olmalıdır: örneğin
"A100-SXM4-40GB" ile "A100-SXM4-80GB" karışmaz. bf16 yalnız doğal desteği olan GPU'larda (hesaplama yeteneği
≥ 8.0) kabul edilir; T4 (sm_75) bf16'yı yalnız öykünür, orada `--amp bf16` reddedilir ve bütün aşamalar
`--amp fp16` ile çalışır.

> **DONANIM VE DERİN KOL KARARI (20 Kasım 2026)**
>
> Bu kutu, herhangi bir gerçek çalıştırmadan (aşama 0 dahil) önce doldurulup ayrı bir commit'le kaydedildi.
> Kutunun dışındaki protokol değişmez.
>
> - Derin varyant (`--deep`): **`full`**, yani kodlayıcının bütün ~395 milyon parametresi eğitilir. Kullanıcının
>   isteği: "Fine tuning istedim öyle hafif bir fine tune istememiştim"; buluttaki tam eğitim 20 Kasım 2026'da
>   onaylandı. LoRA yerel yedek plan olarak kodda kalır; bu deneyde çalıştırılmaz.
> - GPU türü: **Modal bulutunda NVIDIA L40S (48 GB)**; dört kolun hepsi aynı GPU türünde. Gerekçe: ölçülen hız
>   ölçümünde bütün plan için en ucuz seçenek (yaklaşık 5–8 $; "Bulut ölçümü" tablosu). Modal'da L40S'in tek bir
>   varyantı vardır; aygıt adı uyuşmazlığı riski yoktur. Kodun gördüğü aygıt adı (hız ölçümünde):
>   `NVIDIA L40S`.
> - Hassasiyet (`--amp`): **`bf16`** (fp32 ana ağırlıklar + bf16 autocast), E06 ile aynı.
> - Girdi kaynağı (`--inputs`): **`inputs/e07_inputs.json.xz`**. Git'te değildir; özel bir Modal Volume'u ile
>   taşınır ve manifestteki SHA-256 ile (sıkıştırılmamış JSON; xz de) denetlenir.
> - Gradyan checkpoint eşiği: **`--gc-tokens 2048`** (önceden kayıtlı varsayılan), bütün aşamalarda. Bellek sınırı:
>   **`--vram-cap auto`**.
> - Tam fine-tuning'de checkpoint'i saklanacak çalıştırmalar: **`--save-checkpoint-for arcc`** (iki derin kolun
>   ARC-dışarıda çalıştırması; fp32 safetensors, bulutta kalır, Git'e girmez).
> - Aşama düzeni: `frozen` ‖ `lr` paralel, sonra `deep423` ‖ `deepfull` paralel; her aşama ayrı bir L40S'te.
>   Sonuçlar indirilir ve yerelde değerlendirilir (`--stage eval`).
> - Bütçe: tahmini 5–8 $, Modal aylık ücretsiz kredisinden; harcama sınırı 0 $.
> - Kararı veren: tam fine-tuning'i ve bulutu kullanıcı seçti; GPU türünü koordinatör ölçüme göre seçti. Tarih:
>   20 Kasım 2026. Commit: bu kutuyu dolduran commit (karar commit'i); özeti çalışma günlüğüne yazılır.

### Çıktılar ve saklama

- Her çalıştırma `results/runs/<kol>/<bölme>.json` (ayarlar, yapılandırma özeti, epoch geçmişi, eşik, süreler,
  bellek, checkpoint özeti) ve `.cache/runs/<kol>/<bölme>.npz` (doğrulama ve test olasılıkları; Git'e girmez)
  yazar. Yazma atomiktir (geçici dosya, sonra yeniden adlandırma). Aynı yapılandırma özetiyle bitmiş bir çıktı
  varsa çalıştırma atlanır; bir çökme yalnız o anki çalıştırmayı kaybettirir.
- Her kolun yedi çalıştırmasının test olasılıkları tek bir sıkıştırılmış dosyadadır:
  `artifacts/probs_<kol>.npz` (float32, yaklaşık 1,4 MB) ve `results/probs_<kol>.json` (özet ve kaynak kayıtlar).
  Değerlendirme `artifacts/routes.csv.gz` ve `artifacts/comparison_scores.csv.gz` yazar.
- **Checkpoint'ler Git'e girmez** (yükleme hızı 19 KB/sn): LoRA + başlık yaklaşık 29 MB (fp32 `.pt`, her zaman
  saklanır), dondurulmuş başlıklar yaklaşık 0,5 MB (her zaman), tam fine-tuning yalnız `--save-checkpoint-for`
  ile istenen çalıştırmalarda (fp32 safetensors, kodlayıcı + başlık, yaklaşık 1,6 GB; bulutta kalır). Her derin
  checkpoint kaydedildikten sonra diskten yeniden yüklenir ve doğrulama logit'leri yeniden hesaplanır; fark
  (`reload_check_max_abs_logit_diff`) 0 ya da çok küçük olmalıdır, değilse çalıştırma durur. SHA-256 özetleri
  çalıştırma kayıtlarında ve `results/checkpoint_manifest.json`'dadır.
- Her aşama `results/run_info_<aşama>.json` yazar: Git commit'i ve durumu, Laya / torch / transformers
  sürümleri, GPU, hassasiyet, seçilen lr, yüklenen tez kaynaklarının özetleri. Ana aşamalar Git ağacında
  izlenen bir değişiklik varsa çalışmaz.
- Loglar çalışma sırasında repo dışına yazılır (`%TEMP%\e07_runs\*.log`), sonra `--stage logs` ile
  `logs/run_<GPU adı>/` klasörüne atomik olarak kopyalanır (`--log-subdir` ile değiştirilebilir). Git'in izlediği
  bir log dosyasının üzerine asla yazılmaz.

## Beklenen hesaplama süresi (RTX 4070 Laptop, LoRA, pilotun hızlarıyla)

| Aşama | Süre |
|---|---:|
| `frozen` (iki görünümün çıkarımı + 14 başlık) | ≈ 8 dk |
| `lr` (aşama 0: 3 lr × en fazla 5 epoch, seed 42) | ≈ 1 sa |
| `deep423` (7 çalıştırma × en fazla 5 epoch) | ≤ ≈ 2,7 sa |
| `deepfull` | ≤ ≈ 4,6 sa |
| `eval` (CPU) | ≈ 1 dk |

Tam fine-tuning bu GPU'ya sığmaz; bulut ölçümü aşağıdadır. Bir anda yalnız bir ağır (GPU ya da çok RAM kullanan)
süreç çalıştırılır.

### Bulut ölçümü (Modal, tam fine-tuning, 20 Kasım 2026)

`cloud/modal_e07.py::bench`, `8451555` kodunun tam fine-tuning eğitim döngüsünü (bf16 autocast, fp32 ana
ağırlıklar, mantıksal batch 16, ≤ 2.048 tokenlık mikro-batch'ler, GC kapalı) seed 42'nin fit sorgularında, her
görünümde 120 sn kararlı eğitimle ölçtü; ham sonuçlar `results/cloud_bench/`, loglar `logs/cloud_setup/`'tadır.
Epoch süresi, ölçülen dolgulu token hızından ve seed 42 epoch'unun dolgulu token sayısından hesaplandı. Denetim
düzeltmeleri eğitim döngüsünü değiştirmedi (yalnız seçili checkpoint'lerin kaydı ve yeniden yüklenmesi eklendi).

| GPU (Modal adı) | Ücret | 423: eğitim sorgu/sn | 423: epoch | tam: eğitim sorgu/sn | tam: epoch | Değerlendirme sorgu/sn (423 / tam) | En yüksek ayrılan bellek |
|---|---:|---:|---:|---:|---:|---:|---:|
| NVIDIA L40S | 1,95 $/sa | 68,1 | 1,7 dk | 34,2 | 3,1 dk | 273 / 176 | 10,0 GiB |
| NVIDIA A100-SXM4-40GB | 2,10 $/sa | 61,7 | 1,8 dk | 29,0 | 3,8 dk | 227 / 156 | 10,0 GiB |
| NVIDIA H100 80GB HBM3 | 3,95 $/sa | 109,4 | 1,0 dk | 47,0 | 2,4 dk | 398 / 278 | 10,0 GiB |
| NVIDIA L4 | 0,80 $/sa | 28,3 | 4,0 dk | 14,9 | 6,7 dk | 102 / 58 | 9,9 GiB |

Bütün plan (`frozen`, aşama 0'ın 3 çalıştırması, 7 D423, 7 Dfull; `cloud/estimate_plan.py`). Aralık: çalıştırma
başına 3 epoch (en erken durma: en iyi epoch 1, sabır 2) ile 5 epoch (üst sınır); GPU ücretine ~0,17 $/sa CPU ve
bellek eklendi; soğuk başlangıç ve kesinti sonrası tekrarlar dahil değil.

| GPU | GPU-saat | Maliyet | Süre, sıralı | Süre, 2 GPU paralel (`frozen` ‖ `lr`, sonra `deep423` ‖ `deepfull`) |
|---|---:|---:|---:|---:|
| L40S | 2,4–3,9 | 5,2–8,3 $ | 2,4–3,9 sa | 1,6–2,6 sa |
| A100-40GB | 2,8–4,5 | 6,4–10,3 $ | 2,8–4,5 sa | 1,9–3,1 sa |
| H100 | 1,7–2,8 | 7,2–11,3 $ | 1,7–2,8 sa | 1,2–1,9 sa |
| L4 | 5,5–8,8 | 5,3–8,6 $ | 5,5–8,8 sa | 3,6–5,8 sa |

L40S'te 5 epoch'la aşamalar: `frozen` 0,07 sa, `lr` 0,47 sa, `deep423` 1,19 sa, `deepfull` 2,17 sa.

- **Gradyan checkpoint:** 2.048 eşiğiyle (`--gc-tokens 2048`) yalnız 2.048 tokendan uzun tek sorgular checkpoint'lenir:
  tam görünümde epoch başına 34–61 fit sorgusu, 423 görünümünde hiç. En uzun 16 sorguda GC'nin ek maliyeti
  %11–15'tir; epoch süresine etkisi %1'in altındadır. GC tamamen kapalıyken en yüksek ayrılan bellek 10,0 GiB
  (ayrılan + önbellek 11,7 GiB); ölçülen her GPU'ya sığar.
- **Belirlenimcilik:** A100'deki bulut duman testinde (`8451555`) yeniden eğitilen D423-42, aşama 0'daki
  ikizinin doğrulama BCE'sini tam tekrarladı.
- Ölçüm ve kurulum için harcama: 1,06 $ (Modal aylık ücretsiz kredisinden).

## Bilinen riskler

- **Aşırı uyum:** LoRA'da 7,3 milyon, tam fine-tuning'de 395 milyon parametre yaklaşık 6.800 eğitim sorgusuyla
  eğitilir. E06'nın 136 bin parametrelik başlığı bile en iyi epoch'a 8–16. epoch'ta ulaştı; derin kollar
  doğrulamada erken durdurulur ama doğrulama kümesi küçüktür (≈ 1.200 sorgu).
- **512'den uzun konumlar:** Laya'nın paket kodundaki girdi sınırı 512 tokendır (`max_len` varsayılanı, eğitim
  kodunda da). Bu yüzden 512'nin üstündeki konumları Laya'nın kendi ince ayarının görmediği varsayılır (eğitim
  verisi incelenmedi); bu konumları yalnız ModernBERT'in ön eğitimi gördü. Tam görünüm bu konumları kullanır.
- **Sayısal duyarlılık:** bf16'da CLS dolguya ve batch düzenine bağlıdır (0,17'ye kadar). Değerlendirme batch'leri
  sabittir, ama derin kolların doğrulama ve test tahminleri dondurulmuş kolların çıkarım batch'lerinden farklıdır.
- **Tek bölme ile lr seçimi:** aşama 0 yalnız seed 42'nin iç doğrulamasını kullanır.
- **Aktarım kümeleri tek veri kümesidir** (E06'daki gibi); ARC yönlendiricileri ayırt etmez.

## Denetim sonrası eklemeler (20 Kasım 2026, gerçek çalıştırmadan önce)

Bağımsız bir denetim `8451555`'i inceledi; çekirdek matematikte hata bulmadı. Bulut çalıştırmasından önce şunlar
eklendi (yöntem ve kıyaslar değişmedi):

- **Girdi dosyası Git geçmişinden çıkarıldı** (yayımlanmamış dal yerelde yeniden yazıldı) ve yeniden üretilebilir
  yapıldı; ayrıntılar "Uygulama notları"nda.
- **Özete giren tarif:** bir modeli, seçimini, kaydını ya da tahminlerini etkileyen bütün kod `recipe.py`'ye
  taşındı ve `pipeline.TRAIN_SOURCES`'a eklendi; `run.py` yalnız düzenleme yapar.
- **Eski lr seçimi reddedilir:** derin aşamalar, seçilen lr için D423-42'nin eğitim özetini o anki kodla yeniden
  hesaplar; `lr_selection.json`'daki özetle aynı değilse (kod, girdi ya da ayar değişmişse) çalışmaz.
- **Tam fine-tuning checkpoint'i fp32** (bf16 değil) safetensors olarak yazılır; her derin checkpoint yeniden
  yüklenip doğrulama logit'leriyle denetlenir.
- **Sayısal korumalar:** her hassasiyette sonlu olmayan eğitim kaybı çalıştırmayı durdurur (fp16'da mikro-batch
  başına). fp16'da GradScaler bir epoch'un adımlarının %1'inden fazlasını ya da üst üste 20'den fazlasını atlarsa
  çalıştırma durur.
- **Tam fine-tuning'de D423-42 ikizi:** yeniden eğitilen D423-42, aşama 0'daki aynı özetli çalıştırmayla
  karşılaştırılır (doğrulama BCE'si, en iyi epoch, doğrulama olasılıklarının en büyük farkı) ve sonuç
  `stage0_comparison` alanına yazılır. Fark yalnız raporlanır; A100'de flash-attention geri yayılımı
  deterministik olmayabilir.
- **Kayıtlar:** `run_info` dosyaları GPU'nun hesaplama yeteneğini, `torch.version.cuda`, cuDNN sürümünü ve
  PyTorch'un E07 biçimindeki dikkat için seçtiği SDPA arka ucunu (`sdpa`) da yazar.
- **Yorum notları:**
  - *Yayın adayı kuralı:* derin kolların lr'si seed 42'nin iç doğrulamasında seçildiği için D423 ve Dfull'un
    seed 42 doğrulama BCE'si biraz iyimserdir; bu küçük yanlılık beş bölme ortalamasına girer.
  - *C4 farklı donanımlar arasındadır:* bulutta (karar kutusundaki GPU'da, bf16) üretilecek Dfull, yerel RTX 4070'te üretilmiş
    E06-B ile karşılaştırılır. Donanım farkının kendi küçük etkisi C4'ün içindedir.
  - *Takvim başlığa da uygulanır* (E06'da başlık lr'si sabitti); bkz. "Takvim".

## Uygulama notları

- **Modül adları.** E07 modülleri E06/E05 modül adlarıyla ve `external/LLMRouterBench` paketleriyle çakışmayacak
  biçimde adlandırıldı. Değerlendirme modülünün adı `scoring.py`'dir: LLMRouterBench'te `evaluation` adlı bir
  paket var ve `sys.path`'te E07'den önce gelir.
- **E06 dosyaları değiştirilmedi.** `data`, `encoder`, `model`, `train`, `evaluate`, `provenance` içe aktarılır.
  Tek istisna `extract.FP32MLP` sınıfıdır: `frozen_arms.py`'ye aynen kopyalandı, çünkü `extract.py` içe
  aktarılınca E05 klasörünü `sys.path`'in başına koyar ve sonraki `import evaluate` E05'inkini yükler.
- **Yapılandırma özeti.** Bir çalıştırmanın özeti ayarları, satır ve etiket özetlerini, token görünümünün
  özetini, Laya revizyonunu, sürümleri, GPU'yu, hassasiyeti ve eğitimi belirleyen kaynak dosyaların
  (`pipeline.TRAIN_SOURCES`) SHA-256'larını içerir; Git commit'ini içermez (yalnız belge değişince yeniden
  çalıştırma gerekmesin diye).
- **Girdi dosyası.** `export_inputs.py`, `data/` klasörü olmayan bir makinede (bulut) çalışmak için bütün
  girdileri tek bir dosyaya yazar: anahtarlar, prompt metinleri, 20 sonuç ve yedi çalıştırmanın satır indisleri
  (`inputs/e07_inputs.json.xz`, xz ile sıkıştırılmış JSON, yaklaşık 1,9 MB). `run.py --inputs <dosya>` bu dosyayla
  çalışır; okurken E06'nın kayıtlı özetleriyle denetler ve iç bölmeyi E06'nın koduyla yeniden hesaplayıp
  karşılaştırır. Dosya benchmark prompt metinlerini içerir (GPQA sorularının düz metin olarak yayımlanmamasını
  ister): **Git'e hiç girmez** (`inputs/` `.gitignore`'dadır), buluta yalnız özel bir aktarımla (ör. Modal
  Volume) taşınır. Dosya yeniden üretilebilir: içinde zaman damgası ve Git durumu yoktur, JSON sıralı anahtarlarla
  ve sabit ayırıcılarla yazılır, xz ön ayarı sabittir. `results/inputs_manifest.json` (Git'te) oluşturma zamanını,
  Git durumunu, xz dosyasının ve sıkıştırılmamış JSON'un SHA-256'sını kaydeder; xz baytları liblzma sürümüne göre
  değişebileceği için karşılaştırma ölçütü JSON özetidir.
- **Duman testi** (`--stage smoke`): seed 42'den 96 eğitim / 32 doğrulama / 32 test sorgusu (her kümede en uzun
  sorgular dahil), dört kol, 1 epoch, küçük bir aşama 0, değerlendirme; çıktılar geçici bir klasöre yazılır.
  Ayrıca E06'nın kendi çıkarım batch'lerinden dördünü E07'nin koduyla yeniden kodlayıp bit düzeyinde karşılaştırır.
  `smoke_report.json` Git commit'ini ve ağacın durumunu da kaydeder (`git`).

## Testler

| Dosya | İçerik |
|---|---|
| `test_e07_model.py` (GPU) | B = 0 iken LoRA'lı kodlayıcı dondurulmuş kodlayıcıyla tam aynı CLS (fp32); E06 yeniden hesaplamasıyla ≤ 2e-5; checkpoint kaydet/yükle sonrası aynı tahmin; önceden eğitilmiş ağırlıkların dosyadan geri yüklenmesi bit düzeyinde aynı; dinamik GC açık/kapalı aynı kayıp ve gradyan; mikro-batch birikimi tek batch gradyanına eşit |
| `test_e07_training.py` | Batch'leme (her sorgu epoch'ta bir kez, ≤ 2.048 token, tohuma göre deterministik); erken durdurma (sabır 2, en iyi durumun geri yüklenmesi, eşitlikte ilk epoch); öğrenme oranı takvimi; iki varyantın optimizer grupları; fp32 tam fine-tuning checkpoint'inin birebir yeniden yüklenmesi; sonlu olmayan kayıpta ve GradScaler atlamalarında durma |
| `test_e07_views.py` | 423 görünümü E06'nın token kimlikleriyle aynı (12.653 kaydın hepsi); tam görünüm kesilmemiş tokenizasyon; > 4.094 koruması |
| `test_e07_stage0.py` | Aşama 0 test satırlarına dokunmaz; lr seçim kuralı |
| `test_e07_scoring.py` | "Girdisi değişen" alt küme ölçüsü (oyuncak örnek); bootstrap E06'nınkiyle aynı; C1–C5 tanımları; karar kuralı; eşikli seçim; yayın adayı kuralı |
| `test_e07_inputs.py` | Girdi dosyası E06'nın kayıtlarını, sonuçlarını ve yedi çalıştırmanın satırlarını tam olarak üretir; iki dışa aktarma bayt bayt aynı; verilen dosya (`E07_INPUTS` ya da yerel varsayılan) manifestteki JSON özetiyle aynı; değiştirilmiş prompt reddedilir |
| `test_e07_orchestration.py` | `run.py`'nin yalnız düzenleme yaptığı ve `recipe.py`'nin özete girdiği; eski `lr_selection.json`'ın reddi; izlenen logların üzerine yazılmaması; bf16 kuralı; `--gc-tokens` tutarlılığı; aşama 0 yeniden kullanımının yalnız LoRA `.pt` checkpoint'iyle olması |
| `test_e07_eval_integration.py` | E06'nın kayıtlı olasılıkları E07 değerlendirmesinden geçirilince E06'nın yayımlanan sayıları çıkar; donanım tutarlılık koruması |

Test ve duman testi logları `logs/` klasöründedir; ayrıntılar [çalışma günlüğünde](CALISMA_GUNLUGU.md) (adım 13–14). Önceden kayıt commit'inden (`30aaf59`) sonra: 38 E07 testinin hepsi ve E06'nın 5 + 5 testi geçti. Duman testleri: LoRA bf16 ve fp16 uçtan uca tamamlandı (derin kollarda en yüksek ayrılan bellek 5,16 GiB); tam fine-tuning 6,76 GiB sınırıyla ilk AdamW adımında bellek hatası verdi, sınır kaldırılınca tamamlandı (6,66 GiB ayrılan bellek). Denetim düzeltmelerinden sonra (`0fe3bc6`): 8 test dosyasında 48 testin hepsi ve E06'nın 5 + 5 testi geçti; duman testleri yeniden tamamlandı (günlük adım 19, `logs/verify_0fe3bc6/`).

## Dosyalar

- `run.py`: aşamaları çalıştıran tek giriş noktası (yalnız düzenleme: aşama sırası, dosya yerleri, atlama).
- `recipe.py`: bir modelin eğitimini, seçimini, kaydını ve tahminlerini belirleyen bütün kurallar (özete girer).
- `pipeline.py`: yollar, E06 modüllerine erişim, Git denetimi, özetler, atomik yazma, GPU ayarları, tutarlılık koruması.
- `datasource.py`: girdi bağlamı (bench ya da girdi dosyası) ve E06'nın kayıtlarıyla denetim.
- `export_inputs.py`: kendi kendine yeterli girdi dosyasını yazar.
- `views.py`: tokenizasyon ve iki görünüm.
- `deep_model.py`: LoRA, tam fine-tuning hazırlığı, CLS-only fp32 son MLP, derin yönlendirici.
- `bucketing.py`: uzunluk kovaları, mikro-batch'ler, değerlendirme batch'leri.
- `deep_train.py`: eğitim döngüsü, erken durdurma, tahmin, checkpoint biçimleri.
- `frozen_arms.py`: E06 çıkarımı ve E06-A başlığı.
- `scoring.py`: değerlendirme, kıyaslar, tablolar.
- `test_e07_*.py`: birim ve bütünleşme testleri.
- `requirements-cloud.txt`, [`CLOUD.md`](CLOUD.md): bulut (Modal) kurulumu, komutlar, izleme ve temizlik.
- `cloud/`: Modal başlatıcısı (`modal_e07.py`), kaynak ve girdi aktarımı (`push_source.py`), küçük sonuçların
  indirilmesi (`fetch_results.py`), maliyet tahmini (`estimate_plan.py`), bağımlılık izleme (`trace_deps.py`,
  `e07_paths.txt`).
- `results/cloud_bench/`, `logs/cloud_setup/`: bulut hız ölçümü ve kurulum logları (20 Kasım 2026).
- `pilot/`, `results/pilot/`: keşif amaçlı pilotun betikleri ve ölçümleri.
- `results/inputs_manifest.json`: girdi dosyasının SHA-256 kaydı. Dosyanın kendisi (`inputs/e07_inputs.json.xz`)
  Git'te değildir; `export_inputs.py` ile yeniden üretilir.

## Yeniden çalıştırma (yerel, PowerShell, proje kökünden)

Karar kutusu doldurulup commit'lenmeden gerçek aşamalar çalıştırılmaz. `<varyant>` = `lora` ya da `full`.

```powershell
cd <LOCAL_WORKSPACE>\adaptive-llm-routing
$e07 = "thesis\experiments\07_deep_finetune_long_context"
New-Item -ItemType Directory -Force $env:TEMP\e07_runs | Out-Null
# 0. Birim testleri (GPU testi dahil)
foreach ($t in "model","training","views","stage0","scoring","inputs","eval_integration","orchestration") {
  cmd /c ".venv\Scripts\python.exe -X utf8 -B $e07\test_e07_$t.py -v > %TEMP%\e07_runs\test_e07_$t.log 2>&1" }
# 1. Dondurulmuş kollar (GPU, ≈ 8 dk)
cmd /c ".venv\Scripts\python.exe -X utf8 $e07\run.py --stage frozen --amp bf16 > %TEMP%\e07_runs\frozen.log 2>&1"
# 2. Aşama 0 (GPU, LoRA'da ≈ 1 sa)
cmd /c ".venv\Scripts\python.exe -X utf8 $e07\run.py --stage lr --deep <varyant> --amp bf16 > %TEMP%\e07_runs\lr.log 2>&1"
# 3. Derin kollar (GPU)
cmd /c ".venv\Scripts\python.exe -X utf8 $e07\run.py --stage deep423 --deep <varyant> --amp bf16 > %TEMP%\e07_runs\deep423.log 2>&1"
cmd /c ".venv\Scripts\python.exe -X utf8 $e07\run.py --stage deepfull --deep <varyant> --amp bf16 > %TEMP%\e07_runs\deepfull.log 2>&1"
# 4. Değerlendirme (CPU)
cmd /c ".venv\Scripts\python.exe -X utf8 $e07\run.py --stage eval > %TEMP%\e07_runs\eval.log 2>&1"
# 5. Logları repoya kopyala
.venv\Scripts\python.exe -X utf8 $e07\run.py --stage logs
```

Bir aşama yarıda kalırsa aynı komut yeniden çalıştırılır; bitmiş çalıştırmalar atlanır. Bulut için:
[CLOUD.md](CLOUD.md).

## Sonuçlar

Çalıştırılmadı.

## E07-A ve E07-B (20 Kasım 2026, ön kayıt)

> **Durum: önceden kayıt.** Bu bölüm, 2 × 2'nin değerlendirmesi (`results/tables.md`) bittikten sonra, ama
> herhangi bir karışım (blend) sonucu (doğrulamada ya da testte) hesaplanmadan önce yazıldı ve tek başına
> commit'lendi. Yukarıdaki önceden kayıtlı metin değiştirilmedi. **Sonuçlar: hesaplanmadı.**

**Yazılırken bilinenler.** Önceden belirlenen yayın adayı kuralı D423'ü seçti (Sample-Avg %70,78, Dataset-Avg
%72,40). E05 kNN · baş %69,31 / %70,57; D423 − kNN · baş +1,47 puan (Sample-Avg). Kullanıcı 20 Kasım 2026'da iki
ad koydu: **E07-A := D423** (değişmez, yeniden eğitilmez) ve **E07-B := E07-A ile TF-IDF kNN'nin karışımı**.
D423'ün (ve diğer üç kolun) doğrulama ve test olasılıkları buluttan indirildi (Modal Volume `e07-runs`,
`/l40s_full_bf16_gc2048/.cache/runs/`). Bu dosyalarda yalnız iki şey yapıldı: SHA-256'ları çalıştırma kayıtlarıyla
karşılaştırıldı (28 dosyanın hepsi aynı) ve D423 olasılıklarında en yüksek iki model arasında eşitlik sayıldı
(yedi çalıştırmanın doğrulama ve test satırlarında hiç eşitlik yok; en küçük fark 5,7e-7). kNN tahminleri ve
karışım hiçbir satırda hesaplanmadı.

### Tanımlar

1. **E07-A** = D423'ün ham yönlendirmesi (birincil). İkincil: D423 eşikli (E07 kaydındaki eşikle, `tables.md`'deki
   gibi).
2. **kNN bileşeni (birincil).** E05 `knn_baseline.py`'nin fonksiyonları değiştirilmeden kullanılır
   (`prepare_texts`, `neighbor_scores`, `select_models`): "baş" metni (Laya tokenlarıyla ilk 423 token), TF-IDF
   (1–2-gram, `min_df` 2, logaritmik tf, kosinüs), k = 32. Bir modelin kNN tahmini, komşuların benzerlik ağırlıklı
   ortalama doğruluğudur (E05 README'deki formül); hiçbir komşuyla benzerlik yoksa havuzun ortalama doğruluğudur.
   - **Komşu havuzu: yalnız o çalıştırmanın iç eğitim (fit) satırları** (E06 `inner_partition`; E07'nin kullandığı
     bölme), hem doğrulama hem test sorguları için. TF-IDF sözlüğü de yalnız bu satırlarda öğrenilir. Böylece kNN,
     D423'ün ağırlıklarını öğrendiği bilgiyle aynı bilgiyi kullanır. Kod, her sorgunun komşu indislerinin fit
     satırlarında kaldığını ve sorgu satırlarıyla kesişmediğini assert eder.
   - **kNN tek başına yönlendirme:** E05 `select_models` kuralı: en yüksek tahmin; farkı ≤ 1e-10 olan
     eşitliklerde havuzdaki ortalama başarısı en yüksek model (sonra ilk indis).
   - **İkincil (duyarlılık):** test sorgularında havuz = fit + doğrulama (dış eğitim kümesi; E05'in havuzu). Bu
     sürümde w yeniden seçilmez; birincil kuralın (doğrulamada, fit havuzuyla) seçtiği w kullanılır.
3. **E07-B.** Her model için p_B = w · p_A + (1 − w) · p_kNN; sorgu en yüksek p_B'li modele gider. Eşitlik kuralı
   kNN'ninkiyle aynıdır (≤ 1e-10 → kNN havuzunun ortalaması). A'nın olasılıklarında eşitlik olmadığı için w = 1'de
   bu, E07'nin argmax'ıyla aynıdır.
   - w ızgarası {0,0; 0,1; …; 1,0} (i/10). Her çalıştırmada w, o çalıştırmanın **iç doğrulama satırlarında
     yönlendirilmiş doğruluğu** (başarı sayısı) en yüksek olan değerdir; eşitlikte **büyük w** (A'ya yakın olan).
   - **İkincil varyantlar:**
     - (a) w, doğrulama BCE'si en düşük olan (E06 `probability_metrics` log kaybı: satır × 20 model ortalaması,
       1e-12 kırpma); eşitlikte büyük w.
     - (b) **Eşikli B:** E06'nın eşik kuralı p_B üzerinde (birincil w ile). Yedek model fit kümesinin Best
       Single'ıdır; kazanç = p_B(seçilen) − p_B(Best Single); eşik E06 ızgarasından (∞; 0,20; 0,10; 0,05; 0,025;
       0,01; 0) doğrulamada en çok başarı verendir, eşitlikte büyük eşik (E06/E07 gibi).
     - (c) Testte w = 0..1 eğrisinin tamamı: yalnız duyarlılık olarak raporlanır; hiçbir seçimde kullanılmaz.
     - (d) k ∈ {8, 16, 64}: kNN bu k ile aynı havuzda yeniden hesaplanır; w doğrulamada birincil kuralla yeniden
       seçilir.
4. **Aktarım çalıştırmaları (LCB dışarıda, ARC dışarıda):** aynı kural. kNN havuzu o çalıştırmanın fit
   satırlarıdır (hedef veri kümesini içermez; kod denetler); w o çalıştırmanın doğrulama satırlarında seçilir.

### Değerlendirme

5. **Metrikler ve istatistik** E06/E07 ile aynıdır. E07 `scoring.py` (`paired_ci` = E06 bootstrap'ı: 2.000
   örneklem, tohum 0, Dataset-Avg için veri kümesi içinde yeniden örnekleme; `summarize_pairs`) ve
   `shared.metrics.dataset_avg` yeniden kullanılır. Beş resmî bölmede Sample-Avg ve Dataset-Avg (ortalama ± SS ve
   bölme bazında); her bölmede eşleştirilmiş %95 bootstrap aralığı. **Sağlam:** aralık beş resmî bölmenin en az
   3'ünde aynı yönde sıfırı dışarıda bırakıyorsa.
6. **Birincil kıyas: B − A (ham).** Birincil metrik Sample-Avg'dir; Dataset-Avg aynı kuralla raporlanır.
7. **İkincil kıyaslar:** B − E05 kNN · baş (E05'in kayıtlı seçimleri); B − E05 hibrit; B − Best Single (dış
   eğitim); A − E06-B ve B − E06-B (E06-B = yayımlanan Mini-Intelligence v1; yerel RTX 4070'te üretildi, A ise
   bulutta L40S'te: kıyas farklı donanımlar arasındadır); A − E06-A; B − Dfull. Ek olarak: B eşikli − A eşikli,
   B eşikli − B ham, B − kNN (fit havuzu), A − kNN (fit havuzu).
8. **Ek analizler:**
   - A, kNN ve B'nin veri kümesi bazında doğruluğu.
   - "Girdisi değişen" alt küme (içerik > 423 token) ve tümleyeni: A, kNN ve B'nin doğruluğu, B − A'nın iki
     taraftaki eşleştirilmiş farkı.
   - Olasılık kalitesi: A, kNN ve B için Brier ve log kaybı (E06 tanımı). kNN tahmini 0 ya da 1 olabilir; log
     kaybı E06'daki gibi 1e-12 kırpmasıyla hesaplanır.
   - Uyum analizi: A ile kNN'nin aynı modeli seçtiği sorguların oranı; uyuştuklarında doğruluk; uyuşmadıklarında
     A'nın, kNN'nin ve B'nin seçiminin doğruluğu ve B'nin hangisini izlediği (A'nın modeli, kNN'nin modeli ya da
     üçüncü bir model).
   - Bağlam olarak Oracle (sorgu bazında en iyi) ve Dataset-Oracle (test kümesinde her veri kümesinin en iyi tek
     modeli; `shared.metrics.reference_scores`); A ve B'nin bunlara uzaklığı.
   - LCB ve ARC aktarımı: A, kNN, B ve eşikli sürümleri; Best Single'a karşı eşleştirilmiş farklar.
   - Her çalıştırmada seçilen w (birincil, BCE varyantı, k varyantları) ve doğrulama eğrileri.
   - LLMRouterBench Table 13 Dataset-Avg değerleri yalnız bağlam olarak (RouterDC %61,33, GraphRouter %70,29,
     EmbedLLM %71,24, MODEL-SAT %71,88, Avengers %71,94; anlamlılık iddiası yok).
9. **Sağlık denetimleri** (sonuçlara güvenmeden önce geçmeli; geçmezse nedeni araştırılır ve yazılır):
   - w = 1, E07-A'nın test doğruluklarını tam üretir: Sample-Avg %70,78, Dataset-Avg %72,40, bölme bazında
     `tables.md`'deki gibi (satır bazında E07 `comparison_scores.csv.gz`'deki D423 ile aynı).
   - w = 0, kNN tek başına yönlendirmeyle (aynı havuz, E05 `select_models`) aynıdır.
   - Fit + doğrulama havuzlu kNN tek başına, E05'in kayıtlı kNN · baş sayılarını üretir (Sample-Avg %69,31 /
     Dataset-Avg %70,57; satır bazında `knn_scores.csv`) ya da fark açıklanır.
   - Ek denetimler (raporlanır): doğrulamada w = 1, D423'ün kayıtlı eşiğini ve `val_successes_by_threshold`
     değerlerini üretir; aktarımda fit + doğrulama havuzlu kNN, E06'nın yeniden hesapladığı kNN · baş ile aynıdır.

### Girdiler ve uygulama

10. **Girdiler.** İndirilen 28 dosya (dört kol × yedi çalıştırma) Git'te olmayan `.cache/runs/<kol>/<bölme>.npz`'ye
    kopyalanır. SHA-256'ları çalıştırma kayıtlarındaki `outputs.sha256` ile denetlenir ve
    `results/e07b_inputs_manifest.json`'a yazılır. D423'ün test kısmı `artifacts/probs_D423.npz` ile bit düzeyinde
    aynı olmalıdır; doğrulama ve test satırları E06/E07 kodunun yeniden kurduğu bölmeyle (`inner_partition`;
    kayıtlardaki indeks özetleri ve sayılar) aynı olmalıdır. Girdi kaynağı E07 değerlendirmesininkidir (`bench`,
    E06 `load_data`).
11. **Kod.** `e07b_blend.py` (saf fonksiyonlar), `run_e07b.py` (düzenleyici; Git ağacında izlenen bir değişiklik
    varsa çalışmaz), `test_e07b.py` (birim testleri: seçim ve eşitlik kuralı, komşu sızıntısı, w = 1 ve w = 0
    özdeşlikleri, satır hizalama, uyum analizinin hesabı). Kod ve testler gerçek değerlendirmeden önce
    commit'lenir. Çıktılar: `results/e07b_tables.md`, `results/e07b_summary.json`, `results/run_info_e07b.json`,
    `artifacts/probs_E07B.npz`, `artifacts/e07b_routes.csv.gz`; log `logs/e07b/`.
12. **Yorum notları.**
    - w, D423'ün epoch'unu ve eşiğini seçmek için kullanılan aynı iç doğrulama kümesinde seçilir. D423'ün
      doğrulama olasılıkları en iyi epoch'ta alındığı için hafif iyimserdir; bu, w'yi A'ya doğru (büyük w)
      itebilir. kNN'nin doğrulama tahminlerinde böyle bir seçim yoktur.
    - Birincil kNN, E05'inkinden yaklaşık %15 küçük bir havuz kullanır (doğrulama satırları hariç); tek başına
      doğruluğu E05'in %69,31'inden biraz düşük olabilir. E05 ile doğrudan karşılaştırma ikincil havuzla yapılır.
    - E07-B yeni bir model eğitmez; GPU kullanılmaz. B'nin A bileşeni L40S'te (bf16), E06-B ise yerel RTX 4070'te
      üretildi.
