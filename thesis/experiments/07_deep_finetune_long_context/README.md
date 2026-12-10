# E07 — Laya'nın derin fine-tuning'i ve uzun girdi

> **Durum: önceden kayıt (preregistration).** Bu belge, kod ve testlerle birlikte, hiçbir gerçek çalıştırmadan
> (aşama 0, kollar, değerlendirme) önce commit'lendi. Yalnız birim testleri, duman testleri (smoke test) ve bir
> bulut hız ölçümü çalıştırıldı. Donanım ve derin kol kararı 20 Kasım 2026'da, gerçek çalıştırmadan önce verildi
> (aşağıdaki kutu). **Sonuçlar: çalıştırılmadı.**

> **Güncelleme (20 Kasım 2026, gerçek çalıştırmadan sonra eklendi).** Gerçek çalıştırma (Modal, NVIDIA L40S, tam
> fine-tuning, bf16) ve değerlendirme yapıldı. Sonuçlar aşağıdaki "Kısa sonuç"ta ve belgenin sonundaki tarihli
> bölümlerdedir: "Sonuçlar (20 Kasım 2026)", "E07-A ve E07-B: sonuçlar", "Ek hesaplar (önceden kayıtlı değil)",
> "Yürütme kaydı", "Sınırlılıklar", "Açık konular". Yukarıdaki durum satırı önceden kayıt anını gösterir; önceden
> kayıtlı metin ve karar kutusu değiştirilmedi.

## Kısa sonuç (20 Kasım 2026)

- **Derin fine-tuning yardım etti (C1; önceden belirlenen kurala göre sağlam).** D423 (tam fine-tuning, 423
  görünümü) Sample-Avg %70,78, Dataset-Avg %72,40; F423 (dondurulmuş kodlayıcı, aynı görünüm) %70,02 / %71,29.
  C1 = D423 − F423 = +0,76 puan Sample-Avg; %95 aralık 42, 999 ve 3407'de sıfırın üstünde (3/5 bölme: "sağlam
  pozitif"). Dataset-Avg'de +1,11 puan, aralık yalnız 999 ve 2025'te sıfırın üstünde (sağlam değil).
- **Uzun girdi yardım etmedi (C2, C3).** Ffull − F423 = −0,22, Dfull − D423 = −0,86 puan Sample-Avg; ikisi de sağlam
  değil (C3'te aralık 2025 ve 3407'de sıfırın altında). İkisinin birlikte olduğu Dfull, E06-B'den ve F423'ten farklı
  değil: C4 −0,18, C5 −0,10 puan.
- **Önceden belirlenen yayın adayı kuralı D423'ü seçti** (en düşük ortalama doğrulama BCE'si, 0,56146). Kullanıcı ad
  koydu: **E07-A := D423.** Tezin şimdiye kadarki en iyi yönlendiricisidir (%70,78 / %72,40). E06-B'ye
  (Mini-Intelligence v1) göre +0,68 puan Sample-Avg; aralık 3/5 bölmede sıfırın üstünde (E07-B'nin önceden kayıtlı
  ikincil kıyası; farklı donanımlar arasında). E07-B'nin w'yi BCE ile seçen ikincil varyantı daha yüksek bir ortalama
  verdi (%71,18 / %72,68), ama E07-A'ya karşı sağlam değil ve önceden belirlenmiş birincil kural değildi.
- **E07-B (E07-A + TF-IDF kNN karışımı) birincil kıyasta sonuç vermedi:** B − A = −0,04 puan Sample-Avg, −0,62 puan
  Dataset-Avg; sağlam değil. **E07-A en iyi mimari olarak kalır.**
- **LiveCodeBench aktarımı kötüleşti:** D423 %27,87 (1.055 sorgunun hepsini Qwen2.5-Coder-7B-Instruct'a gönderdi),
  Best Single %67,68. Eşikli Dfull %60,57'ye çıktı; yine Best Single'ın altında. ARC tavanda: bütün yöntemler
  %93,43–%94,20, hiçbir fark anlamlı değil.
- **Olasılık kalitesi:** derin kolların olasılıkları daha iyi; ARC'de Brier D423 0,1391, F423 0,1895, E06-B 0,1955.
  LiveCodeBench'te D423'ün log kaybı (0,7146) sabit 0,5 tahmininden (0,6931) kötü.
- **F423, E06-A'yı bit düzeyinde yeniden üretmedi** (farklı GPU; protokolde beklenen). Doğruluk aynı (−0,06 puan),
  ama 19.474 test satırının 3.524'ünde ham seçim değişti. Değişen satırlarda en yüksek iki olasılık arasındaki fark
  ortalama 0,013, değişmeyenlerde 0,031 (E06-A'nın olasılıkları; ek hesaplar, önceden kayıtlı değil).
- **Yürütme:** Modal'da L40S; `modal billing report`'a göre toplam 9,08 $ (gerçek çalıştırma 7,93 $). İstemci
  durdurulunca uzak düzenleyici iptal edildi; derin aşamalar `modal deploy` + `spawn` ile aynı commit ve ayarlarla
  başlatıldı ("Yürütme kaydı").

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

## Sonuçlar (20 Kasım 2026)

Kaynaklar: [`results/tables.md`](results/tables.md) ve `results/summary.json` (`run.py --stage eval`, commit
`7913c3c`, yerelde CPU, 70 sn), çalıştırma kayıtları `results/runs/<kol>/<bölme>.json`, aşama 0
`results/lr_selection.json`. Dört kol aynı donanımda üretildi: Modal, `NVIDIA L40S`, bf16, `--deep full`,
`--gc-tokens 2048` (`summary.json` `arms`). Sayılar yüzde, farklar puandır. Bootstrap E06'nınkidir (2.000 örneklem,
tohum 0). "Sağlam": %95 aralık beş resmî bölmenin en az 3'ünde aynı yönde sıfırı dışarıda bırakır.

### Aşama 0: kodlayıcı öğrenme oranı (seed 42, yalnız iç doğrulama)

| Kodlayıcı lr | En iyi epoch | Çalışan epoch | En iyi doğrulama BCE |
|---|---:|---:|---:|
| 1e-5 | 2 | 4 | 0,57384 |
| 2e-5 | 2 | 4 | 0,56759 |
| **5e-5 (seçildi)** | 3 | 5 | **0,56380** |

Seçilen lr, önceden kayıtlı ızgaranın **üst sınırıdır**; daha büyük bir lr denenmedi (Sınırlılıklar). Derin aşamalar
D423-42'nin eğitim özetini yeniden hesaplayıp `lr_selection.json` ile karşılaştırdı (geçti). Yeniden eğitilen
D423-42 aşama 0'daki ikiziyle aynı çıktı: doğrulama BCE farkı 0, en iyi epoch aynı, doğrulama olasılıklarının en
büyük farkı 0 (`runs/D423/42.json`, `stage0_comparison`).

### Beş resmî bölmenin ortalaması

| Yöntem | Sample-Avg ± SS | Dataset-Avg ± SS |
|---|---:|---:|
| F423 · dondurulmuş, 423 | %70,02 ± 0,98 | %71,29 ± 1,09 |
| Ffull · dondurulmuş, tam | %69,80 ± 0,71 | %71,24 ± 1,06 |
| **D423 · derin, 423 (= E07-A)** | **%70,78 ± 0,58** | **%72,40 ± 1,06** |
| Dfull · derin, tam | %69,92 ± 0,45 | %71,38 ± 0,51 |
| F423 · eşikli | %69,75 ± 0,68 | %71,13 ± 0,76 |
| Ffull · eşikli | %69,80 ± 0,58 | %71,18 ± 0,80 |
| D423 · eşikli | %70,40 ± 0,83 | %72,08 ± 0,93 |
| Dfull · eşikli | %69,86 ± 0,74 | %71,41 ± 0,61 |
| E06-A (kayıtlı) | %70,08 ± 0,91 | %71,27 ± 0,88 |
| E06-B (kayıtlı; Mini-Intelligence v1) | %70,10 ± 0,92 | %71,35 ± 1,11 |
| Best Single (Qwen3-8B) | %66,72 ± 0,87 | %68,01 ± 1,08 |
| E05 kNN · baş | %69,31 ± 0,51 | %70,57 ± 0,99 |
| E05 kNN · baş+son | %69,03 ± 0,42 | %70,33 ± 0,75 |
| E05 hibrit | %69,73 ± 0,41 | %70,48 ± 0,86 |

### Bölme bazında Sample-Avg (%)

| Seed | Test | F423 | Ffull | D423 | Dfull | E06-B | Best Single |
|---|---:|---:|---:|---:|---:|---:|---:|
| 42 | 3.450 | 68,67 | 68,99 | 70,09 | 70,12 | 68,87 | 66,23 |
| 999 | 3.450 | 69,22 | 69,16 | 70,35 | 69,39 | 69,22 | 65,71 |
| 2024 | 3.450 | 71,42 | 70,46 | 70,72 | 69,88 | 71,33 | 67,22 |
| 2025 | 3.448 | 70,19 | 69,61 | 70,97 | 69,55 | 70,36 | 66,27 |
| 3407 | 3.449 | 70,60 | 70,77 | 71,76 | 70,66 | 70,72 | 68,16 |

### Önceden belirlenen kıyaslar C1–C5

Birincil metrik ham yönlendirmenin Sample-Avg'sidir; Dataset-Avg ve eşikli sürümler ikincildir.

| Kıyas | Δ Sample-Avg | GA > 0 | GA < 0 | Sağlam? | Δ Dataset-Avg | GA > 0 | GA < 0 | Sağlam? |
|---|---:|---|---|---|---:|---|---|---|
| **C1 D423 − F423** (derin fine-tuning) | **+0,76** | 42, 999, 3407 | — | **evet, pozitif** | +1,11 | 999, 2025 | — | hayır |
| C2 Ffull − F423 (uzun girdi, dondurulmuş) | −0,22 | — | 2024 | hayır | −0,05 | — | — | hayır |
| C3 Dfull − D423 (uzun girdi, derin) | −0,86 | — | 2025, 3407 | hayır | −1,03 | — | 2024, 2025 | hayır |
| C4 Dfull − E06-B (yeni tarif, yayımlanan tarife göre) | −0,18 | 42 | 2024 | hayır | +0,03 | 42 | — | hayır |
| C5 Dfull − F423 (ikisi birlikte) | −0,10 | 42 | 2024 | hayır | +0,09 | 42 | — | hayır |
| C1 eşikli | +0,65 | — | — | hayır | +0,94 | 999, 2025 | — | hayır |
| C2 eşikli | +0,05 | — | — | hayır | +0,05 | — | — | hayır |
| C3 eşikli | −0,54 | — | 2025, 3407 | hayır | −0,67 | — | 2024, 2025 | hayır |
| C4 eşikli | −0,05 | 42 | 2024, 2025 | hayır | +0,09 | 42 | — | hayır |
| C5 eşikli | +0,11 | 42 | — | hayır | +0,27 | — | — | hayır |

Bölme bazında farklar ve %95 aralıkları (ham, Sample-Avg, puan):

| Seed | C1 | C2 | C3 | C4 | C5 |
|---|---:|---:|---:|---:|---:|
| 42 | +1,42 [+0,46; +2,49] | +0,32 [−0,58; +1,25] | +0,03 [−0,90; +0,90] | +1,25 [+0,26; +2,38] | +1,45 [+0,46; +2,52] |
| 999 | +1,13 [+0,09; +2,17] | −0,06 [−1,01; +0,87] | −0,96 [−1,94; +0,03] | +0,17 [−0,84; +1,19] | +0,17 [−0,90; +1,19] |
| 2024 | −0,70 [−1,80; +0,41] | −0,96 [−1,80; −0,12] | −0,84 [−1,86; +0,14] | −1,45 [−2,58; −0,38] | −1,54 [−2,64; −0,43] |
| 2025 | +0,78 [−0,23; +1,74] | −0,58 [−1,54; +0,41] | −1,42 [−2,44; −0,46] | −0,81 [−1,89; +0,15] | −0,64 [−1,62; +0,32] |
| 3407 | +1,16 [+0,06; +2,20] | +0,17 [−0,75; +1,13] | −1,10 [−2,03; −0,14] | −0,06 [−1,10; +1,04] | +0,06 [−1,16; +1,22] |

**Karar (önceden belirlenen kurala göre):**

- **C1 (derin fine-tuning, aynı girdi): sağlam pozitif** (Sample-Avg; aralık 42, 999 ve 3407'de sıfırın üstünde,
  hiçbir bölmede altında değil). Bu deneyin tek sağlam etkisi budur. Dataset-Avg'de ve eşikli sürümde aynı yönde,
  ama sağlam değil.
- **C2 (uzun girdi, dondurulmuş): sağlam değil.** Ortalama −0,22 puan; yalnız 2024'te aralık sıfırın altında.
- **C3 (uzun girdi, derin): sağlam değil**, ama yön olumsuz: −0,86 puan; aralık 2025 ve 3407'de sıfırın altında, hiçbir
  bölmede üstünde değil. Uzun görünüm, derin fine-tuning'le birlikte kullanıldığında ortalamayı düşürdü.
- **C4 (Dfull − E06-B) ve C5 (Dfull − F423): sağlam değil**; işaretleri bölmeye göre değişiyor (42'de pozitif,
  2024'te negatif). C4 farklı donanımlar arasındadır (Dfull: L40S; E06-B: yerel RTX 4070).

### Girdisi değişen sorgular (içerik > 423 token)

Her resmî bölmenin test kümesinde 1.172–1.213 sorgu (yaklaşık üçte bir) bu alt kümededir; LiveCodeBench'te 1.055'in
820'si, ARC'de hiçbiri.

| Yöntem | Alt küme | Tümleyen |
|---|---:|---:|
| F423 | %66,73 | %71,76 |
| Ffull | %66,15 | %71,73 |
| D423 | %67,18 | %72,68 |
| Dfull | %66,63 | %71,66 |
| E06-A (kayıtlı) | %66,50 | %71,97 |
| E06-B (kayıtlı) | %66,78 | %71,86 |
| Best Single | %64,26 | %68,03 |
| E05 kNN · baş | %66,37 | %70,86 |
| E05 kNN · baş+son | %65,25 | %71,03 |
| E05 hibrit | %66,49 | %71,45 |

| Kıyas | Δ alt küme | GA > 0 | GA < 0 | Δ tümleyen | GA > 0 | GA < 0 |
|---|---:|---|---|---:|---|---|
| C1 | +0,45 | 3407 | — | +0,93 | 42, 2025 | — |
| C2 | −0,58 | — | — | −0,02 | — | — |
| C3 | −0,55 | — | — | −1,02 | — | 2025 |
| C4 | −0,15 | — | — | −0,19 | 42 | — |
| C5 | −0,10 | — | — | −0,10 | 42 | 2024 |

Uzun görünüm, girdisi gerçekten değişen sorgularda da yardım etmedi: C2 ve C3 alt kümede −0,58 ve −0,55 puan, hiçbir
bölmede anlamlı değil. C3'ün kaybının büyüğü tümleyende (−1,02 puan), yani girdisi iki görünümde **aynı** olan
sorgulardadır: bu sorgularda Dfull'u D423'ten ayıran girdi değil, modelin kendisidir (uzun girdilerle ve onların batch
düzeniyle eğitildi). C1'in kazancı da iki tarafta vardır (+0,45 ve +0,93).

### Veri kümesi bazında doğruluk (beş bölmenin ortalaması, %)

| Veri kümesi | F423 | Ffull | D423 | Dfull | E06-B | Best Single |
|---|---:|---:|---:|---:|---:|---:|
| aime | 68,89 | 72,22 | 71,11 | 71,11 | 71,11 | 73,33 |
| bbh | 89,01 | 89,51 | 90,31 | 89,20 | 89,38 | 83,83 |
| emorynlp | 38,72 | 38,05 | 38,72 | 36,14 | 38,15 | 39,58 |
| finqa | 73,40 | 72,77 | 73,87 | 74,10 | 73,87 | 74,51 |
| gpqa | 56,33 | 55,33 | 58,67 | 55,67 | 54,67 | 54,00 |
| humaneval | 74,40 | 73,60 | 77,60 | 76,40 | 74,40 | 58,40 |
| kandk | 79,72 | 79,15 | 80,19 | 79,62 | 79,62 | 75,36 |
| korbench | 60,67 | 60,30 | 60,51 | 60,24 | 60,51 | 54,28 |
| livecodebench | 65,74 | 63,72 | 66,94 | 64,42 | 66,37 | 67,57 |
| math500 | 93,33 | 92,80 | 93,47 | 93,87 | 93,47 | 93,47 |
| mathbench | 93,78 | 94,67 | 95,56 | 93,33 | 93,33 | 92,89 |
| mbpp | 73,45 | 73,65 | 75,15 | 74,68 | 73,11 | 53,92 |
| medqa | 79,27 | 79,21 | 79,69 | 79,69 | 78,95 | 77,80 |
| meld | 52,70 | 54,05 | 53,14 | 51,95 | 53,89 | 53,51 |
| mmlupro | 69,93 | 69,53 | 71,13 | 70,27 | 69,40 | 67,73 |

D423, 15 veri kümesinin 13'ünde F423'ten yüksek; korbench'te −0,16 puan, emorynlp'te 0,00 puan (−0,0005). Dfull,
11'inde D423'ten düşük, 2'sinde eşit (aime, medqa), 2'sinde yüksek (math500 +0,40, finqa +0,23). Sıralı farklar ek
hesaplarda (bölüm 4). Küçük kümelerde (aime bölme başına 18 test sorgusu; bir sorgu 5,56 puan) farklar gürültülüdür.

### Eşikli sürümler (Best Single'a geri dönüş)

Eşik, E06'nın kuralıyla iç doğrulamada seçildi. Resmî bölmelerde eşikli − ham farkı: F423 −0,27, Ffull +0,01, D423
−0,38, Dfull −0,06 puan Sample-Avg; hiçbiri hiçbir bölmede anlamlı değil. D423'ün doğrulamada seçtiği eşik 999, 2024
ve 3407'de 0'dır (eşikli = ham), 42'de 0,025, 2025'te 0,1. E06'daki gibi eşik dağılım içinde yardım etmiyor. Bölme
bazında kararlar `tables.md`'de ("Eşiğin değiştirdiği kararlar").

### Aktarım: LiveCodeBench ve ARC-Challenge

Tek veri kümesi olduğu için Dataset-Avg, Sample-Avg'ye eşittir.

| Yöntem | LiveCodeBench (1.055) | ARC-Challenge (1.172) |
|---|---:|---:|
| F423 · ham | %38,29 | %93,43 |
| Ffull · ham | %31,47 | %93,52 |
| D423 · ham | %27,87 | %94,03 |
| Dfull · ham | %39,91 | %94,20 |
| F423 · eşikli | %45,21 | %93,43 |
| Ffull · eşikli | %31,47 | %93,60 |
| D423 · eşikli | %27,87 | %94,03 |
| Dfull · eşikli | %60,57 | %93,69 |
| E06-A (kayıtlı) | %38,58 | %93,94 |
| E06-B (kayıtlı) | %36,49 | %93,69 |
| Best Single (Qwen3-8B) | %67,68 | %93,77 |
| E05 kNN · baş | %39,43 | %93,69 |
| E05 kNN · baş+son | %31,28 | %93,77 |
| E05 hibrit | %38,42 | %93,66 |

| Kıyas | LiveCodeBench Δ [%95 GA] | ARC Δ [%95 GA] |
|---|---:|---:|
| C1 D423 − F423 | −10,43 [−12,51; −8,25] | +0,60 [−0,51; +1,79] |
| C2 Ffull − F423 | −6,82 [−9,10; −4,36] | +0,09 [−0,94; +1,11] |
| C3 Dfull − D423 | +12,04 [+9,86; +14,22] | +0,17 [−0,17; +0,51] |
| C4 Dfull − E06-B | +3,41 [+0,85; +5,78] | +0,51 [−0,43; +1,54] |
| C5 Dfull − F423 | +1,61 [−0,95; +4,17] | +0,77 [−0,34; +1,88] |
| C3 eşikli | +32,70 [+29,86; +35,83] | −0,34 [−1,11; +0,43] |
| D423 − Best Single | −39,81 [−43,13; −36,68] | +0,26 [−0,77; +1,28] |
| Dfull − Best Single | −27,77 [−31,00; −24,74] | +0,43 [−0,51; +1,37] |
| Dfull eşikli − Best Single | −7,11 [−8,82; −5,50] | −0,09 [−0,85; +0,68] |

- **LiveCodeBench'te D423 çöktü:** %27,87, Best Single'ın 39,81 puan altında; E06'nın %38,58 / %36,49'undan da
  düşük. D423 1.055 sorgunun hepsini Qwen2.5-Coder-7B-Instruct'a gönderdi (o model bu kümede %27,87 doğru; ek
  hesaplar, bölüm 7). Eşik D423'te hiç tetiklenmedi (eşik 0,01). Dfull ham %39,91; eşikli Dfull %60,57 (eşik 0,1;
  1.055 sorgunun 857'sinde tetiklendi, 246 kararı düzeltti, 28'ini bozdu), ama yine Best Single'ın 7,11 puan
  altında. Bu sonuçlar tek bir veri kümesine dayanır.
- **ARC tavanda:** bütün yöntemler %93,43–%94,20; hiçbir fark anlamlı değil. ARC yönlendiricileri ayırt etmez.

### Olasılık kalitesi (Brier ve log kaybı, 20 aday üzerinde ortalama)

| Küme | F423 | Ffull | D423 | Dfull | E06-B |
|---|---:|---:|---:|---:|---:|
| Beş resmî bölmenin ortalaması: Brier | 0,1982 | 0,1982 | 0,1935 | 0,1945 | 0,1983 |
| Beş resmî bölmenin ortalaması: log kaybı | 0,5754 | 0,5754 | 0,5644 | 0,5660 | 0,5754 |
| LiveCodeBench: Brier | 0,2377 | 0,2337 | 0,2454 | 0,2240 | 0,2414 |
| LiveCodeBench: log kaybı | 0,7090 | 0,6873 | 0,7146 | 0,6650 | 0,7179 |
| ARC: Brier | 0,1895 | 0,1704 | 0,1391 | 0,1378 | 0,1955 |
| ARC: log kaybı | 0,5624 | 0,5188 | 0,4453 | 0,4425 | 0,5753 |

Sabit 0,5 tahmininin Brier skoru 0,25, log kaybı 0,6931'dir. Derin kollar resmî bölmelerin hepsinde ve ARC'de daha
iyi olasılıklar verdi (bölme bazında: `tables.md`). ARC'de doğruluk tavanda olduğu için aynı kalsa da olasılıklar
belirgin biçimde iyileşti. LiveCodeBench'te D423'ün log kaybı sabit 0,5 tahmininden kötü; Dfull'unki biraz iyi.
Beş bölme ortalamaları ek hesaplardan (`posthoc.json`) alındı.

### Yayın adayı (önceden belirlenen kural)

| Kol | Beş resmî bölmede ortalama en iyi doğrulama BCE |
|---|---:|
| F423 | 0,57265 |
| Ffull | 0,57365 |
| **D423** | **0,56146** |
| Dfull | 0,56472 |

Kural (test sonucuna bakmadan) **D423'ü** seçti. Testte de en yüksek ortalamalar D423'tedir. Kullanıcı 20 Kasım 2026'da
D423'e **E07-A** adını verdi. Not: derin kolların lr'si seed 42'nin iç doğrulamasında seçildiği için D423 ve Dfull'un
seed 42 doğrulama BCE'si biraz iyimserdir (önceden yazılmış yorum notu). D423'ün ARC-dışarıda checkpoint'i (fp32,
1.579.690.072 bayt, yeniden yükleme farkı 0) Modal Volume'unda durur; Git'te değildir.

### F423 ile E06-A'nın aynılık kontrolü

F423 E06-A'nın tarifiyle aynıdır, ama bulutta (L40S) üretildi; E06-A yerel RTX 4070'te. Protokol bu durumda bit
düzeyinde aynılık beklemez; fark yalnız raporlanır.

- 19.474 test satırında en büyük mutlak olasılık farkı **0,353** (2025). Ham seçim **3.524** satırda, eşikli seçim
  3.286 satırda farklı. Eşik 42 ve 2025'te, en iyi epoch 2025 ve 3407'de farklı. **Aynı değil.**
- Doğruluk aynı: F423 − E06-A = −0,06 puan Sample-Avg, +0,02 puan Dataset-Avg; hiçbir bölmede anlamlı değil. Eşikli
  sürümde −0,19 puan (yalnız 2025'te aralık sıfırın altında).
- Bulutta E06'nın yerel özellik önbelleği olmadığı için özellikler bit düzeyinde karşılaştırılamadı
  (`features_423_info.json`: `available: false`); fark özellik çıkarımında başlar ve başlık eğitimiyle büyür.
- Seçimler, en yüksek iki olasılığın birbirine yakın olduğu satırlarda değişti: değişen satırlarda E06-A'nın en
  yüksek iki olasılığı arasındaki fark ortalama 0,0126 (medyan 0,0077), değişmeyenlerde 0,0305 (0,0225); beş resmî
  bölmede değişen 3.259 seçimin 314'ü F423 lehine, 324'ü E06-A lehine doğruluk değiştirdi (net −10). Bunlar ek
  hesaplardır (önceden kayıtlı değil; "Ek hesaplar", bölüm 2). Sonuç: yönlendiricinin satır bazındaki seçimleri
  donanıma duyarlıdır, ortalama doğruluğu değil. C4 ve E06-A/B ile bütün kıyaslar bu farkı içerir.

### Literatür bağlamı (yalnız bağlam)

LLMRouterBench makalesinin Table 13'ünde yayımlanan Dataset-Avg değerleri: RouterDC %61,33, GraphRouter %70,29,
EmbedLLM %71,24, MODEL-SAT %71,88, Avengers %71,94 (E05 README Bulgu 9). E07-A'nın Dataset-Avg değeri %72,40, Dfull
%71,38, E06-B %71,35, E07-B %71,78.

Uyarılar: (1) bu yönlendiriciler bu repoda **yeniden çalıştırılmadı**; makalenin bölmeleri, aday kümesi ve
metriğinin bizimkiyle aynı olduğu doğrulanmadı. (2) Sayılar makaleden alındı; aralıkları yoktur, **anlamlılık
iddiası yapılmaz**. (3) E07-A ile E06 arasındaki kıyaslar ayrıca farklı donanımlar arasındadır. Bu sayılar yalnız
büyüklük sırası için verilir. Aynı beş bölmede bizim etiketlerimizden hesaplanan üst sınırlar: Oracle %90,17 /
%91,64, Dataset-Oracle %71,30 / %73,74 (Sample-Avg / Dataset-Avg; "E07-A ve E07-B: sonuçlar").

> **Güncelleme (24 Kasım 2026):** bkz. [`notes/LLMROUTERBENCH_KARSILASTIRILABILIRLIK.md`](../../notes/LLMROUTERBENCH_KARSILASTIRILABILIRLIK.md).
> (1) Değerler makalenin **Table 11**'indedir (arXiv:2601.07206v1, PDF s. 18); bu README'deki, önceden kayıtlı
> bölümlerdeki ve üretilmiş çıktılardaki (`tables.md`, `e07b_tables.md`, `posthoc.md`, JSON'lar, loglar, kodda
> `TABLE13`) "Table 13" adı yanlıştır, değerler doğrudur; bunlar kural gereği değiştirilmedi. (2) Uyarı 1'deki koşullar
> denetlendi: aday havuzu, 15 veri kümesi, `split_by_dataset_then_prompt`, %70/%30, beş seed, beş seed ortalaması ve
> metrik (AvgAcc = Dataset-Avg) aynı; Table 11'in 20 aday satırı bizim verimizle yeniden üretildi. Yönlendiriciler yine
> de yeniden çalıştırılmadı. (3) Ek uyarı: RouterDC, EmbedLLM, GraphRouter ve MODEL-SAT'ın değerleri makalede "Peak
> score on the test set" olarak işaretli (Figure 4); test bilgisini kullanmayan tek yayımlanmış yönlendirici Avengers'tır.
> E07-A − Avengers = +0,46 puan, E07-A'nın bölmeler arası standart sapması 1,06; "aynı düzeyde" denir, üstünlük iddiası
> yapılmaz.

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

## E07-A ve E07-B: sonuçlar (20 Kasım 2026)

Kaynaklar: [`results/e07b_tables.md`](results/e07b_tables.md), `results/e07b_summary.json`; `run_e07b.py`, commit
`51068b8` (temiz ağaç), yalnız CPU, 485 sn (`logs/e07b/run.log`). Ayrıntılı adımlar çalışma günlüğünde (B1–B4).

**Sağlık denetimlerinin hepsi geçti:** w = 1, E07-A'yı satır satır üretti (%70,78 / %72,40; `summary.json` ile fark
0); w = 0, E05 `select_models` ile aynı; fit + doğrulama havuzlu kNN, E05'in kayıtlı kNN · baş seçimlerini 17.247
sorgunun hepsinde aynen üretti (%69,31 / %70,57); hiçbir komşu havuz dışında değil; D423'ün eşikleri doğrulamadan
yeniden üretildi.

### Beş resmî bölmenin ortalaması

| Yöntem | Sample-Avg ± SS | Dataset-Avg ± SS |
|---|---:|---:|
| **E07-A · D423 ham** | **%70,78 ± 0,58** | **%72,40 ± 1,06** |
| E07-A · eşikli | %70,40 ± 0,83 | %72,08 ± 0,93 |
| kNN · baş, k = 32, fit havuzu (E07-B'nin bileşeni) | %69,09 ± 0,74 | %70,25 ± 1,20 |
| **E07-B · karışım (birincil)** | **%70,74 ± 0,95** | **%71,78 ± 1,44** |
| E07-B · eşikli (b) | %70,75 ± 0,74 | %72,16 ± 0,99 |
| E07-B · w BCE ile (a, ikincil) | %71,18 ± 0,69 | %72,68 ± 1,04 |
| E07-B · test komşuları fit + doğrulama (ikincil) | %70,90 ± 0,82 | %71,92 ± 1,21 |
| E07-B · k = 8 / 16 / 64 (d, ikincil) | %70,91 / %71,03 / %70,98 | %72,38 / %72,30 / %72,46 |
| E06-B (kayıtlı; Mini-Intelligence v1) | %70,10 ± 0,92 | %71,35 ± 1,11 |
| E05 kNN · baş (kayıtlı) | %69,31 ± 0,51 | %70,57 ± 0,99 |
| E05 hibrit | %69,73 ± 0,41 | %70,48 ± 0,86 |
| Best Single (Qwen3-8B) | %66,72 ± 0,87 | %68,01 ± 1,08 |
| Oracle (sorgu bazında; bağlam) | %90,17 ± 0,50 | %91,64 ± 0,85 |
| Dataset-Oracle (test kümesinde; bağlam) | %71,30 ± 0,60 | %73,74 ± 1,22 |

### Birincil kıyas: E07-B − E07-A (ham)

| Seed | w (birincil) | Δ Sample-Avg | %95 GA | Δ Dataset-Avg | %95 GA |
|---|---:|---:|---:|---:|---:|
| 42 | 0,3 | −0,64 | [−1,71; +0,38] | −1,08 | [−2,59; +0,45] |
| 999 | 0,7 | −0,06 | [−0,93; +0,78] | −1,32 | [−3,14; +0,45] |
| 2024 | 0,7 | +1,19 | [+0,38; +2,03] | +0,96 | [+0,07; +1,84] |
| 2025 | 0,3 | −0,70 | [−1,68; +0,29] | −1,67 | [−3,33; −0,11] |
| 3407 | 1,0 | 0,00 | [0,00; 0,00] | 0,00 | [0,00; 0,00] |
| **Ortalama** | | **−0,04** | GA > 0: 2024 | **−0,62** | GA > 0: 2024; GA < 0: 2025 |

**Karar: sağlam değil (Sample-Avg ve Dataset-Avg). E07-B, E07-A'yı geçmedi; E07-A en iyi mimari olarak kalır.**
3407'de doğrulama w = 1'i seçti (B = A). Doğrulama eğrileri düzdür (ör. 42'de w = 0,1–0,7 arasında 1.206 doğrulama
sorgusunun 876–880'i doğru), bu yüzden doğrulukla seçilen w gürültülüdür; 42 ve 2025'te seçilen 0,3 testte A'nın
altında kaldı. BCE ile w seçen ikincil varyant (her çalıştırmada 0,7–0,8) %71,18 / %72,68 verdi; E07-A'ya göre +0,41 /
+0,28 puan, yalnız 2024'te anlamlı, sağlam değil. Testteki w eğrisinin en yükseği w = 0,8'de %71,20'dir; yalnız
duyarlılık olarak raporlandı, hiçbir seçimde kullanılmadı.

### İkincil kıyaslar (önceden belirlenen)

| Kıyas | Δ Sample-Avg | GA > 0 | Sağlam? | Δ Dataset-Avg | GA > 0 | GA < 0 | Sağlam? |
|---|---:|---|---|---:|---|---|---|
| E07-B − E05 kNN · baş | +1,43 | 999, 2024, 2025, 3407 | evet (+) | +1,21 | 2024, 3407 | — | hayır |
| E07-B − E05 hibrit | +1,01 | 999, 2024, 3407 | evet (+) | +1,31 | 2024, 3407 | — | hayır |
| E07-B − Best Single | +4,02 | 5/5 | evet (+) | +3,77 | 5/5 | — | evet (+) |
| **E07-A − E06-B** (farklı donanım) | **+0,68** | 42, 999, 3407 | **evet (+)** | +1,05 | — | — | hayır |
| E07-B − E06-B (farklı donanım) | +0,64 | 999, 3407 | hayır | +0,43 | — | — | hayır |
| E07-A − E06-A (farklı donanım) | +0,70 | 999 | hayır | +1,13 | 999 | — | hayır |
| E07-B − Dfull | +0,82 | 2024, 3407 | hayır | +0,40 | 2024 | — | hayır |
| E07-B eşikli − E07-A eşikli | +0,35 | 2025 | hayır | +0,08 | — | — | hayır |
| E07-B eşikli − E07-B | +0,01 | 2025 | hayır | +0,38 | 42, 2025 | — | hayır |
| E07-B − kNN (fit havuzu) | +1,65 | 5/5 | evet (+) | +1,53 | 2024, 3407 | — | hayır |
| E07-A − kNN (fit havuzu) | +1,69 | 42, 999, 2025, 3407 | evet (+) | +2,15 | 999, 2025, 3407 | — | evet (+) |

Hiçbir ikincil kıyasta aralık bir bölmede bile sıfırın altında değil. Ek kıyaslar (`e07b_tables.md`): E07-A − E05 kNN ·
baş +1,47 puan (42, 999, 2025, 3407; sağlam), E07-A − Best Single +4,06 puan (5/5).

**"Yeni aday, yayımlanan Mini-Intelligence v1'den iyi mi?"** Sample-Avg'de önceden belirlenen kurala göre evet:
E07-A − E06-B = +0,68 puan, aralık 42, 999 ve 3407'de sıfırın üstünde, hiçbir bölmede altında değil. Dataset-Avg'de
+1,05 puan, ama hiçbir bölmede anlamlı değil. Kıyas farklı donanımlar arasındadır (E07-A: L40S, bf16; E06-B: RTX
4070); aynı tarifin iki donanımdaki farkı (F423 − E06-A) ortalamada −0,06 puandı. E07-A'nın E06-A'ya üstünlüğü yalnız
999'da anlamlı. Ek hesaplar bu iki kıyası aynı kodla yeniden üretti (fark 0).

### Uyum, alt küme, aktarım, olasılıklar

- **Uyum (A ile kNN, fit havuzu):** 17.247 sorgunun %31,00'inde aynı modeli seçtiler (uyuştuklarında doğruluk
  %74,31). Uyuşmayan 11.900 sorguda B 5.990 kez A'nın, 4.746 kez kNN'nin, 1.164 kez üçüncü bir modelin seçimini
  aldı; doğruluk B A'yı izlediğinde %75,31, kNN'yi izlediğinde %65,20 (bölme ortalaması). Uyuşmayan sorgularda
  yalnız A doğru 1.225, yalnız kNN doğru 934 kez.
- **Girdisi değişen sorgular:** B − A alt kümede +0,54 (yalnız 2024'te anlamlı), tümleyende −0,35 puan.
- **Aktarım:** LiveCodeBench'te B %33,18 (A %27,87; B − A +5,31 [+3,98; +6,82]), B eşikli %44,17, kNN (fit havuzu)
  %39,53; hepsi Best Single'ın (%67,68) çok altında (B − Best Single −34,50 puan). ARC'de B %94,11, A %94,03, Best
  Single %93,77; farklar anlamlı değil.
- **Olasılık kalitesi (beş bölme ortalaması):** Brier A 0,1935, kNN 0,2088, B 0,1942, B (w BCE ile) 0,1910; log
  kaybı 0,5644, 0,6168, 0,5648, 0,5577.

### Oracle değerleri: hangisi hangisi

`e07b_summary.json`'daki Oracle (%90,17 Sample-Avg / %91,64 Dataset-Avg) ve Dataset-Oracle (%71,30 / %73,74), **bizim
0/1 etiketlerimizden**, aynı beş resmî bölmenin test satırlarında hesaplandı (`shared.metrics.reference_scores`).
Bunlar E02/E03 raporlarındaki "Query Oracle %90,17 ± 0,50 / %91,64" ve "Dataset Oracle %71,30 ± 0,60 / %73,74"
değerleriyle aynıdır; ek hesaplar E03'ün kayıtlı `results/summary.json` değerleriyle birebir aynı olduğunu denetler.
Daha önce bazı notlarda geçen "Oracle %91,64 / Dataset Oracle %73,10 = makalenin veri kümesi bazındaki değerlerinin
ortalaması" ifadesi repodaki hiçbir belgede ya da sonuç dosyasında yoktur: %91,64 bizim Query Oracle'ımızın
Dataset-Avg'sidir, %73,10 hiçbir dosyada geçmez. Makalenin kendi Oracle değerleri bu repoda kullanılmadı. Tüm
sorgularda (11.481, bölmesiz; E01) değerler farklıdır: Query Oracle %90,42, Dataset Oracle %71,18. E07-A'nın
Dataset-Avg'si Dataset-Oracle'ın 1,34 puan altındadır (`e07b_tables.md`, "Oracle bağlamı"); Dataset-Oracle test
bilgisini kullandığı için ulaşılabilir bir yönlendirici değildir.

> **Güncelleme (24 Kasım 2026):** %73,10'un kaynağı bulundu: LLMRouterBench makalesinin Table 11'indeki ve Figure
> 4'ündeki Dataset Oracle'dır. Makale, beş seed ortalaması alınmış tablodan her veri kümesi için en iyi modeli seçer;
> biz her bölmede seçip sonra ortalama alırız (%73,74). Makalenin tanımıyla bizim verimizden %73,10 çıkar; makalenin
> Oracle'ı (%91,64) bizim Query Oracle'ımızın Dataset-Avg'siyle aynıdır. Bkz.
> [`notes/LLMROUTERBENCH_KARSILASTIRILABILIRLIK.md`](../../notes/LLMROUTERBENCH_KARSILASTIRILABILIRLIK.md), bölüm 4.

## Ek hesaplar (20 Kasım 2026, `posthoc_analysis.py`; önceden kayıtlı değil)

> **Önceden kayıtlı değil.** Bu bölümdeki her şey 2 × 2'nin ve E07-B'nin sonuçları bilindikten sonra hesaplandı.
> Hiçbiri önceden belirlenmiş bir kıyas değildir, hiçbir kararı değiştirmez; yorumlar hipotezdir.

[`posthoc_analysis.py`](posthoc_analysis.py) yalnız kayıtlı dosyaları okur (benchmark yok, model yok, GPU yok) ve
[`results/posthoc.md`](results/posthoc.md), `results/posthoc.json` yazar (log: `logs/posthoc.log`). Bootstrap E06'nınkidir
(E07 `scoring.paired_ci`). Betik commit'lenmeden, `dae4bbc`'nin temiz ağacından çalıştırıldı (izlenen değişiklik yok;
yalnız betiğin kendisi izlenmiyordu; özeti `posthoc.json`'da `script_sha256_lf`); iki çalıştırma bayt bayt aynı
çıktı verdi; betik, çıktılar ve log tek commit'te. İlk denemede veri kümesi farklarının sayımında bir hata bulundu
(kayan noktalı 1e-16'lık farklar negatif sayılıyordu) ve düzeltildi; commit'teki çıktılar düzeltilmiş betiktendir.

1. **D423 (E07-A) − E06-B ve D423 − E06-A.** Bölme bazında aralıklar `posthoc.md` bölüm 1'de; değerler E07-B'nin
   ikincil kıyaslarıyla birebir aynı (yukarıda). D423 − E06-B Dataset-Avg'de bölme bazında +0,23 ile +1,53 puan
   arasında, hiçbir bölmede anlamlı değil.
2. **F423 ile E06-A: yönlendiricinin duyarlılığı.** Aynı tarif, farklı GPU.

   | | 5 resmî bölme | 7 çalıştırma |
   |---|---:|---:|
   | Ham seçimi değişen satır | 3.259 / 17.247 | 3.524 / 19.474 |
   | F423 doğru, E06-A yanlış | 314 | 328 |
   | E06-A doğru, F423 yanlış | 324 | 347 |
   | İkisi doğru / ikisi yanlış | 1.821 / 800 | 2.019 / 830 |
   | Net (F423 − E06-A) | −10 | −19 |

   - Değişen satırların büyük çoğunluğunda iki yönlendiricinin seçtiği modeller aynı sonucu aldı (beş bölmede
     3.259'un 2.621'i); doğruluğu değiştiren 638 satır iki yöne neredeyse eşit bölündü.
   - En yüksek iki olasılık arasındaki fark (E06-A'nın olasılıkları, beş bölme): değişen satırlarda ortalama 0,0126,
     medyan 0,0077, satırların %56,9'unda 0,01'den küçük; değişmeyen satırlarda ortalama 0,0305, medyan 0,0225,
     %25,3'ünde 0,01'den küçük. F423'ün olasılıklarıyla da aynı tablo (0,0112 ve 0,0279).
   - Değişen satırların %62,6'sında F423'ün seçtiği model E06-A'nın ikinci sıradaki modeliydi.
   - Değişen satır sayısı, en iyi epoch'un farklı olduğu bölmelerde çok daha büyük: 2025'te 1.264, 3407'de 1.150;
     epoch'un aynı olduğu 42, 999 ve 2024'te 380, 274 ve 191.

   Yorum: yönlendirici birçok sorguda iki ya da daha çok aday arasında neredeyse kararsızdır; küçük sayısal farklar
   (GPU, bf16, epoch) bu sorgularda seçimi değiştirir, ama seçilen adaylar benzer ölçüde başarılı olduğu için ortalama
   doğruluk değişmez. Satır bazındaki seçimler tek başına yeniden üretilebilir sayılmamalıdır.
3. **Aşırı uyum eğrileri.** D423'ün en iyi epoch'u 7 çalıştırmanın 6'sında 3 (2024'te 4); hiçbiri erken durmadı (5
   epoch). Dfull'da 5'inde 3, 42'de 2 (4 epoch'ta erken durdu), LiveCodeBench'te 4. Beş resmî bölmenin ortalaması:

   | Kol | Ort. en iyi doğrulama BCE | Doğrulama düşüşü (epoch 1 → en iyi) | Fark: doğrulama − eğitim (en iyi epoch) | Doğrulama artışı (en iyi → son) | Son epoch'ta eğitim BCE |
   |---|---:|---:|---:|---:|---:|
   | D423 | 0,56146 | 0,0288 | 0,0353 | +0,0251 | 0,4002 |
   | Dfull | 0,56472 | 0,0334 | 0,0098 | +0,0161 | 0,4316 |

   Eğitim BCE'si son epoch'ta 0,38–0,46'ya iner, doğrulama BCE'si çoğunlukla 3. epoch'tan sonra yükselir: 395
   milyon parametre yaklaşık 6.800 sorguyu birkaç epoch'tan sonra ezberlemeye başlıyor; erken durdurma en iyi
   epoch'u seçtiği için test sonuçları bu ezberlemeden korunur. Aşama 0'da 1e-5 ve 2e-5 en iyiye 2. epoch'ta ulaştı ve sonra
   doğrulama BCE'si daha hızlı yükseldi (4. epoch'ta +0,0467 ve +0,0325). Not: eğitim BCE'si epoch boyunca, dropout
   açıkken ölçülen ortalamadır; doğrulama BCE'si epoch'tan sonra ölçülür. Karşılaştırma için dondurulmuş başlıklar
   (16 epoch) en iyi epoch'a 8.–15. epoch'ta ulaştı. Bütün eğriler `posthoc.md` bölüm 3'te.
4. **Veri kümesi bazında farklar** (`posthoc.md` bölüm 4): D423 − F423 en büyük humaneval +3,20, gpqa +2,33, aime
   +2,22 (küçük kümeler); en küçük korbench −0,16. Dfull − D423 en olumsuz gpqa −3,00, emorynlp −2,58, livecodebench
   −2,52, mathbench −2,22; olumlu yalnız math500 +0,40 ve finqa +0,23.
5. **Bağlam.** Oracle ve Dataset-Oracle yukarıda ("Oracle değerleri"); Table 13 değerleri "Literatür bağlamı"nda.
6. **C2/C3 için olası nedenler (hipotezler; hiçbiri test edilmedi):**
   - *lr yalnız 423 görünümünde seçildi.* Aşama 0 D423-42 ile yapıldı ve seçilen 5e-5 iki görünüme de uygulandı.
     Tam görünüm daha uzun dizilerle ve daha çok mikro-batch'le (gradyan birikimiyle) eğitilir; en iyi lr farklı
     olabilir.
     Dfull'un ortalama doğrulama BCE'si D423'ünkinden yüksek (0,56472'ye karşı 0,56146).
   - *Laya'nın kendi ince ayarı 512 tokenlık girdiyle yapıldı.* Beş bölmenin 9.512 farklı test sorgusunun %28,8'inin
     içeriği 510 tokendan uzun (kodlayıcı girdisi 512 konumu aşar); LiveCodeBench'te %58,3. Bu konumları yalnız
     ModernBERT'in ön eğitimi gördü (önceden kayıtlı risk).
   - *Baş+son görünümü sorguyu tanıtan kısımları zaten tutuyor.* Uzun sorgularda baş (talimat, bağlam) ve son (soru,
     seçenekler, biçim isteği) sorguyu en çok tanıtan kısımlar olabilir ve 423 görünümünde vardır (sorguların içeriği
     bu açıdan incelenmedi). E05'te baş+son görünümü tek başına etkisizdi (C − A = −0,04). Dondurulmuş kodlayıcıda
     (C2) uzun görünüm girdisi değişen sorgularda −0,58, değişmeyenlerde −0,02 puan verdi.
   - *Yönlendirme sinyalinin çoğu veri kümesi düzeyinde.* E07-A'nın Dataset-Avg'si Dataset-Oracle'ın 1,34 puan
     altında; Sample-Avg'de E07-A %70,78, Dataset-Oracle %71,30. Sorgunun hangi veri kümesine benzediğini 423 token
     zaten gösteriyorsa, uzun girdinin ekleyebileceği bilgi azdır.
7. **LiveCodeBench aktarımı.** D423 1.055 sorgunun hepsini Qwen2.5-Coder-7B-Instruct'a gönderdi (%27,87); F423
   sorguların %65,9'unu bu modele, kalanını GLM-Z1-9B-0414 ve Qwen3-8B gibi modellere gönderdi (%38,29). E05'te de
   kod sorguları Qwen2.5-Coder'a gidiyordu (`code` satırı mbpp ve humaneval'dan öğrenilmişti); derin fine-tuning bu
   bağı daha kesin yaptı (hipotez: kod kümelerinin eğitim örnekleri yüzünden). Dfull ham %39,91; eşikli Dfull
   %60,57'ye çıktı (eşik 0,1; seçimlerin %81,2'si Qwen3-8B), yine Best Single'ın altında. ARC'de derin kolların olasılıkları belirgin biçimde daha iyi (Brier D423 0,1391, Dfull 0,1378;
   F423 0,1895, E06-B 0,1955) ama doğruluk tavanda olduğu için farklar anlamsız.

## Bulgular

1. **Derin fine-tuning yardım etti (önceden belirlenen C1, sağlam).** Kodlayıcının tamamını eğitmek, aynı girdiyle
   dondurulmuş kodlayıcıya göre +0,76 puan Sample-Avg kazandırdı (3/5 bölmede anlamlı). E06-B'nin tek rank-8
   matrisi +0,02 puan vermişti. Olasılıklar da iyileşti (beş bölmede Brier 0,1982'den 0,1935'e).
2. **Uzun girdi yardım etmedi (C2, C3; sağlam değil, yön olumsuz).** Dondurulmuş kodlayıcıda −0,22, derin
   kodlayıcıda −0,86 puan. Derin kolda kayıp, girdisi iki görünümde aynı olan sorgularda da var (−1,02): uzun
   girdiyle eğitim modeli genel olarak kötüleştirdi.
   Nedenleri test edilmedi (ek hesaplar, bölüm 6).
3. **E07-A (D423) tezin en iyi yönlendiricisi:** %70,78 / %72,40. Yayın adayı kuralıyla seçildi; Mini-Intelligence
   v1'e (E06-B) göre +0,68 puan, Sample-Avg'de sağlam (farklı donanım). Best Single'a göre +4,06 puan (5/5).
4. **kNN ile karıştırmak (E07-B) ek kazanç vermedi** (birincil kıyas −0,04 puan). Doğrulamada w eğrileri düz; kNN'nin
   tamamlayıcı bilgisi, doğrulukla seçilen w ile güvenilir biçimde kullanılamadı.
5. **Dağılım dışı aktarım çözülmedi, derin modelde kötüleşti.** LiveCodeBench'te D423 %27,87 (Best Single %67,68).
   Fine-tuning, yönlendiriciyi eğitim kümesinin veri kümesi ailelerine daha sıkı bağlıyor olabilir (hipotez). Eşikli
   Dfull %60,57 ile
   en yakın sonuçtu, ama tek veri kümesine dayanır.
6. **Satır bazındaki seçimler donanıma duyarlı, ortalama doğruluk değil** (ek hesaplar): aynı tarif farklı GPU'da
   seçimlerin %18'ini değiştirdi (19.474'te 3.524), doğruluğu değiştirmedi.
7. **Bağlam:** E07-A'nın Dataset-Avg'si (%72,40) LLMRouterBench Table 13'ün yayımlanan değerlerinin üstünde sayısal
   olarak; bu yönlendiriciler burada yeniden çalıştırılmadığı için bir üstünlük iddiası yapılmaz.
   *Güncelleme (24 Kasım 2026):* tablo Table 11'dir; protokol aynıdır, fark (+0,46 puan, Avengers'a karşı) bölmeler
   arası standart sapmadan küçüktür ("Literatür bağlamı"ndaki not).

## Hız ve kaynak kullanımı (Modal, NVIDIA L40S, bf16)

| Aşama | Süre (fonksiyon) | 5 epoch tahmini (README, "Bulut ölçümü") |
|---|---:|---:|
| `frozen` (iki görünümün çıkarımı + 14 başlık) | 145,6 sn | 0,07 sa |
| `lr` (aşama 0, 3 çalıştırma) | 1.449 sn | 0,47 sa |
| `deep423` (7 çalıştırma) | 4.175 sn | 1,19 sa |
| `deepfull` (7 çalıştırma) | 7.381 sn | 2,17 sa |

Süreler `logs/run_nvidia-l40s/modal_<aşama>.log`'daki fonksiyon kayıtlarındandır (fonksiyonun içinde ölçüldü:
checkout dahil, konteynerin açılışı hariç).

- **Çalıştırma başına eğitim:** D423 8,7–12,5 dk, Dfull 12,8–23,8 dk (aktarım çalıştırmalarının fit kümesi daha
  büyük). Eğitim hızı D423 65,9–71,9, Dfull 33,8–39,4 sorgu/sn; test tahmini D423 271–287, Dfull 178–299 sorgu/sn.
- **Bellek:** en yüksek ayrılan GPU belleği D423 9,06–9,08 GiB, Dfull 9,13–9,15 GiB (48 GB'lık L40S'in küçük bir
  kısmı). Gradyan checkpoint yalnız Dfull'da açıldı: epoch başına 34–61 mikro-batch (2.048 tokendan uzun tek sorgular).
- **Checkpoint'ler:** D423-arcc ve Dfull-arcc fp32 safetensors (1.579.690.072 ve 1.579.690.080 bayt); ikisi de
  kaydedildikten sonra diskten yeniden yüklendi, doğrulama logit farkı 0. Modal Volume `e07-runs`'ta durur.
- **Yerel değerlendirme:** `--stage eval` 70 sn (CPU); E07-B 485 sn (CPU); ek hesaplar yaklaşık 3 sn.

## Yürütme kaydı (20 Kasım 2026)

Zamanlar UTC+3'tür. Ayrıntılar: [`CLOUD.md`](CLOUD.md) ("Kesinti ve kurtarma") ve çalışma günlüğü (adım 22–24 ve 26).

1. **Başlatma (07:35).** Karar commit'i `fe76c2e`; çalıştırılan commit `1d834b2` (karar commit'inden sonra yalnız
   seyrek checkout'a `.gitignore` dosyaları eklendi ve günlük güncellendi; eğitim kodu aynı). Komut: `modal run
   --detach cloud/modal_e07.py::plan --commit 1d834b2… --gpu L40S --gc-tokens 2048 --save-checkpoint-for arcc`
   (uygulama `ap-E2BMxuajWQQ3vImirYTYFT`). Uzak düzenleyici `frozen` ve `lr`'yi 07:35:46'da ayrı L40S
   konteynerlerinde başlattı. Bütün aşamalarda Git kaydı: commit `1d834b2`, `dirty=false`; girdi dosyasının JSON ve xz
   SHA-256'ları manifestle aynı.
2. **Kesinti (07:37:56).** Bilgisayardan bağımsızlığı göstermek için yerel istemci durduruldu. Uygulama logu:
   `Received a cancellation signal while processing input` → Modal uzak düzenleyiciyi (`plan_remote`) iptal etti.
   Önceden başlatılan `frozen` (bitti 07:38, 145,6 sn) ve `lr` (bitti 07:59, 1.449 sn) çıkış 0 ile tamamlandı;
   `deep423` ve `deepfull` başlatılmadı. Kayıt: `logs/run_nvidia-l40s/modal_app_plan_ap-E2BMxuajWQQ3vImirYTYFT.log`.
   Ayrık modda Modal yalnız son tetiklenen fonksiyonu yaşatır; bu kural düzenleyiciyi korumadı. Kurulumdaki ayrık mod
   denemesi bunu göstermemişti, çünkü orada tek aşama düzenleyicinin ilk adımında başlatılmıştı.
3. **Kurtarma (08:04).** Aynı commit'teki `cloud/modal_e07.py` deploy edildi (`modal deploy`; uygulama
   `ap-xnteCbiydMlCG5G1CyY0EQ`) ve iki derin aşama `cloud/spawn_deep.py` ile başlatıldı:
   `modal.Function.from_name("e07-laya", "run_stage").with_options(gpu="L40S", timeout=…).spawn(…)`; aynı commit,
   etiket `l40s_full_bf16_gc2048` ve argümanlar. İstemci hemen çıktı. Derin aşamalar
   `lr_selection.json`'daki lr'yi (5e-5) kullandı; D423-42'nin eğitim özeti uyuşmasaydı kod çalışmazdı (yeniden
   eğitilen D423-42 aşama 0 ikiziyle aynı). `deep423` 09:14'te (4.175 sn), `deepfull` 10:07'de (7.381 sn) çıkış 0
   ile bitti; deploy edilmiş uygulama 10:19'da durduruldu. Kayıt: `logs/run_nvidia-l40s/modal_app_deploy_ap-xnteCbiydMlCG5G1CyY0EQ.log`.
   Protokol açısından fark yoktur: aşamalar, planın kendisinin başlatacağı komutun aynısıyla, aynı commit'ten ve aynı
   GPU türünde çalıştı; yalnız başlatan süreç farklıydı.
4. **Donanım ayrıntısı.** Dört aşamanın hepsinde aygıt adı `NVIDIA L40S`. `frozen` Modal'ın eu-west bölgesinde
   (sürücü 610.57.04), `lr`, `deep423` ve `deepfull` us-east bölgesinde (sürücü 620.70.06) çalıştı.
5. **Sonuçlar ve değerlendirme.** Küçük sonuç dosyaları `cloud/fetch_results.py` ile indirildi (`7913c3c`, 10:21);
   `run.py --stage eval` yerelde `7913c3c`'nin temiz ağacından çalıştı (`7811b10`); loglar `--stage logs` ile
   `logs/run_nvidia-l40s/`'a kopyalandı (`882227b`). Sonra E07-A/E07-B ön kaydı (`27e7dd7`), kodu (`51068b8`) ve
   değerlendirmesi (`dae4bbc`), en son ek hesaplar.
6. **Harcama.** `modal billing report` (20 Kasım 2026, 11:20; `logs/run_nvidia-l40s/modal_billing_hourly_20261120.json`):
   **toplam 9,08 $**; gerçek çalıştırma 7,93 $ (düzenleyici uygulaması, yani `frozen` + `lr`, 1,04 $; deploy edilmiş
   uygulama, yani `deep423` + `deepfull`, 6,88 $); kurulum, hız ölçümü ve duman testleri 1,16 $ (günlük adım 21'de o
   anki raporla 1,15 $ yazılmıştı). Gerçek çalıştırma tahmin aralığının (5,2–8,3 $) içinde kaldı. Koordinatörün Modal
   panelinden bildirdiği ölçülen tutar 9,28 $'dı; aradaki 0,20 $ `billing report`'ta görünmüyor, kaynağı bulunamadı.
   Hepsi Modal aylık ücretsiz kredisinden; harcama sınırı 0 $.
7. **Bulutta kalanlar.** `e07-runs` Volume'unda D423-arcc ve Dfull-arcc checkpoint'leri (fp32, ~1,6 GB'lık iki dosya),
   özellik önbellekleri ve çalıştırma başına olasılıklar durur; hiçbir şey silinmedi (temizlik komutları: `CLOUD.md`,
   bölüm 6).

## Sınırlılıklar

- **lr ızgaranın sınırında.** Seçilen 5e-5, önceden kayıtlı {1e-5, 2e-5, 5e-5} ızgarasının en büyüğüdür. Daha büyük
  bir lr daha iyi olabilirdi; bu deneyde denenmedi. Doğrulama BCE'si lr arttıkça düştü (0,57384 → 0,56759 →
  0,56380).
- **lr seed 42'nin doğrulamasında seçildi ve iki görünüme uygulandı.** Tam görünümün kendi en iyi lr'si aranmadı; C2
  ve C3'ün olumsuz yönü kısmen bundan olabilir (hipotez).
- **Seed 42 doğrulama yanlılığı.** Aynı seed 42 iç doğrulama kümesi hem lr seçiminde hem D423-42 / Dfull-42'nin epoch
  ve eşik seçiminde kullanıldı; bu çalıştırmaların doğrulama BCE'si biraz iyimserdir ve yayın adayı kuralına girer.
- **Tek eğitim tohumu.** Her bölmede tek bir eğitim çalıştırması var; tohumdan gelen varyans ölçülmedi. Aynı tarifin
  farklı GPU'daki tekrarı (F423) seçimlerin %18'ini değiştirdi.
- **Bölmeler örtüşür.** Beş resmî bölme aynı 11.481 sorgudan çekilir; bir sorgu birden çok test kümesinde olabilir.
  "3/5 bölme" kuralı bağımsız beş tekrar anlamına gelmez.
- **Dağılım içi test.** Resmî bölmelerin test kümeleri eğitim kümeleriyle aynı 15 veri kümesinden gelir.
  Dağılım dışı tek ölçümler LiveCodeBench ve ARC'dir; ikisi de tek veri kümesi.
- **LiveCodeBench aktarımı başarısız.** Derin fine-tuning aktarımı kötüleştirdi (D423 %27,87); eşik ve kNN karışımı
  açığı kapatmadı. E07-A gerçek kullanımda eğitim dağılımı dışındaki sorgularda Best Single'dan kötü olabilir.
- **Farklı donanımlar.** E07 kolları L40S'te, E06-A/B RTX 4070'te üretildi; C4 ve E07-A − E06-B kıyasları donanım
  farkını içerir.
- **Uzun görünüm için tek tarif.** Tam görünüm yalnız bir lr ve bir batch ayarıyla denendi; "uzun girdi yardım etmez"
  sonucu bu tarif için geçerlidir.
- **Literatür sayıları yeniden üretilmedi**; aynı koşulların sağlandığı doğrulanmadı. *Güncelleme (24 Kasım 2026):*
  koşullar doğrulandı (aynı); yönlendiriciler yine yeniden çalıştırılmadı, aralıkları yok ve dördü test kümesindeki en
  yüksek skordur. Bkz. [`notes/LLMROUTERBENCH_KARSILASTIRILABILIRLIK.md`](../../notes/LLMROUTERBENCH_KARSILASTIRILABILIRLIK.md).

## Açık konular ve sonraki adımlar

- **Mini-Intelligence v2 (olası).** E07-A'nın ARC-dışarıda checkpoint'i (D423-arcc, fp32, 1,58 GB) Modal Volume'unda
  durur. Yayın için E06'daki gibi bir yayın kontrolü (paketin kayıtlı ARC olasılıklarını yeniden üretmesi), boyut
  kararı (tam kodlayıcı ağırlıkları; v1 yalnız küçük bir adaptördü) ve herkese açık depoda kendi içinde yeterli bir
  README gerekir. Karar verilmedi.
- **Demo / gösterge paneli.** Ayrı bir fizibilite çalışması yazılıyor ve ayrıca commit'lenecek.
- **lr ızgaranın sınırında.** Daha büyük lr'ler (ör. 1e-4) yeni bir ön kayıtla denenebilir.
- **Uzun girdi.** Tam görünüm için ayrı lr seçimi ya da 512 konumu aşmayan bir görünüm (ör. ilk 255 + son 255)
  denenmedi.
- **LiveCodeBench aktarımı.** Dağılım dışı sorguyu tanıyan bir geri dönüş kuralı hâlâ yok.
- **Ek veri (E08 fikri, ertelendi).** Diskte 20 adayın hepsi için sonuçları olan ama 15 veri kümesinde olmayan üç
  küme var: Winogrande 1.267, ArenaHard 750, LiveMathBench 121 sorgu (20 Kasım 2026'da sayıldı). Eğitim verisini
  büyütmek ya da yeni aktarım kümeleri olarak kullanmak için.

## Dosyalar (çalıştırmadan sonra eklenenler, 20 Kasım 2026)

- `posthoc_analysis.py`, `results/posthoc.md`, `results/posthoc.json`, `logs/posthoc.log`: ek hesaplar (önceden
  kayıtlı değil).
- `e07b_blend.py`, `run_e07b.py`, `test_e07b.py`, `results/e07b_*.json|md`, `results/run_info_e07b.json`,
  `artifacts/probs_E07B.npz`, `artifacts/e07b_routes.csv.gz`, `logs/e07b/`: E07-B.
- `cloud/spawn_deep.py`: deploy edilmiş uygulamada aşama başlatma (kurtarmada kullanılan betik).
- `logs/run_nvidia-l40s/`: aşama logları, Modal fonksiyon kayıtları, iki uygulamanın Modal logu
  (`modal_app_*.log`) ve harcama raporu (`modal_billing_hourly_20261120.json`).

Yeniden çalıştırma (proje kökünden, CPU):

```powershell
.venv\Scripts\python.exe -X utf8 $e07\run_e07b.py          # E07-B (indirilmiş .cache/runs dosyaları gerekir)
.venv\Scripts\python.exe -X utf8 $e07\posthoc_analysis.py  # ek hesaplar (yalnız kayıtlı dosyalar)
```
