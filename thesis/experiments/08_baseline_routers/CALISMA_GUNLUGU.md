# E08 çalışma günlüğü

Zamanlar UTC+3'tür.

## 24 Kasım 2026 · Fizibilite ve onay

1. Fizibilite çalışması yalnız okuma yapılarak yazıldı (`%TEMP%\e08_study\E08_FIZIBILITE.md`; bu klasöre
   [`FIZIBILITE.md`](FIZIBILITE.md) olarak değiştirilmeden kopyalandı, SHA-256 `a12b1a49…`). Sonuç: Avengers, EmbedLLM
   ve GraphRouter ucuz; RouterDC ve MODEL-SAT bu bütçeyle yapılamaz.
2. Öğrenci planı onayladı. Koordinatör protokolü iletti: iki kol (replikasyon, adil), iki kontrol (gte-kNN,
   gte-başlık), tolerans ±1,0 / 2,0 puan, birincil ölçü Dataset-Avg, tez ifadesi kuralı, ertelenen ek veri fikrinin
   "E09 fikri" olarak yeniden adlandırılması.

## 24–25 Kasım 2026 · Ortam ve uygulama (gerçek çalıştırma yok)

3. `main` (`4fa3aec`) üzerinden `experiment/e08-baseline-routers` dalı açıldı.
4. Ayrı ortam `.venv-e08` kuruldu (Python 3.12.10). Yeni ortamdaki gibi `thesis-cuda.pth` eski ortamın
   `site-packages`'ını ekler (torch 2.14.0+cu130 vb.). `pip install --dry-run` yalnız iki paket kuracağını gösterdi;
   kurulanlar: torch-geometric 2.8.1 ve pyparsing 3.3.3 (eski ortama dokunulmadı). `GeneralConv` CPU ve CUDA'da
   çalıştı. `wandb` kurulmadı. Kök `.gitignore`'a `.venv-e08/` eklendi (izlenmeyen bir ortam provenance
   denetimlerini bozmasın diye). Koordinatör notu (25 Kasım 00:00 civarı): kullanıcı mobil internette; yeni paket
   indirilmeyecek, Modal'a yerelden yalnız küçük dosyalar yüklenecek.
5. Girdi dosyası doğrulandı: sıkıştırılmamış JSON SHA-256 `724f578e…` (E07 manifestiyle aynı), xz `b10639fa…`.
   E07-A `routes.csv.gz`'den yeniden hesap: Sample-Avg %70,78, Dataset-Avg %72,40.
6. Benchmark kodunun okunmasından çıkan ve tasarımı etkileyen bulgular:
   - **EmbedLLM değerlendirmesi gürültülü:** `evaluator_router` modeli `test_mode` olmadan çağırır (`mf.py` 162),
     yani alpha gürültüsü değerlendirmede de eklenir; `train()` global `args`'a bakar; eğitim batch'leri
     karıştırılmaz; `mf.py` import anında tohumları 42 yapar. README "Uygulama kararları" 1.
   - **GraphRouter kenarları maliyet taşır** ([fayda, normalize maliyet, skor]); girdi dosyasında maliyet yok, bu
     yüzden `bench_costs.py` yazıldı. Değerlendirme yardımcılarındaki kenar döngüsü (her epoch'ta 2 × ≈ 230 bin
     Python adımı) 10.000 epoch'ta saatler sürerdi; aynı değerleri veren vektörel sürüm eklendi ve orijinalle
     karşılaştırıldı.
   - **GraphRouter'ın `data_processing.utils`'i** import anında sentence-transformers, bert_score ve litellm yükler
     ve all-MiniLM-L6-v2 indirir; yönlendirici yalnız dört dosya yardımcısını kullanır, bu yüzden taslak modül.
   - **Avengers eşitlik kırması** modellerin kayıtlardaki sırasına bağlıdır; benchmark yükleyicisi dosyaları yola göre
     sıralar (yazarların Linux'unda büyük/küçük harf duyarlı). `baseline_records` bu sırayı üretir. Örnek bir
     finqa sonuç dosyasında kayıtlar artan indis sırasındaydı; `bench_costs.py` bunu her dosyada denetler.
   - **gte-Qwen2-7B-instruct:** `config.json`'da `is_causal: false`, `modeling_qwen.Qwen2Model.forward`'ın
     `is_causal` varsayılanı `False`; tokenizer `add_eos_token: true`; havuzlama `lasttoken`; varsayılan talimat
     yok. sentence-transformers 2.7.0'da `model_kwargs` olmadığından model fp32 yüklenip bf16'ya çevrilir.
7. Kod ve testler yazıldı; geliştirme sırasında (repo dışında, commit'lenmemiş kodla, CPU) bir yerel duman testi
   uçtan uca tamamlandı (≈ 150 kayıt, rastgele gömmeler, 48 sn). İlk denemede adil kolda test prompt'ları da
   maskelendiği için Avengers test sorgularını bulamadı; maskeleme yalnız seçim aşamalarında prompt'u boşaltacak
   biçimde düzeltildi. Metin listesi denetimi kurcalanmış bir metni yakalamıyordu (yalnız SHA listesine bakıyordu);
   metinlerin kendisi de karşılaştırılacak biçimde düzeltildi. Sekiz test dosyasında 59 testin hepsi geçti (biri
   metin dosyası henüz üretilmediği için atlandı).

## 25 Kasım 2026 · Commit, testler, girdiler ve duman testleri

8. Ön kayıt, kod ve testler `780e0e0`'da (00:20) commit'lendi. Ağaç temizken testler yeniden çalıştırıldı (loglar
   `logs/phase0/`): sekiz dosyada 59 testin hepsi geçti; yalnız yerel metin dosyası testi atlandı (o an
   dosya yoktu; `texts` aşamasından sonra yeniden çalıştırıldı, adım 12).
9. **Metinler** (`--stage texts`, `780e0e0`, 00:22): 12.676 metin (12.639 prompt, 20 model, 16 görev, 1 sabit görev
   açıklaması); `inputs/e08_texts.jsonl.xz` 2.344.416 bayt (sıkıştırılmamış JSON SHA-256 `baa005cf…`, liste özeti
   `00c27d4d…`); Modal duman alt kümesi `e08_texts_smoke50.jsonl.xz` 23.548 bayt (`375291f5…`). Kayıt:
   `results/texts_manifest.json`, `results/run_info_texts.json`.
10. **Maliyetler** (`--stage costs`, kilitle, 00:23, 35 sn): 16 veri kümesi × 20 model = 320 sonuç dosyası (3,13 GB);
    her (veri kümesi, model) için tek dosya vardı; bütün dosyalarda kayıtlar artan indis sırasında; 253.060 skorun
    hepsi E07 sonuç matrisiyle aynı; toplam maliyet 44,60 $. `inputs/e08_costs.npz` SHA-256 `ffe4882a…`. Kayıt:
    `results/costs_manifest.json`.
11. **Yerel duman testi** (`--stage smoke`, `780e0e0`, RTX 4070, kilitle, 47 sn; log `logs/phase0/smoke.log.gz`):
    seed 42'den ≈ 150 kayıt (her veri kümesinden 5 fit + 2 doğrulama + 3 test prompt'u) ve aynı kayıtlarda bir
    LiveCodeBench-dışarıda çalıştırması; rastgele 3.584 boyutlu gömmeler, gerçek maliyetler. Kısaltılmış ayarlar:
    Avengers k = 8 (replikasyon) ve ızgara k ∈ {2, 4}; EmbedLLM 3 epoch, batch 512; GraphRouter 20 epoch; kNN
    k ∈ {2, 4}. Bütün aşamalar (üç replikasyon, dört adil kol, iki kontrol, değerlendirme) uçtan uca tamamlandı.
    Seed 42 tekrarları üç yönlendiricide de bit düzeyinde aynı çıktı (GPU'da deterministik mod açık; PyTorch
    deterministik olmayan işlem uyarısı vermedi). Sayılar rastgele gömmelerle anlamsızdır; yalnız hattın çalıştığını
    gösterir.
12. Metin dosyası oluştuktan sonra hizalama testleri yeniden çalıştırıldı (`14cecb0`): 11 testin hepsi geçti, yerel
    dosya manifestle aynı (`logs/phase0/test_e08_alignment_after_texts.log`). Böylece 59 testin hepsi atlamasız geçti.
13. **Tam boyutlu zaman ölçümü** (`--stage probe`, `8823858`, RTX 4070, kilitle, rastgele gömmeler, seed 42; sonuç
    `results/probe_timing.json`, log `logs/phase0/probe.log.gz`). İlk sürüm yalnız toplam süreyi ölçtüğü için
    (kurulum ile epoch süresi ayrılamıyordu) ölçüm iki epoch sayısıyla yapılacak biçimde değiştirildi (`8823858`) ve
    yeniden çalıştırıldı:

    | İş | Ölçüm |
    |---|---|
    | Avengers replikasyonu (k = 64, n_init 10, 8.031 + 3.450 kayıt) | 22 sn |
    | EmbedLLM, d1024 | 11,1 sn/epoch (kurulum ≈ 27 sn) |
    | EmbedLLM, d3584 | 13,4 sn/epoch |
    | GraphRouter (11.467 sorgu, 229.340 kenar) | 0,35 sn/epoch |
    | gte-kNN / gte-başlık (bir çalıştırma) | 2,2 sn / 4,2 sn |

    EmbedLLM'de süre resmî değerlendiricinin sorgu başına döngüsünden gelir (her epoch eğitim ve test kümesinde
    11.481 ayrı ileri geçiş, ≈ 0,97 ms/sorgu). Yerel GPU için tahmin: EmbedLLM replikasyonu (5 × d1024 ≈ 1,6 sa,
    5 × d3584 ≈ 1,9 sa, tekrar 1,6 sa) ≈ 19 sa; EmbedLLM adil kolu (4 ızgara ≈ 4,9 sa + 6 çalıştırma ≈ 7,4–9 sa)
    ≈ 12–14 sa; GraphRouter (10.000 epoch ≈ 58 dk/çalıştırma; 6 replikasyon + 14 adil) ≈ 19–20 sa; Avengers ve
    kontroller < 15 dk. **Toplam ≈ 50–53 GPU-saati**; fizibilitedeki 8–17 saatin çok üstünde.
14. **Modal duman testi** (50 metin, gerçek model). Kullanıcının yerel bağlantısı mobil olduğu için yerelden yalnız
    `embed_modal.py` ve 23.548 baytlık metin alt kümesi yüklendi; imaj (torch 2.3.1 cu121, transformers 4.41.2,
    sentence-transformers 2.7.0, `pip check` temiz) ve 30,46 GB'lık model indirmesi Modal'da yapıldı.
    - İndirme (CPU fonksiyonu): 25 dosya, 170 sn; her dosya Hub'ın SHA-256 / git blob kimliğiyle aynı
      (`verified: true`). Volume `e08-hf`.
    - 1. deneme (`780e0e0` kodu): model yüklenemedi. transformers 4.41, uzak kodun kaynağında adı geçen her paketi
      önceden içe aktarmayı dener; `modeling_qwen.py` `flash_attn`'ı yalnız `is_flash_attn_2_available()` altında
      içe aktarır ama adı geçtiği için yükleme durdu (`logs/phase0/modal_smoke50_attempt1_flash_attn.log`).
      Düzeltme (`f4d9504`): `flash_attn` yalnız bu ön denetimden çıkarıldı (`get_imports`), dikkat SDPA kaldı
      (`flash_attn_2_available: false`, `attn_implementation: sdpa` kayıtlı).
    - 2. deneme (`f4d9504`): GPU işi tamamlandı ve çıktıyı Volume'a yazdı; yalnız fonksiyonun döndürdüğü sözlük yerelde
      açılamadı (`torch.__version__` bir `TorchVersion` nesnesi; istemci ortamında torch yok). Düzeltme
      (`bac8fdb`): dönüş değeri düz JSON. Çıktı Volume'dan indirildi (`fetch`, 716.928 bayt) ve kaydedildi
      (`results/embedding_smoke50.json`).
    - Sonuç: NVIDIA L40S, model yükleme 18,4 sn, 50 metin (39.500 Qwen tokenı, en uzun 2.639) 5,6 sn'de gömüldü
      (7.043 token/sn); bütün metinler EOS tokenıyla bitiyor; havuzlama `lasttoken`, modüller Transformer →
      Pooling → Normalize, ağırlıklar bf16; normlar 0,9970–1,0024; padding soldan.
    - Yol denetimi (3 metin, tek batch): model kartındaki elle yol (AutoModel → `last_token_pool` → normalize) ile
      sentence-transformers çıktısı arasında kosinüs 1,0000 / 1,0000 / **0,9974** (en uzun metin). Ayrıca aynı üç
      metnin ana gömmeyle kosinüsü 0,99986 / 0,99932 / 1,0. Yani bf16'da batch düzeni tek bir uzun metinde 1 − kosinüs
      ≈ 0,003 fark yaratabiliyor; ön kayıtlı duyarlılık işi (fp32, karışık batch, nedensel dikkat) bunu ölçecek.
    - Tahmin (tam liste, 12.676 metin, ≈ 5–5,5 milyon token): token hızıyla ≈ 12–13 dk gömme + yükleme; 50 metinlik
      sürenin metin sayısıyla doğrusal büyütülmesi (bu alt küme uzun metin ağırlıklı) üst sınır olarak ≈ 24 dk.
      Maliyet ≈ 0,5–0,8 $ (+ duyarlılık işi ≈ 0,2 $); üst sınır 5 $.
    - Harcama: `modal billing report --for today --show-resources` (Modal'ın günü UTC'dir): imaj kurma, indirme ve iki
      GPU denemesi toplam ≈ 0,05 $ (`logs/phase0/modal_billing_today.log`; rapor birkaç dakika geriden gelebilir).
    - Model Volume'u (`e08-hf`, 30,46 GB) gerçek gömme işi için tutuldu; ayda ≈ 2,6 $ tutar, iş bitince silinmeli.

## 25–28 Kasım 2026 · Bağımsız denetim ve Değişiklik 1 (gerçek çalıştırmadan önce)

15. Bağımsız bir denetçi `9051a53`'ü inceledi (notları ve prototipleri repo dışında, `%TEMP%\e08_audit\`).
    Engelleyici bulgu yok. Denetçi 59 testi yeniden çalıştırdı; hepsi geçti ve alt modül temiz kaldı.
    Bulgular ve yapılanlar:
    - **S1-emb (dış boşluk):** sentence-transformers 2.7.0 her metnin dış boşluklarını siler
      (`Transformer.tokenize`, `str(s).strip()`). Modal duman testindeki 0,9974 kosinüs bu yüzdendi; adım 14'teki
      "bf16 batch etkisi" yorumu yanlıştır (eski metin bırakıldı, README'ye düzeltme notu eklendi). 12.676 metnin
      3.194'ünde dış boşluk var; silindikten sonra çakışan metin yok. Gömme işi token sayılarını ve batch'leri
      silinmiş metinlerde hesaplar; duyarlılık işine "ham metin, elle yol" ayarı eklendi.
    - **S2 (dolgusuz batch'te dikkat kipi):** denetçinin vekil tokenizer'la yaptığı benzetime göre 367 batch'in
      yalnız biri dolgusuz (5 metin). Önceden indirilmiş `modeling_qwen.py`'ye göre SDPA forward argümanını kullanır,
      yani birincil ayar çift yönlü kalır. Yine de gömme işine bir ön denetim eklendi: dosyadaki satırları kaydeder;
      bir metni tek başına, dolgulu batch'te ve nedensel olarak gömer. Geçmezse dikkat açık kipe alınır, yine
      geçmezse iş durur.
    - **S1 (EmbedLLM hızı):** denetçinin kesin eşdeğer değerlendiricisi ve eğitim yükleyicisi (`embedllm_fast.py`)
      `run_mf`'e alındı. Değerlendirici fonksiyonel forward kullanır ve seçimleri kendisi döndürür (forward hook
      gerekmez). Tek GEMM'e toplanmış sürüm bit düzeyinde aynı olmadığı için alınmadı.
    - **S3:** pid'i çalışmayan bayat kilit artık silinir; pid'siz kilit elle silinir.
    - **S4:** `run_e08.py`, `embedllm_fast.py`, `bench_costs.py` yapılandırma özetine girdi.
    - **S5:** yönlendiriciler için de X − Best Single.
    - **S6:** `mf.py`'nin betik olarak çalıştırılması = `run_mf`, test edildi.
    - **Küçük bulgular:** `fair`/`controls` birincil olmayan gömmeyi reddeder; `meta.json` SHA-256 denetimi;
      tiktoken dosyası çevrimdışı önbellekte.
    - **Süre dağılımı düzeltmesi:** adım 13'te süre "resmî değerlendiricinin sorgu başına döngüsünden" diye
      açıklanmıştı. Denetçinin profiline göre ≈ %18–20'si eğitim DataLoader'ının örnek başına toplama işidir.
16. Öğrenci seçenek A'yı onayladı: EmbedLLM ve GraphRouter Modal'da paralel; Avengers ve kontroller yerelde;
    bütün Modal işleri için 20 $ sınırı; dört kesinti. README'ye ön kayıt metni değiştirilmeden "Değişiklik 1"
    eklendi.
    - Yeni kod: `modal_runs.py` (Modal uygulaması), `modal_launch.py` (yerel başlatıcı: push, plan, bütçe korumalı
      launch, status, fetch), `e08_cloud.py` (kaynak arşivi, doğrulama, plan, maliyet), `e08_remote.py` (kapta bir
      çalıştırma), `e08_bench.py` (GPU ölçümü).
    - `run_e08.py` değişiklikleri: EmbedLLM ızgarası noktalara bölündü; belirlenimcilik denetimi aşaması eklendi;
      kesintiler ayarlarda.
    - Modal'a bu aşamada hiç çağrı yapılmadı ve hiç paket indirilmedi (kullanıcı mobil internette).
17. **Testler (geliştirme sırasında, kilitle):**
    - `test_e08_embedllm_fast.py` gerçek seed-42 satırlarında 3 testin hepsini geçti (212 sn): hızlı yol, resmî yolla
      her değerlendirici çağrısında (metrikler, doğruluk sözlüğü, CPU ve CUDA RNG) ve sonda (izleyici, en iyi ve son
      durumlar) bit düzeyinde aynı.
    - `mf.py`'nin `runpy` ile ayrı süreçte çalıştırılması, CPU'da resmî ve hızlı `run_mf` ile bit düzeyinde aynı.
    - **Tam boyutlu ölçüm (hızlı yol, rastgele gömmeler):** EmbedLLM d1024 3,15 sn/epoch (önce 11,1), d3584
      4,97 sn/epoch (önce 13,4), GraphRouter 0,34 sn/epoch.
    - Resmî test çalıştırması ve ölçüm, commit'ten sonra temiz ağaçtan yinelendi (adım 18).
18. **Resmî test ve ölçümler** (`cabfaa4`, temiz ağaç, 28 Kasım; loglar `logs/phase0b/`):
    - On test dosyasında 83 testin hepsi geçti: alignment 11, leakage 6, fair_selection 6, graphrouter_equiv 7,
      avengers_equiv 6, embedllm 5, scoring 10, orchestration 13, cloud 16, embedllm_fast 3.
    - CUDA hızlı yol testi (kilitle, 188 sn) bit düzeyinde aynı.
    - Testlerden sonra ağaç ve alt modül temiz.
    - **Yerel duman testi** (GPU, kilitle, 70 sn): bütün aşamalar tamamlandı; seed 42 tekrarları bit düzeyinde aynı;
      sayılar 25 Kasım'daki duman testininkilerle aynı (ör. EmbedLLM d1024 tepe 0,6000, GraphRouter 0,6889), yani
      hızlı yol sonucu değiştirmedi (`results/smoke_report_local_phase0b.json`).
    - **Tam boyutlu ölçüm** (`results/probe_timing_phase0b.json`): EmbedLLM d1024 3,90 sn/epoch, d3584 4,25 sn/epoch,
      GraphRouter 0,35 sn/epoch, Avengers replikasyonu 19 sn. Geliştirme ölçümüyle (3,15 / 4,97 / 0,34) birlikte
      dizüstündeki değişkenlik ≈ %20.
    - **Modal tarafında bulunan eksik:** uzaktaki `load_env` metin dosyasını (`inputs/e08_texts.jsonl.xz`) da ister;
      bu dosya push'a girmiyordu. Dosya gömme işi için zaten `e08-io`'da olduğundan `modal_runs.prepare` artık onu
      oradan kopyalar ve commit'in `texts_manifest.json`'ıyla denetler. Yerel uzaktaki-işçi testi bunu
      yakalayamamıştı (rastgele gömmeler metin dosyası kullanmaz). Düzeltme ayrı commit'te; Modal dosya testleri
      yeniden geçti (`test_e08_cloud_modalfiles_after_fix.log`).
    - `modal_launch.py push --dry-run`: 136 dosya, arşiv 333.088 bayt; ilk push'ta özel girdilerle birlikte en çok
      4,96 MB.
    - Modal'a çağrı yapılmadı.

## 4 Aralık 2026 · Modal ölçümü ve Değişiklik 2 (gerçek çalıştırmadan önce)

19. Wifi geri geldi. `modal_runs.py` deploy edildi (`e08-runs`, `ap-LAg60NGLSBSdHJmJlxUpuJ`; imajda `pip check`
    temiz, torch 2.14.0+cu130, CUDA 13.0). `modal_launch.py push` `ec961ac`'i gönderdi: 138 dosya, 333.644 baytlık arşiv
    ve özel girdiler (toplam 4,96 MB).
20. **Ölçüm** (`ap-EUgSyG6Th9dvQlvAyh4kgC`, rastgele gömmeler, seed 42 tam boyut, deterministik kip; bütün süreçler 0
    ile bitti; cu130 sürümü Modal'ın sürücüsüyle (620.70) çalıştı). Saniye/epoch:

    | GPU | GraphRouter | EmbedLLM, tek süreç | EmbedLLM, kapta iki süreç |
    |---|---:|---:|---:|
    | L4 | 0,41 | 4,22 | 4,16 |
    | L40S | 0,23 | 1,86 | 2,27 |

    - Çalıştırma başına maliyete göre iki yönlendirici için de L4 seçildi: GraphRouter ≈ 1,08 $ (L40S ≈ 1,32 $),
      EmbedLLM ≈ 0,33 $ (L40S ≈ 0,37 $).
    - Ölçümün maliyeti 0,40 $ (`modal billing report`); E08'in toplam Modal harcaması 0,45 $.
    - Sonuçlar `results/modal_benchmark.json`'da (commit `3955c01`).
21. `plan --phase 0` iki fazın çalıştırmalarını 19,84 $ tahmin etti (çalıştırma başına %15 pay dahil; L40S'le
    24,12 $). Harcanan, uzak S1 testi ve gömmelerle öngörülen toplam ≈ 21,4 $ ve 20 $'lık sınırı aşıyordu. Kurala göre
    başlatılmadan durdu ve koordinatöre seçenekler bildirildi: (A) GraphRouter yerelde, (B) GraphRouter yarı yerelde,
    (C) kısaltma, (D) sınırı yükseltmek.
22. **Öğrenci D'yi onayladı (4 Aralık 2026):** sınır 24 $; aylık ücretsiz kredi kullanılabilir; donanım L4. README'ye
    "Değişiklik 2" eklendi; başlatıcının sınır sabiti 24 $ oldu. Başka hiçbir şey değişmedi.

## 4 Aralık 2026 · S1 testi, gömmeler, Avengers kapısı ve faz 1'in başlatılması

23. **Uzak S1 testi** (`test_e08_embedllm_fast.py`, NVIDIA L4):
    - İlk deneme yanlış kurulmuş bir commit sha'sıyla başlatıldı ve arşiv denetiminde hemen durdu (≈ 0,001 $;
      `logs/launch/tests_remote_L4_wrong_sha.log`).
    - Tam sha'yla (`$(git rev-parse HEAD)`) yinelenen test 3/3 geçti, bit düzeyinde aynı, 321 sn
      (`ap-Z42mcctMxlQkXV8STikqKI`, 0,10 $; `tests_remote_L4.log`).
24. **Gömmeler** (`e08-gte`, L40S, deploy + spawn; 15:21'de başlatıldı, bilgisayardan bağımsız):
    - **S2 dikkat ön denetimi:** model çift yönlü çalışıyor (tek başına ile dolgulu karşılaştırmasında kosinüs
      0,9992, nedensel kipe karşı 0,831). Zorlama gerekmedi.
    - **Birincil:** 12.676 metin, 5.244.652 token, 487 sn; dosya SHA-256 `df0d751d…`; normlar 0,9972–1,0028.
    - **500 metinlik duyarlılık** (birincile göre en küçük kosinüs):

      | Ayar | En küçük kosinüs |
      |---|---:|
      | Karışık sıra | 0,9973 |
      | fp32 | 0,998 |
      | Ham metin, elle yol | 0,985 (ortalama 0,999) |
      | Nedensel | 0,43 |

25. **Gömmelerin alınması** (19:42):
    - İndirildi, SHA-256'lar doğrulandı ve `embed-import` geçti (birincil ve sens500).
    - 50 metinlik duman testi satırları birincille uyuşuyor (en küçük kosinüs 0,9983).
    - Manifestler `136d2d8`'de commit'lendi ve push edildi. Bu commit birime de gönderildi (`push3.log`: 143 dosya,
      345.412 bayt, yeni özel dosya yok).
    - `e08-gte` durduruldu. Gömmelerin maliyeti 0,77 $.
26. **Avengers kapısı** (yerel CPU, 19:46):
    - Kodun ölçüsüyle seed başına Dataset-Avg: 70,92, 71,44, 72,69, 72,36 ve 72,84. Ortalama 72,05; Table 11 71,94;
      fark +0,11 → **"yeniden üretildi"**. Kayıt düzeyinde de 72,05.
    - Nedensel varyant tetiklenmedi.
    - Seed 42 tekrarı aynı yönlendirmeleri ve aynı Dataset-Avg'yi verdi.
    - **Not:** iki çalıştırmanın k-means merkezleri bit düzeyinde aynı değil. Bunun nedeni CPU'da OpenMP toplama
      sırasıdır; sonucu etkilemiyor (`summary.json` `repeat_noise_floor`).
27. **Adil Avengers ve kontroller** (yerel, 19:48–19:53):
    - Avengers ızgarası (seed 42 doğrulaması) k = 128, top_k = 3'ü seçti (76,30; ızgaranın kenarı).
    - gte-kNN k = 64'ü seçti (75,62; ızgaranın kenarı). gte-başlık 7 çalıştırmada eğitildi.
    - Sonuçlar `69f2fee`'de commit'lendi ve push edildi (`logs/local/`).
28. **Faz 1'in başlatılması** (19:53):
    - Komut: `launch --phase 1 --commit 136d2d8… --gpu-embedllm L4 --gpu-graphrouter L4 --spent 1.71 --yes`.
    - **Harcanan:** `modal billing report --start` o günü içermediği için harcanan elle verildi: 1,71 $ (Kasım
      0,05 $ ve Aralık'ta o ana kadar ölçülen 1,66 $).
    - **Koruma:** kalan 22,29 $; tahmin 19,84 $ × 1,10 = 21,83 $; kabul edildi.
    - Uygulama `ap-LAg60NGLSBSdHJmJlxUpuJ`, etiket `real_136d2d8`, 18 çağrı. 17'si çalıştırma kabı, biri faz 2
      izleyicisi (`logs/launch/launch_phase1.log`, `launch_real_136d2d8_phase1.json`).
    - Başlatıcı çıktıktan sonra yerelde Python süreci yoktu. `modal container list` 11 canlı kap gösterdi
      (`containers_after_launch.json`); kalanlar sırada bekledi.
    - Öğrenciye bilgisayarın kapatılabileceği bildirildi.

## 5 Aralık 2026 · Sonuçların alınması, değerlendirme ve kapanış

29. **Çalıştırmaların bitişi:** koordinatörün 15:53 okumasına göre hiç kap çalışmıyordu; Aralık ölçülen harcaması
    18,47 $'dı.
30. **`status` "0 finished specs" yazdı.** Neden: Modal birim yollarını baştaki "/" olmadan veriyor
    (`out/<tag>/...`), kod ise `/out/<tag>/` arıyordu.
    - **Düzeltme** `modal_launch.py`'de:
      - `relative()` iki biçimi de kabul eder;
      - `fetch` önce dosya sayısını ve boyutu yazar;
      - `--dry-run` seçeneği eklendi;
      - `--max-mb` (varsayılan 20) daha büyük bir indirmeyi reddeder (mobil internet).
    - **Testler:** `test_e08_cloud.py` 17/17 geçti; yeni test yolları ve seçimi kapsıyor.
    - Düzeltmeden sonra `status` 26 bitmiş çalıştırma gösterdi.
31. **İndirme boyutu:**
    - `fetch --dry-run` 100 dosya ve 70,97 MB gösterdi. Bunun 67 MB'ı on GraphRouter logudur: her biri 6,73 MB,
      çünkü iki PyTorch uyarısı her epoch'ta yineleniyor.
    - Yeni `modal_logs.py` (`e08-logs`, `ap-3ahCIwrKw5Ty3s3T6kO0BX`, yalnız CPU, < 0,001 $) bu logları birimde xz'le
      sıkıştırdı: her biri ≈ 2,4 KB.
    - `fetch` sıkıştırılmış kopyaları ham logların yerine aldı: 100 dosya, 3,65 MB. `.pth` durumları indirilmedi.
    - Açılan on logun boyutu ve SHA-256'sı buluttaki değerlerle aynı (`logs/eval/modal_logs_compress.log`).
    - Düzeltme ve `modal_logs.py` `36ea5a5`'te commit'lendi.
32. **Denetim:**
    - 26 çalıştırmanın hepsinin durum kaydı `ok`, hepsi NVIDIA L4'te ve commit `136d2d8`'le çalıştı.
    - Her logda tek başlık ve "exit code 0" var; yeniden deneme yok.
    - **Faz 2:** izleyici dört ızgara noktası bitince (17:43 UTC) seçimi yaptı: d3584, lr 1e-3, doğrulama
      Dataset-Avg 75,43. Beş adil EmbedLLM çalıştırmasını üç kapta başlattı (`results/phase2_calls.json`). Seed 42
      adil çalıştırması ızgaranın seed 42 eğitimini kullandı (17 sn).
    - **Belirlenimcilik:** EmbedLLM ve GraphRouter, 300 epoch × 2, bit düzeyinde aynı.
    - Bütün çalıştırmalar 4 Aralık 19:53–22:22 arasında koştu.
33. **Değerlendirme:**
    - İlk deneme, izlenen dosyalarda commit'lenmemiş değişiklik olduğu için reddedildi (`begin_stage`'in temiz ağaç
      kuralı). Düzeltme commit'lendikten sonra `run_e08.py --stage eval` temiz ağaçta (`36ea5a5`) çalıştı
      (`logs/eval/eval.log`).
    - `modal app stop e08-runs --yes`: uygulama durdu (0 görev).
34. **Sonuçlar** (README "Sonuçlar (5 Aralık 2026)"):
    - **Replikasyon:** üçü de yeniden üretildi (Avengers +0,11, EmbedLLM +0,59, GraphRouter +0,61).
    - **Birincil kıyaslar** (Dataset-Avg):

      | Kıyas | Fark (puan) | 0'ı dışlayan bölme | Kurala göre ifade |
      |---|---:|---:|---|
      | E07-A − Avengers | +0,66 | 1/5 | "aynı düzeyde / fark gösterilemedi" |
      | E07-A − EmbedLLM | +0,55 | 0/5 | "aynı düzeyde / fark gösterilemedi" |
      | E07-A − GraphRouter | +2,70 | 4/5 | "E07-A daha iyi (Dataset-Avg'de sağlam)" |

    - **Test tepesi:** GraphRouter'ın tepesi adil kolundan sağlam biçimde iyi (+1,19). EmbedLLM'in tepe ile son epoch
      arasındaki farkı (+3,02) gürültülü değerlendiriciden geliyor (gürültüsüz son epoch 72,17).
    - **E07-A − gte-başlık:** Dataset-Avg'de +1,57 (2/5, sağlam değil), Sample-Avg'de +1,46 (3/5, sağlam).
35. **Maliyet** (`logs/eval/billing_*_final.json`, hesaplama):

    | Kalem | $ |
    |---|---:|
    | Duman testi | 0,05 |
    | Ölçüm | 0,39 |
    | S1 testi | 0,10 |
    | Gömmeler | 0,77 |
    | Çalıştırmalar | 16,78 |
    | Log sıkıştırma | < 0,01 |
    | **Toplam** | **18,08** |

    Sınır 24 $. Çalıştırmalar için tahmin 19,84 $'dı (paylı).
36. **Birimler:**
    - `e08-runs`, `e08-io` ve `e08-hf` (gte modeli, 30,5 GB) henüz silinmedi.
    - `e08-hf`, koordinatörün onayından sonra silinecek.
