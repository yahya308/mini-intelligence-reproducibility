# E07 çalışma günlüğü

Zamanlar UTC+3'tür.

## 19–20 Kasım 2026 · Fizibilite pilotu (keşif amaçlı, commit'lenmedi)

1. Kullanıcı E06'dan sonra iki şey istedi: E06-B'nin tek rank-8 matrisi yerine gerçek, derin bir fine-tuning ve
   423 tokendan uzun girdi. Önce bunların bu donanımda (RTX 4070 Laptop, 8 GB VRAM, 16 GB RAM) mümkün olup
   olmadığı ölçüldü. Betikler repo dışında, `%TEMP%\e07_pilot\` klasöründe, commit'lenmemiş kodla çalıştı
   (19 Kasım 22:20–23:49). Betikler `pilot/`, ölçümler `results/pilot/` klasörüne kopyalandı.
2. Ölçülenler:
   - Uzunluklar: 11.481 bench sorgusunun %34,9'u 423 tokendan uzun; en uzun sorgu 2.600 token; ARC'de en uzun 235.
   - Kodlayıcı: 512 sınırı yok (`agent.model.encoder` doğrudan); 8.200 token çalıştı; flash-attention çekirdeği yok,
     mem-efficient SDPA çalışıyor; tam ve 423 görünümünün CLS kosinüsü en uzun 64 sorguda ortalama 0,966.
   - Bellek ve hız: LoRA r16 (28 katman), fp32 temel, dinamik GC, ≤ 2.048 tokenlık mikro-batch: 423 görünümünde
     31 sorgu/sn eğitim, 66 sorgu/sn değerlendirme; tam görünümde 18 ve 36; en yüksek bellek ≈ 4,8 GiB.
   - Reddedilenler: tam fine-tuning (fp32 ana ağırlık + AdamW) 8 GB'a sığmadı; bf16 saklanan temel ağırlıklar
     CLS'yi E06'nın bütün etkisi kadar değiştirdi; saf bf16 tam fine-tuning güncellemelerin çoğunu kaybetti.
   - Deterministik mod geri yayılımda çalıştı.

## 20 Kasım 2026 · Protokol kararları

3. 2 × 2 tasarım belirlendi: {dondurulmuş, derin} × {423, tam görünüm}; kollar F423, Ffull, D423, Dfull. F423,
   E06-A'nın yeniden çalıştırılmasıdır ve bit düzeyinde aynı olması beklenir. Derin kol: 28 katmanda rank 16 LoRA;
   lr, seed 42'nin iç doğrulamasında üç değer arasından seçilir (aşama 0, test satırlarına dokunmadan).
   Önceden belirlenen kıyaslar C1–C5, "en az 3/5 bölmede aynı yönde" karar kuralı ve yayın adayı kuralı
   README'de.
4. Kapsam eklendi (koordinatör, aynı gün): kullanıcı tam fine-tuning'i de (bulut GPU'sunda) denemek istiyor. LoRA
   tarifi değişmeden kod iki varyantı destekleyecek (`--deep lora|full`), `--amp bf16|fp16` seçeneği, bir 2 × 2'de
   GPU ve hassasiyet karışımının reddi, `data/` olmadan çalışmak için girdi dosyası (`export_inputs.py`),
   `requirements-cloud.txt`, `CLOUD.md`. Donanım ve derin kol kararı README'de açık bir kutu olarak bırakıldı.

## 20 Kasım 2026 · Uygulama

5. `main` (`1645ded`) üzerinden `experiment/e07-deep-finetune-long-context` dalı açıldı.
6. E06 modülleri değiştirilmeden içe aktarıldı (`data`, `encoder`, `model`, `train`, `evaluate`, `provenance`).
   İki ad sorunu bulundu ve çözüldü:
   - `external/LLMRouterBench` içinde `evaluation` adlı bir paket var ve `sys.path`'te E07'den önce geliyor;
     değerlendirme modülü bu yüzden `scoring.py` adını aldı.
   - E06 `extract.py` içe aktarılınca E05 klasörünü `sys.path`'in başına koyuyor; sonraki `import evaluate`
     E05'in dosyasını yüklerdi. `FP32MLP` sınıfı bu yüzden `frozen_arms.py`'ye aynen kopyalandı.
7. Aynılık ön kontrolü (geçici betik, repo dışında): E06'nın kendi kodu, E06'nın çıkarım batch'lerinden yedisinde
   (en kısa, orta ve en uzun) E06'nın önbelleğiyle bit düzeyinde aynı özellikleri verdi; hem düz modda hem
   `CUBLAS_WORKSPACE_CONFIG=:4096:8` + deterministik modda. Bu yüzden `frozen` aşaması çıkarımı ve başlık
   eğitimini deterministik ayarlarla tek süreçte yapar.
8. Laya'nın `model.safetensors` dosyasındaki tensörlerin fp16 olduğu görüldü (laya.load fp32'ye çevirir). Tam
   fine-tuning'de her çalıştırma ağırlıkları bu dosyadan aynı biçimde geri yükler; GPU testi bunun bit düzeyinde
   laya.load'un verdiği ağırlıklarla aynı olduğunu denetler.
9. Testler yazıldı ve geliştirme sırasında çalıştırıldı (hepsi geçti): GPU'da gerçek kodlayıcıyla B = 0 aynılığı,
   checkpoint gidiş-dönüşü, ağırlık geri yükleme, GC açık/kapalı ve mikro-batch birikimi; CPU'da batch'leme,
   erken durdurma, görünümler (12.653 kaydın token özeti E06'yla aynı), aşama 0'ın test satırı izolasyonu,
   değerlendirme yardımcıları, girdi dosyası ve E06 çıktılarıyla değerlendirme bütünleşmesi (E06'nın yayımlanan
   ortalamaları tam olarak çıktı). E06'nın kendi 5 + 5 testi de yeniden geçti.
10. Geliştirme duman testleri (repo dışında, commit'lenmemiş kodla; resmî loglar commit'ten sonra alınacak):
    - LoRA, bf16: dört kol, küçük aşama 0 ve değerlendirme 73 sn'de bitti. E06'nın dört çıkarım batch'i E07
      koduyla bit düzeyinde aynı çıktı. Seçilen lr'nin aşama 0 çalıştırması D423-42 olarak yeniden kullanıldı
      (doğrulama logit farkı 0).
    - Tam fine-tuning, bf16, kısa sorgular (≤ 256 token), 512 tokenlık mikro-batch, GC hep açık: 6,76 GiB bellek
      sınırıyla ilk AdamW adımında bellek hatası (PyTorch'un ayırdığı 6,14 GiB). Sınır kaldırılınca
      (`--vram-cap none`) tamamlandı: en yüksek ayrılan bellek 6,66 GiB; yeniden eğitilen D423-42 aşama 0'ın
      doğrulama BCE'sini tam olarak tekrarladı (deterministik).
    - LoRA, fp16 (GradScaler): tamamlandı, atlanan adım yok.

## 20 Kasım 2026 · Commit, girdi dosyası, testler ve duman testleri

11. Kod ve testler `7da30d7`'de (02:12), README'deki önceden kayıt, bu günlük, `CLOUD.md`, pilot betikleri ve
    ölçümleri `30aaf59`'da (02:13) commit'lendi. Kod commit'i yapılırken çalışma ağacındaki dosyaların bir kısmının
    LF, bir kısmının CRLF olduğu görüldü (`core.autocrlf=true`). Kaynak özetleri yapılandırma özetine girdiği için
    Git satır sonlarını yeniden yazarsa bitmiş çalıştırmalar ve aşama 0'ın yeniden kullanımı boşa çıkabilirdi;
    özetler CRLF → LF normalleştirilerek alınacak biçimde düzeltildi (aynı commit'e eklendi; o ana kadar hiçbir
    şey çalıştırılmamıştı).
12. Girdi dosyası temiz ağaçtan (`30aaf59`, 02:13) üretildi: `inputs/e07_inputs.json.xz`, 1.935.540 bayt
    (sıkıştırılmamış JSON 21.911.209 bayt), SHA-256 `b1468933…`. Kayıt: `results/inputs_manifest.json`.
13. Testler aynı commit'ten çalıştırıldı (loglar `logs/`): E07'nin 7 test dosyasında 38 testin hepsi geçti;
    `test_e07_views`, `test_e07_model` ve `test_e07_inputs` girdi dosyasıyla (`E07_INPUTS`) yeniden çalıştırıldı,
    13 testin hepsi geçti; E06'nın `test_training.py` ve `test_evaluation.py` testleri (5 + 5) yeniden geçti.
    E06 dosyalarının hiçbiri değişmedi.
14. Duman testleri aynı commit'ten, çıktıları repo dışındaki geçici klasörlere yazılarak çalıştırıldı (loglar
    `logs/smoke*.log`; her logun sonunda `smoke_report.json` vardır). Seed 42'den 96 / 32 / 32 sorgu; bu alt
    kümede uzun sorgular bilerek çoktur (160 sorgunun 57'si 423, 14'ü 2.046 tokendan uzun), bu yüzden hızlar
    tam veriyi temsil etmez.

    | Koşu | Sonuç | Süre | En yüksek ayrılan bellek | Eğitim hızı (sorgu/sn) |
    |---|---|---:|---:|---:|
    | `smoke.log`: LoRA, bf16, bench | tamam; E06'nın 4 çıkarım batch'i bit düzeyinde aynı; D423-42 aşama 0'dan yeniden kullanıldı (logit farkı 0) | 72 sn | dondurulmuş 2,89 GiB, derin 5,16 GiB (ayrılan+önbellek en çok 6,69 GiB) | D423 24,8; Dfull 10,2 |
    | `smoke_full_capped.log`: tam fine-tuning, bf16, ≤ 256 tokenlık sorgular, 512 tokenlık mikro-batch, GC hep açık, 6,76 GiB sınırı | ilk AdamW adımında bellek hatası (PyTorch'un ayırdığı 6,14 GiB + 453 MiB parçalanma) | — | — | — |
    | `smoke_full.log`: aynı ayarlar, sınır yok (`--vram-cap none`), girdi dosyasıyla | tamam; yeniden eğitilen D423-42 aşama 0'ın doğrulama BCE'sini tam tekrarladı | 79 sn | 6,66 GiB (ayrılan+önbellek 7,26 GiB: fiziksel boş belleği aşar, paylaşılan belleğe taşma olası) | 8–11 (temsil edici değil) |
    | `smoke_fp16.log`: LoRA, fp16 (GradScaler), bench | tamam; atlanan adım yok | 73 sn | 5,16 GiB | D423 25,0; Dfull 9,8 |

    Sonuç: LoRA yolu (iki hassasiyetle) ve tam fine-tuning yolu uçtan uca çalışıyor. Tam fine-tuning bu 8 GB GPU'da
    bellek sınırı içinde çalışmaz; bulut GPU'su gerekir. F423'ün E06-A ile aynılığı duman testinde ölçülemez
    (alt kümede eğitim kümesi farklıdır); tam çalıştırmada `frozen` aşaması ve değerlendirme denetler.

## 20 Kasım 2026 · Bağımsız denetim ve düzeltmeler (gerçek çalıştırmadan önce)

15. Bağımsız bir denetçi `8451555`'i inceledi; çekirdek matematikte hata bulmadı, bulut çalıştırmasından önce
    düzeltilecek noktalar bildirdi. Koordinatör bulut kararını da iletti: Modal (Linux, A100 sınıfı GPU, bf16,
    `--deep full`); Kaggle/T4 planlanmıyor. Karar kutusu README'de açık kalır; koordinatör Modal ölçümünden sonra
    dolduracak.
16. **Girdi dosyası Git geçmişinden çıkarıldı (gizlilik).** `inputs/e07_inputs.json.xz` GPQA prompt metinleri
    içerdiği için hiçbir commit'te bulunmamalıydı. Dal henüz push'lanmamıştı; yerelde `git reset --soft 30aaf59`
    yapıldı, dosya izlemeden çıkarıldı, `inputs/` `.gitignore`'a eklendi (`71c702e`) ve önceki manifest, loglar ve
    günlük adımları 11–14 dosya olmadan yeniden commit'lendi (`b01f246`). Eski `e1c35ca` ve `8451555` artık hiçbir
    daldan erişilemez; `git log --all -- .../inputs` boş döner. (Adım 11–14'teki commit numaraları `e1c35ca` ve
    `8451555` bu yüzden geçmişte yoktur; içerikleri `b01f246`'dadır.)
17. Düzeltmeler `a94d6b9`'da (kod ve testler) ve `e888310`'da (README, CLOUD.md) commit'lendi:
    - Bir modeli, seçimini, kaydını ya da tahminini etkileyen bütün kod `recipe.py`'ye taşındı ve kaynak özetine
      eklendi; `run.py` yalnız düzenleme yapar.
    - Derin aşamalar, seçilen lr için D423-42'nin eğitim özetini yeniden hesaplar ve `lr_selection.json` ile
      uyuşmazsa çalışmaz.
    - `--stage logs` logları `logs/run_<GPU adı>/` altına atomik kopyalar, Git'in izlediği dosyanın üzerine yazmaz.
    - Tam fine-tuning checkpoint'i fp32 safetensors'tur; her derin checkpoint yeniden yüklenip doğrulama
      logit'leriyle denetlenir.
    - bf16 yalnız hesaplama yeteneği ≥ 8.0 olan GPU'larda kabul edilir.
    - Sonlu olmayan eğitim kaybı her hassasiyette durdurur; fp16'da GradScaler bir epoch'un adımlarının %1'inden
      fazlasını ya da üst üste 20'den fazlasını atlarsa durur.
    - Aşama 0 yeniden kullanımı yalnız LoRA `.pt` checkpoint'iyle; `--gc-tokens` aşamalar arasında zorunlu olarak
      aynı; `run_info`'ya SDPA arka ucu, `torch.version.cuda` ve cuDNN sürümü yazılır; tam fine-tuning'de yeniden
      eğitilen D423-42 aşama 0 ikiziyle karşılaştırılır; `tables.md` atomik yazılır; kullanılmayan `LR_GRID`
      kaldırıldı.
    - Girdi dosyası yeniden üretilebilir: zaman damgası ve Git durumu yalnız manifestte; JSON sıralı anahtarlarla,
      sabit ayırıcılarla, sabit xz ön ayarıyla yazılır; manifest sıkıştırılmamış JSON'un SHA-256'sını da kaydeder.
18. Girdi dosyası temiz `e888310`'dan yeniden üretildi (Git'te değil): 1.937.924 bayt, xz SHA-256
    `b10639fae6c7cb0ff30ead3f03323a67dfccd5d87de8d350ac5073983e3d4ce5`; sıkıştırılmamış JSON 21.910.957 bayt,
    SHA-256 `724f578edb64b3b9d61447b287595ba7584b4b916ea8dd624b867c6c1e7f34e0` (karşılaştırma ölçütü). Manifest
    `0fe3bc6`'da commit'lendi. Testteki iki ardışık dışa aktarma bayt bayt aynı çıktı.
19. Doğrulama `0fe3bc6`'dan (temiz ağaç) yapıldı; loglar `logs/verify_0fe3bc6/` klasöründe (yeni `--stage logs`
    ile kopyalandı):
    - E07'nin 8 test dosyasında 48 testin hepsi geçti, atlanan yok; `test_e07_views`, `test_e07_model` ve
      `test_e07_inputs` girdi dosyasıyla 13/13; E06'nın 5 + 5 testi geçti.
    - Duman testleri: LoRA bf16 74 sn ve fp16 75 sn tamamlandı; sonuçlar düzeltmelerden önceki duman testleriyle
      aynı (ör. aşama 0 doğrulama BCE'leri 0,65902 / 0,65871 / 0,65853); LoRA checkpoint'lerinin yeniden yükleme
      farkı 0; `lr_selection` denetimi geçti.
    - Tam fine-tuning duman testi (girdi dosyasıyla, `--vram-cap none`, `--save-checkpoint-for 42`): 75 sn
      tamamlandı; fp32 checkpoint 1.579.690.080 bayt, yeniden yükleme farkı 0; yeniden eğitilen D423-42 aşama 0
      ikiziyle tam aynı (doğrulama BCE farkı 0, en büyük olasılık farkı 0).
    - SDPA sondası bu GPU'da her durumda `EFFICIENT_ATTENTION` seçti.
    Hiçbir gerçek çalıştırma (aşama 0, kollar, değerlendirme) başlatılmadı; hiçbir şey push'lanmadı.

## 20 Kasım 2026 · Bulut kurulumu (Modal) ve ölçüm

20. **Modal başlatıcısı ve bulut ölçümü.** Başlatıcı denetim sürerken repo dışında yazıldı ve `8451555` ile denendi;
    sonra `cloud/` klasörüne taşındı (loglar `logs/cloud_setup/`, ölçümler `results/cloud_bench/`).
    - **Kaynak aktarımı:** commit nesnesi, 46 ağaç nesnesi ve gerekli ~40 dosya bir Git paketi olarak özel
      `e07-src` Volume'una yüklendi (5,2 MB). Konteyner sığ ve seyrek bir checkout kurar: `HEAD` gerçek commit,
      `git status` temiz. `run.py`'nin temiz ağaç denetimi (`begin_stage(require_clean=True)`) bulutta geçti:
      commit `8451555`, `dirty=false`. Gereken dosyalar `cloud/trace_deps.py` ile izlendi.
    - **İmaj:** Debian slim, Python 3.12.16 (yerelde 3.12.10), torch 2.14.0+cu130 (CUDA 13.0, cuDNN 9.24); Modal
      sürücüsü 610.57.04 / CUDA 13.3, yedek derleme gerekmedi. Diğer paketler yerel `pip freeze` ile sabitlendi,
      `pip check` temiz. Laya `e333cb7c` `e07-hf` Volume'unda (ağırlık SHA-256'sı denetlendi).
    - **Duman testi, NVIDIA A100-SXM4-40GB, `8451555`** (denetim düzeltmelerinden önceki kod; o commit'te girdi
      dosyası henüz Git'teydi ve paketle yalnız özel Volume'a gitti): tamamlandı, 49 sn. 160 sorgunun 57'si 423,
      14'ü 2.046 tokendan uzun; seçilen lr 2e-5; yeniden eğitilen D423-42 aşama 0 ikizinin doğrulama BCE'sini tam
      tekrarladı (0,65539); derin kollarda en yüksek ayrılan bellek 9,04 GiB; çıktılar Volume'dan indirildi
      (`logs/cloud_setup/smoke_a100.log`).
    - **Hız ölçümü** L40S, A100-40GB, H100 ve L4'te (README, "Bulut ölçümü"): bütün plan için en ucuz GPU L40S
      (5,2–8,3 $, iki GPU paralel 1,6–2,6 sa). Ölçüm düzeltmelerden önceki koda aittir; düzeltmeler eğitim
      döngüsünü değiştirmedi.
    - **Ayrık mod denemesi:** `plan` düzenleyicisiyle bir L4 duman testi başlatıldı ve GPU konteyneri çalışırken
      yerel istemci öldürüldü; test bulutta bitti (çıkış 0), uygulama kendiliğinden durdu
      (`logs/cloud_setup/detach_test.log`).
    - **Harcama:** 1,06 $ (H100 0,39; A100 0,26; L40S 0,21; L4 0,12; CPU 0,05; bellek 0,03), Modal aylık ücretsiz
      kredisinden; harcama sınırı 0 $.
    - Denetimden sonra başlatıcı yeni düzene uyarlandı: girdi dosyası Git'te olmadığı için yerel dosya commit'teki
      `results/inputs_manifest.json` ile (JSON ve xz SHA-256) denetlenip özel Volume'a ayrıca yüklenir ve
      konteynerde yeniden denetlenir; `recipe.py` gerekli dosyalara eklendi; `smoke_report.json` artık Git
      commit'ini ve ağacın durumunu da kaydeder. Hiçbir gerçek çalıştırma başlatılmadı.
21. **Karar commit'i ve L40S duman testleri.**
    - Başlatıcı `cloud/` klasörüne taşındı, bulut akışı `CLOUD.md`'de belgelendi: `1ea1c81`.
    - **Karar commit'i: `fe76c2e`** (`fe76c2e218c600b895e3a518aa6b42c3762e3470`). README'deki karar kutusu herhangi
      bir gerçek çalıştırmadan önce dolduruldu: tam fine-tuning, Modal'da NVIDIA L40S, bf16, girdi dosyası,
      `--gc-tokens 2048`, `--vram-cap auto`, `--save-checkpoint-for arcc`, aşama düzeni ve bütçe. Commit sonradan
      değiştirilmedi.
    - `fe76c2e` `cloud/push_source.py` ile yüklendi (56 KB yeni Git nesnesi + özel girdi dosyası, 1,9 MB). CPU ön
      kontrolü (`::preflight`) geçti: checkout'un `HEAD`'i `fe76c2e`, `dirty=false`; girdi dosyasının JSON ve xz
      SHA-256'ları manifestle aynı; sürüm uyuşmazlığı yok.
    - **L40S duman testi, `fe76c2e`** (`--deep full --amp bf16 --gc-tokens 2048 --vram-cap auto
      --save-checkpoint-for 42`): geçti, 59 sn (fonksiyonun toplamı 79 sn).
      - Aygıt adı `NVIDIA L40S`; hesaplama yeteneği 8.9, doğal bf16; sürücü 610.57.04.
      - `smoke_report.json`'daki Git kaydı: commit `fe76c2e`, `dirty=false`.
      - D423-42 ve Dfull-42'nin fp32 checkpoint'leri (1.579.690.080 ve 1.579.690.072 bayt) yeniden yüklendi;
        doğrulama logit farkı 0.
      - Yeniden eğitilen D423-42 aşama 0 ikiziyle tam aynı; `lr_selection` denetimi geçti; seçilen lr 2e-5.
      - Derin kollarda en yüksek ayrılan bellek 9,04 GiB.
      - SDPA sondası: maskeli girdide `EFFICIENT_ATTENTION`, maskesiz girdide `FLASH_ATTENTION`.
    - **Bulgu ve düzeltme (`9f5f456`).** Seyrek checkout `.gitignore` dosyalarını içermediği için girdi dosyası
      Git kaydında `untracked` altında göründü (`dirty` yine false'tu). `cloud/e07_paths.txt`'e repo kökünün ve
      E07'nin `.gitignore` dosyaları eklendi (`trace_deps.py --write`). Eğitim, seçim ya da tahmin kodu
      değişmedi.
    - **L40S duman testi, `9f5f456`:** geçti, 56 sn.
      - Git kaydı: commit `9f5f456`, `dirty=false`, `untracked` boş.
      - Bütün sayılar `fe76c2e`'deki testle aynı: doğrulama BCE'leri 0,65498 ve 0,66057, aynı doğruluklar,
        yeniden yükleme farkları 0.
      - Bu konakta sürücü 620.70.06'ydı; aygıt adı aynı.
    - Duman testlerinin checkpoint'leri Volume'dan silindi; küçük çıktılar Volume'da kalır. Loglar:
      `logs/cloud_setup/` (`push_*.log`, `preflight_fe76c2e.log`, `smoke_l40s_*.log` ve deneme kaydı
      `smoke_l40s_9f5f456_modal_record.log`).
    - Bulut kurulumu, ölçüm ve testler için toplam harcama: 1,15 $. Hiçbir gerçek çalıştırma başlatılmadı.

## 20 Kasım 2026 · E07-A ve E07-B (D423 + TF-IDF kNN karışımı)

Adımlar, gerçek çalıştırmanın günlük adımlarıyla karışmasın diye ayrı numaralandı (B1–B4).

B1. **Karar ve girdiler.** Kullanıcı 2 × 2'nin sonuçlarından sonra iki ad koydu: **E07-A := D423** (değişmez,
    yeniden eğitilmez) ve **E07-B := E07-A ile TF-IDF kNN'nin karışımı**; ikisi için de kapsamlı test istendi. E06
    dosyalarına ve E07'nin önceden kayıtlı metnine dokunulmadı.
    - Dört kolun yedi çalıştırmasının doğrulama + test olasılıkları Modal Volume `e07-runs`'tan
      (`/l40s_full_bf16_gc2048/.cache/runs/`) `%TEMP%\e07_cache_runs\` klasörüne indirildi. 28 dosyanın SHA-256'sı
      çalıştırma kayıtlarındaki `outputs.sha256` ile aynı.
    - Ön kayıttan önce yalnız bir şey daha bakıldı: D423 olasılıklarında en yüksek iki model arasında eşitlik
      (yedi çalıştırmanın doğrulama ve test satırlarında hiç yok; en küçük fark 5,7e-7). Bu, eşitlik kuralının
      w = 1'de E07'nin argmax'ını değiştirmeyeceğini gösterdi.
B2. **Ön kayıt: `27e7dd7`.** README'ye "E07-A ve E07-B (20 Kasım 2026, ön kayıt)" bölümü eklendi ve tek başına
    commit'lendi; hiçbir kNN tahmini ya da karışım sonucu hesaplanmadan önce. Birincil kural: komşular yalnız fit
    satırlarından, w ∈ {0,0 … 1,0} iç doğrulamada en yüksek yönlendirilmiş doğrulukla (eşitlikte büyük w),
    birincil kıyas B − A (ham, Sample-Avg).
B3. **Kod ve testler: `51068b8`** (gerçek değerlendirmeden önce).
    - `e07b_blend.py`: karışım, E05'in eşitlik kuralıyla yönlendirme, w seçimi (doğruluk ve BCE), E06'nın eşik
      kuralı, kNN. kNN tahminleri E05'in kendi fonksiyonlarıyla (`neighbor_scores`, `select_models`) hesaplanır;
      k, E05'in modül sabiti geçici olarak değiştirilerek verilir ve sonra geri konur. Komşu indisleri için E05
      aramasının bir aynası yazıldı; ayna tahminlerinin E05'inkilerle bit düzeyinde aynı olması şart koşulur,
      böylece sızıntı denetimi E05'in kullandığı komşulara uygulanır.
    - Uygulama ayrıntısı: E07'nin `ctx.labels`'ı float32'dir; E05 kNN'yi float64 sonuçlarla hesaplar. kNN'ye
      float64 sonuçlar verilir (0/1 değerler; dönüşüm kayıpsız), yoksa ağırlıklı toplamların aritmetiği ve
      eşitlikler değişebilirdi.
    - `run_e07b.py`: girdilerin kopyalanması ve denetimi, çalıştırma başına değerlendirme, özet ve tablolar; Git
      ağacında izlenen bir değişiklik varsa çalışmaz (E06 `provenance`). Referanslar (E06-A/B, E05, Best Single,
      Dfull) E07'nin değerlendirilmiş `comparison_scores.csv.gz`'sinden okunur; dosya `run_info_eval.json`'daki
      SHA-256 ile denetlenir.
    - `test_e07b.py`: 14 test (seçim ve eşitlik kuralı, BCE seçimi, E06 eşik kuralıyla aynılık, komşu sızıntısı ve
      E05 aynası, w = 1 / w = 0 özdeşlikleri, satır hizalama, uyum analizinin oyuncak örneği, sentetik veride uçtan
      uca bir çalıştırma). Hepsi geçti.
B4. **Değerlendirme** (`run_e07b.py`, commit `51068b8`, temiz ağaç; yalnız CPU, 485 sn; log `logs/e07b/run.log`).
    - **Girdiler:** 28 dosya `.cache/runs/<kol>/`'a kopyalandı ve kayıtlarla denetlendi
      (`results/e07b_inputs_manifest.json`). D423'ün yedi çalıştırmasında test olasılıkları `probs_D423.npz` ile
      bit düzeyinde aynı; doğrulama ve test satırları E06 `inner_partition` / `build_splits` ile ve kayıtlardaki
      indeks özetleriyle aynı.
    - **Sağlık denetimlerinin hepsi geçti:** w = 1 E07-A'yı satır satır üretti (Sample-Avg 70,78, Dataset-Avg
      72,40; `summary.json` ile fark 0); w = 0 E05 `select_models` ile aynı (iki havuzda); fit + doğrulama havuzlu
      kNN E05'in kayıtlı seçimlerini 17.247 sorgunun hepsinde aynen üretti (69,31 / 70,57); hiçbir komşu havuz
      dışında değil; ayna E05 ile aynı; D423'ün eşikleri ve `val_successes_by_threshold` değerleri doğrulamadan
      yeniden üretildi.
    - **Seçilen w (birincil):** 42: 0,3; 999: 0,7; 2024: 0,7; 2025: 0,3; 3407: 1,0; LCB: 0,5; ARC: 0,4. BCE
      varyantı her çalıştırmada 0,7–0,8 seçti.
    - **Sonuç (beş resmî bölme):** E07-A 70,78 ± 0,58 / 72,40 ± 1,06; kNN (fit havuzu) 69,09 / 70,25; E07-B
      70,74 ± 0,95 / 71,78 ± 1,44; E07-B eşikli 70,75 / 72,16. **B − A: Sample-Avg −0,04, Dataset-Avg −0,62; sağlam
      değil** (GA yalnız 2024'te sıfırın üstünde; Dataset-Avg'de 2025'te altında; 3407'de w = 1, fark 0).
    - **İkincil:** B − E05 kNN · baş +1,43 (sağlam, 4/5), B − E05 hibrit +1,01 (sağlam, 3/5), B − Best Single
      +4,02 (5/5), A − E06-B +0,68 (sağlam, 3/5; farklı donanım), B − E06-B +0,64 (2/5), A − E06-A +0,70 (1/5),
      B − Dfull +0,82 (2/5).
    - **Gözlemler (önceden kayıtlı değil; iddia değil):** doğrulama eğrileri düzdür (ör. 42'de w = 0,1…0,7 arası
      876–880 başarı), bu yüzden doğrulukla seçilen w gürültülüdür; 42 ve 2025'te seçilen 0,3 testte A'nın
      altında kaldı. BCE ile seçilen w (ikincil a) 71,18 / 72,68 verdi (B − A +0,41, sağlam değil). Test w eğrisinin
      en yükseği w = 0,8'de 71,20 (yalnız duyarlılık). B'nin Dataset-Avg kaybının −0,37 puanı aime'den (bölme
      başına 18 test sorgusu; bir sorgu 0,37 puan).
    - **Aktarım:** LCB'de B 33,18 (A 27,87; +5,31 [+3,98; +6,82]), B eşikli 44,17; hâlâ Best Single'ın (67,68) çok
      altında. ARC'de B 94,11, A 94,03, Best Single 93,77; farklar anlamlı değil.
    - **Uyum:** A ile kNN 17.247 sorgunun %31'inde aynı modeli seçti (uyuştuklarında doğruluk %74,3). Uyuşmayan
      11.900 sorguda B 5.990 kez A'nın, 4.746 kez kNN'nin, 1.164 kez üçüncü bir modelin seçimini aldı; doğruluk
      A'yı izlediğinde %75,3, kNN'yi izlediğinde %65,2 (bölme ortalaması).
    - **Çıktılar** (toplam ~1,9 MB): `results/e07b_tables.md`, `results/e07b_summary.json`,
      `results/run_info_e07b.json`, `results/e07b_inputs_manifest.json`, `artifacts/probs_E07B.npz` (E07-B test
      olasılıkları, float32, satır başına w), `artifacts/e07b_routes.csv.gz` (seçimler ve 0/1 sonuçlar).
    - **Testler (değerlendirmeden sonra):** 9 dosyada 62 E07 testi (yeni `test_e07b.py`'nin 14'ü dahil) ve E06'nın
      5 + 5 testi geçti; hiçbiri atlanmadı. GPU'yu `CUDA_VISIBLE_DEVICES=""` ile gizleme denemesi Windows'ta
      (Git Bash) işe yaramadı: `test_e07_model.py`'nin 5 kodlayıcı testi GPU'da çalıştı (yaklaşık 10 sn; eğitim
      yok). E07-B değerlendirmesinin kendisi GPU kullanmaz. Test logları `logs/e07b/`.

## 20 Kasım 2026 · Gerçek çalıştırma, kesinti, kurtarma ve değerlendirme

Bu adımlar zaman olarak B1–B4'ten öncedir; B adımlarının numarası değişmesin diye sona eklendi.

22. **Başlatma (07:35).** `1d834b2`'den (karar commit'i `fe76c2e`; arada yalnız `9f5f456`'daki seyrek checkout
    düzeltmesi ve günlük) `modal run --detach cloud/modal_e07.py::plan --commit 1d834b2… --gpu L40S --gc-tokens 2048
    --save-checkpoint-for arcc` çalıştırıldı (uygulama `ap-E2BMxuajWQQ3vImirYTYFT`). Uzak düzenleyici `frozen` ve `lr`'yi
    07:35:46'da iki ayrı L40S konteynerinde başlattı. Her iki aşamanın Git kaydı: `1d834b2`, `dirty=false`; girdi
    dosyasının JSON ve xz SHA-256'ları manifestle aynı.
23. **Kesinti ve kurtarma.**
    - Bilgisayardan bağımsızlığı göstermek için yerel istemci durduruldu. 07:37:56'da (04:37:56 UTC) uygulama logu:
      `Received a cancellation signal while processing input` / `Successfully canceled input`. Modal uzak
      düzenleyiciyi (`plan_remote`) iptal etti. Önceden başlatılmış `frozen` (07:38'de bitti, 145,6 sn) ve `lr`
      (07:59'da bitti, 1.449 sn) çıkış 0 ile tamamlandı; `deep423` ve `deepfull` hiç başlatılmadı.
    - `lr` sonucu: kodlayıcı lr'si **5e-5**, ızgaranın üst sınırı (en iyi doğrulama BCE'leri 1e-5: 0,57384; 2e-5:
      0,56759; 5e-5: 0,56380).
    - **Kurtarma (08:04):** aynı commit'teki `cloud/modal_e07.py` `modal deploy` ile deploy edildi (uygulama
      `ap-xnteCbiydMlCG5G1CyY0EQ`); iki derin aşama, repo dışındaki küçük bir betikle (`%TEMP%\e07_modal\spawn_deep.py`;
      sonra `cloud/spawn_deep.py` olarak repoya kopyalandı) `modal.Function.from_name("e07-laya", "run_stage")
      .with_options(gpu="L40S", timeout=…).spawn(…)` çağrısıyla başlatıldı: aynı commit, etiket
      `l40s_full_bf16_gc2048`, `--deep full --amp bf16 --gc-tokens 2048 --save-checkpoint-for arcc --vram-cap auto`.
      İstemci hemen çıktı. İki aşama 08:04:38'de başladı; `deep423` 09:14'te (4.175 sn), `deepfull` 10:07'de
      (7.381 sn) çıkış 0 ile bitti. Deploy edilmiş uygulama 10:19:52'de `modal app stop` ile durduruldu.
    - Derin aşamalarda: yeniden eğitilen D423-42 aşama 0 ikiziyle aynı (doğrulama BCE farkı 0); D423-arcc ve
      Dfull-arcc fp32 checkpoint'leri (1.579.690.072 ve 1.579.690.080 bayt) yeniden yüklendi, logit farkı 0;
      checkpoint'ler Volume'da kaldı.
    - Donanım: aygıt adı dört aşamada da `NVIDIA L40S`; `frozen` eu-west (sürücü 610.57.04), diğerleri us-east
      (sürücü 620.70.06).
24. **İndirme, değerlendirme, loglar.**
    - Küçük sonuçlar `cloud/fetch_results.py --tag l40s_full_bf16_gc2048` ile indirildi ve `7913c3c`'de (10:21)
      commit'lendi.
    - `run.py --stage eval` yerelde `7913c3c`'nin temiz ağacından çalıştı (CPU, 70 sn); sonuçlar `7811b10`. Loglar
      `--stage logs` ile `logs/run_nvidia-l40s/`'a kopyalandı: `882227b`.
    - Ana sonuçlar: D423 %70,78 / %72,40; C1 = +0,76 puan Sample-Avg, **sağlam pozitif** (42, 999, 3407); C2 −0,22,
      C3 −0,86, C4 −0,18, C5 −0,10, hiçbiri sağlam değil. Yayın adayı kuralı D423'ü seçti (ortalama doğrulama BCE
      0,56146). F423, E06-A ile bit düzeyinde aynı değil (en büyük olasılık farkı 0,353; 3.524 ham seçim farkı),
      doğruluk farkı −0,06 puan. LiveCodeBench'te D423 %27,87, Best Single %67,68.
    - Bundan sonra E07-A / E07-B yapıldı (B1–B4).

## 20 Kasım 2026 · Ek hesaplar ve belgeler

25. **Ek hesaplar (önceden kayıtlı değil).** `posthoc_analysis.py` yazıldı; yalnız kayıtlı dosyaları okur (CPU, ~3
    sn). Çıktılar `results/posthoc.md`, `results/posthoc.json`, log `logs/posthoc.log`.
    - Betik commit'lenmeden, `dae4bbc`'nin temiz ağacından çalıştırıldı (yalnız betiğin kendisi izlenmiyordu; LF'e
      normalize edilmiş SHA-256'sı `posthoc.json`'da). Repo dışına yazan iki deneme çalıştırması bayt bayt aynı çıktı
      verdi.
    - İlk commit'ten (`b15016d`, push'lanmadı) sonra veri kümesi farklarının sayımında hata bulundu: kayan noktalı
      −1e-16'lık farklar (aime ve medqa, Dfull − D423) negatif sayılıyordu. 1e-12 toleransı eklendi; commit geri
      alındı (`git reset`, dosyalar korundu), belge değişiklikleri `git stash` ile kenara kondu, betik aynı temiz
      durumdan yeniden çalıştırıldı ve betik, çıktılar ve log tek commit'te yeniden commit'lendi: **`b7f415e`**.
    - Sonuçlar:
      - D423 − E06-B ve D423 − E06-A, E07-B'nin ikincil kıyaslarıyla birebir aynı: +0,68 (42, 999, 3407; sağlam) ve
        +0,70 puan (yalnız 999).
      - F423 ile E06-A: beş bölmede değişen 3.259 ham seçimden 314'ü F423 lehine, 324'ü E06-A lehine doğruluk
        değiştirdi (net −10). En yüksek iki olasılığın farkı değişen satırlarda ortalama 0,0126, değişmeyenlerde
        0,0305.
      - Aşırı uyum: D423'ün en iyi epoch'u 7 çalıştırmanın 6'sında 3; en iyi epoch'tan son epoch'a doğrulama BCE'si
        ortalama +0,0251 yükseldi.
      - LiveCodeBench'te D423 bütün sorguları Qwen2.5-Coder-7B-Instruct'a gönderdi.
      - Oracle değerleri E03'ün kayıtlı değerleriyle aynı.
26. **Kayıt dosyaları ve belgeler.**
    - Modal'dan iki uygulamanın logu (`modal app logs … --tail 1000 --timestamps`) ve saatlik harcama raporu
      (`modal billing report --start 2026-11-19 -r h --show-resources --json`, 11:20) `logs/run_nvidia-l40s/`'a yeni
      dosyalar olarak eklendi; kesinti satırı plan uygulamasının logundadır.
    - Harcama: toplam 9,08 $; gerçek çalıştırma 7,93 $ (plan uygulaması 1,04 $, deploy edilmiş uygulama 6,88 $);
      kurulum, ölçüm ve duman testleri 1,16 $ (adım 21'de o anki raporla 1,15 $). Koordinatörün Modal panelinden
      bildirdiği 9,28 $ bu raporla açıklanamadı (0,20 $ fark).
    - `cloud/spawn_deep.py` repoya kopyalandı (kod aynı; yalnız açıklama eklendi).
    - `CLOUD.md`'ye `plan`'ın istemci kopmasına karşı güvenli olmadığı uyarısı, kurtarma yolu (`modal deploy` +
      `spawn_deep.py` ya da aşama başına `stage`), deploy edilmiş uygulamayı durdurma ve Volume'un durumu eklendi.
    - Ek veri sayımı (E08 fikri için): diskte 20 adayın hepsinin sonucu olan Winogrande 1.267, ArenaHard 750,
      LiveMathBench 121 sorgu.
    - README'ye sonuç, ek hesap, yürütme kaydı, sınırlılık ve açık konu bölümleri eklendi; önceden kayıtlı metin ve
      karar kutusu değiştirilmedi. `thesis/EXPERIMENTS.md` ve üst README güncellendi.

## 20 Kasım 2026 · Pano için E07-A (D423-42) checkpoint'inin yeniden üretilmesi

27. **Amaç.** Yerel panonun (ayrı klasör, `thesis-dashboard`; tasarım: `thesis/DASHBOARD_FIZIBILITE.md`) canlı
    yönlendiricisi için, test sorguları hiç görülmemiş bir E07-A modeli gerekiyordu. Gerçek çalıştırmada yalnız
    `arcc` checkpoint'leri saklanmıştı. Bu adım yeni bir deney değildir; kayıtlı D423-42 çalıştırmasının
    checkpoint'li birebir tekrarıdır.
    - Yöntem: `e07-runs` Volume'unda yeni etiket `l40s_full_bf16_gc2048_ck42` açıldı; gerçek çalıştırmanın
      `results/` ve `.cache/` klasörleri buraya kopyalandı, yalnız `results/runs/D423/42.json` ve
      `.cache/runs/D423/42.npz` silindi. Sonra aynı commit'ten (`1d834b2`, eğitim kodu o günden beri değişmedi)
      `modal run --detach cloud/modal_e07.py::stage --stage deep423 --gpu L40S --gc-tokens 2048
      --save-checkpoint-for D423:42 --tag l40s_full_bf16_gc2048_ck42` çalıştırıldı (koordinatör, 20 Kasım 2026
      ~15:50). Diğer altı çalıştırma "done, skipped" oldu; yalnız D423-42 yeniden eğitildi (7,1 dk eğitim,
      toplam 467 sn, NVIDIA L40S).
    - **Doğrulama (bit düzeyinde aynı):** yeni `.cache/runs/D423/42.npz` SHA-256'sı `b2ec3e6e…` ve yeni
      `artifacts/probs_D423.npz` SHA-256'sı `93110bfb…`, ikisi de kayıtlı dosyalarla aynı. Yeni çalıştırma
      kaydında yapılandırma, eğitim ve çıktı özetleri, en iyi epoch (3) ve doğrulama BCE'si (0,56380) kayıtlı
      kayıtla aynı; yalnız `checkpoint` alanı eklendi. Stage-0 ikiziyle de aynı ("identical").
    - **Checkpoint:** `artifacts/checkpoints/D423/42.safetensors`, fp32 (kodlayıcı + başlık), 1.579.690.072 bayt,
      SHA-256 `a51eb0984c6a3dacd37bcd85007890940678a8e8e6a00ed848a7f98f889be19d`; diskten yeniden yükleme
      denetimi en büyük logit farkı 0,0. Dosya laptopa indirildi
      (`thesis-dashboard\checkpoints\e07a_D423_42\42.safetensors`, SHA aynı); Git'e girmez.
    - Harcama: yaklaşık 0,27 $ (L40S 0,25 $, CPU/bellek 0,02 $).
    - Loglar ve yeni çalıştırma kaydı: `logs/run_nvidia-l40s_ck42/`.

## 24 Kasım 2026 · Yayın: Mini Intelligence v2.0.0 (E07-A, D423-arcc)

28. **Yayın.** Kullanıcının kararıyla E07-A'nın ARC-dışarıda checkpoint'i (D423-arcc; fp32, SHA-256
    `49acc706…`, `results/runs/D423/arcc.json` ile aynı) herkese açık olarak yayımlandı.
    - Ağırlıklar: Hugging Face `Yahya308/Mini-Intelligence`, commit `89aab85dd0a906c2c42399237786451fffc2afdb`,
      etiket `v2.0.0`. Kodlayıcı standart bir ModernBERT checkpoint'ine (`model.safetensors`, SHA `7e29152f…`) ve
      başlık `head.safetensors`'a (SHA `cf24e4e6…`) bölündü; 176 tensörün hepsi checkpoint'le bit düzeyinde aynı.
      Laya'nın e333cb7 tokenizer'ı ve ayar dosyası değiştirilmeden eklendi; `laya` paketi artık gerekmiyor.
    - Kod: GitHub `yahya308/Mini-Intelligence`, commit `457e610`, etiket ve sürüm `v2.0.0` (v1.0.0 etiketi duruyor).
      Paket Hugging Face commit'ine sabitlendi ve her dosyanın SHA-256'sını yüklemeden önce denetler.
    - Doğrulamalar:
      - Paket ile tezin E07 kodu aynı makinede (RTX 4070, fp32), 1.172 ARC sorgusunda: en büyük |Δp| 1,2e-7,
        seçimler %100 aynı.
      - Hugging Face'ten indirilen sürüm (`tools/verify_release.py`, GPU): ARC doğruluğu %94,03 (kayıtla aynı);
        buluttaki bf16 olasılıklarla 1.168/1.172 seçim aynı, farklı 4 satır yakın eşitlik (fark < 0,001).
    - Model kartı ve README: sonuçlar %70,78 / %72,40 (beş resmî bölme), ARC %94,03 / Best Single %93,77 (anlamlı
      değil). Makaledeki yönlendiriciler **Table 11** olarak anıldı (bkz. `thesis/notes/LLMROUTERBENCH_KARSILASTIRILABILIRLIK.md`);
      dördünün test kümesindeki en iyi skorlar olduğu ve aradaki farkın anlamlı sayılmadığı ("aynı düzeyde")
      yazıldı. Kullanıcının isteğiyle herkese açık belgelerde LiveCodeBench adı geçmiyor; genel bir sınırlılık notu
      (alışılmadık görev türlerinde kötü yönlendirme olabilir) korundu.
