# E07 bulutta (Modal)

Bu sayfa, E07'nin GPU aşamalarını Modal'da (bulut GPU'su) çalıştırma akışıdır. Protokol ve karar kutusu
[README](README.md)'dedir; kutu doldurulup commit'lenmeden gerçek aşama çalıştırılmaz. Başlatıcı `cloud/`
klasöründedir:

| Dosya | Görev |
|---|---|
| `cloud/modal_e07.py` | Modal uygulaması: imaj, Volume'lar, aşama çalıştırıcı, uzak düzenleyici (`plan`), duman testi, ön kontrol, hız ölçümü |
| `cloud/spawn_deep.py` | Deploy edilmiş uygulamada aşamaları istemciden bağımsız başlatır (`spawn`); 20 Kasım 2026 kurtarmasında kullanıldı |
| `cloud/push_source.py` | Bir commit'in kaynaklarını (Git paketi) ve girdi dosyasını özel Volume'a yükler |
| `cloud/fetch_results.py` | Yalnız küçük sonuç dosyalarını indirir (checkpoint ve önbellek hariç) |
| `cloud/estimate_plan.py` | Hız ölçümünden aşama başına süre ve maliyet tahmini |
| `cloud/trace_deps.py`, `cloud/e07_paths.txt` | Bulutta gereken repo dosyalarının izlenmesi ve listesi |

## Nasıl çalışır

- **Kaynak kod.** `push_source.py` commit'in Git nesnelerinden yalnız gerekenleri (commit, 46 ağaç nesnesi,
  `e07_paths.txt`'teki ~42 dosya) bir Git paketi olarak `e07-src` Volume'una yükler; Volume'da zaten olan nesneler
  yeniden yüklenmez (ilk yükleme ~5 MB, sonraki commit'ler birkaç KB). Her konteyner bu paketten **sığ ve seyrek
  (shallow, sparse) bir checkout** kurar: `git rev-parse HEAD` gerçek commit'tir, `git status` temizdir (listede
  olmayan dosyalar "checkout edilmemiş" sayılır). Git her nesnenin kimliğini içeriğinden yeniden hesapladığı için
  dosyalar commit'e kriptografik olarak bağlıdır. Böylece `run.py`'nin temiz ağaç denetimi bulutta da geçer ve
  `run_info` gerçek commit'i kaydeder.
- **Girdi dosyası** (`inputs/e07_inputs.json.xz`, Git'te değil; GPQA prompt metinleri içerir). `push_source.py`
  yerel dosyayı commit'teki `results/inputs_manifest.json` ile denetler (ölçüt: sıkıştırılmamış JSON'un SHA-256'sı;
  xz SHA-256'sı da karşılaştırılır), `e07-src` Volume'unda `/files/<xz sha256>` olarak saklar (Volume yalnız hesap
  sahibine açıktır, herkese açık değildir). Konteyner dosyayı checkout'a kopyalar ve iki özeti yeniden denetler.
- **Model.** Laya'nın sabit revizyonu (`e333cb7c`, ağırlık SHA-256'sı denetlenir) ve E05 kNN tokenizer'ı
  (`7b928d8`) bir kez `e07-hf` Volume'una indirilir; GPU konteynerlerine salt okunur bağlanır, Hugging Face
  çevrimdışı moddadır.
- **İmaj.** Debian slim, Python 3.12, torch 2.14.0+cu130 (Modal sürücüsü 610.57.04 / CUDA 13.3), sürümleri
  `requirements-cloud.txt` ve yerel `.venv`'in `pip freeze`'i ile sabitlenmiş paketler, Laya `d1282e79`. Her aşama
  kurulu sürümleri checkout'taki `requirements-cloud.txt` ile karşılaştırır, uyuşmazlıkta çalışmaz.
- **Çıktılar** `e07-runs` Volume'unda: `/<etiket>/` bir 2 × 2'nin `run.py --out` köküdür (etiket
  `<gpu>_<varyant>_<hassasiyet>_gc<eşik>`, ör. `l40s_full_bf16_gc2048`); aşama logları `/<etiket>/live_logs/`
  altındadır (`<aşama>.log` ve deneme başına Modal kaydı `modal_<aşama>.log`). Duman testi `/smoke/<etiket>_<sha7>/`
  altına yazılır ve gerçek etiket klasörüyle çakışamaz. Bitmiş her çalıştırmadan sonra Volume commit'lenir (Modal
  ayrıca birkaç saniyede bir arka planda commit'ler); bir kesinti en çok o anki çalıştırmayı kaybettirir.
- **Kesinti ve zaman aşımı.** GPU fonksiyonları Modal'da kesilebilir (preemption); Modal aynı girdiyi yeniden
  başlatır. Hata ya da zaman aşımında 2 yeniden deneme vardır. Her deneme bitmiş çalıştırmaları yapılandırma
  özetiyle atlar. Deneme başına zaman aşımı, L40S'te: `frozen` 1 sa, `lr` 1,5 sa, `deep423` 3 sa, `deepfull` 5 sa
  (ölçülen 5 epoch tahmininin yaklaşık iki katı).
- **Bilgisayardan bağımsızlık.** `modal run --detach` ile başlatılan uygulama, yerel istemci kapansa da çalışmaya
  devam eder. Modal'ın kuralı: ayrık modda yalnız **son tetiklenen** fonksiyon yaşatılır. Bu yüzden `plan` ve
  `stage` giriş noktaları tek bir fonksiyon tetikler (`plan`: aşamaları buluttan başlatan uzak düzenleyici).

> **UYARI (20 Kasım 2026, gerçek çalıştırmadan sonra eklendi): `plan`, `modal run --detach` ile istemci
> bağlantısının kopmasına karşı güvenli DEĞİLDİR.** Gerçek çalıştırmada yerel istemci durdurulunca Modal uzak
> düzenleyiciyi (`plan_remote`) iptal etti ("Received a cancellation signal while processing input"); düzenleyicinin
> o ana kadar başlattığı `frozen` ve `lr` bitti, `deep423` ve `deepfull` hiç başlatılmadı. Ayrıntı ve kurtarma:
> aşağıda "Kesinti ve kurtarma". Önerilen yol: `modal deploy` + `cloud/spawn_deep.py` ya da her aşama için ayrı
> `stage` giriş noktası (yalnız bir fonksiyon tetikler).

## 0. Bir kerelik kurulum

Modal istemcisi tez ortamından ayrı bir venv'dedir (`modal-client\.venv`, modal 1.6.4); token
`<HOME>\.modal.toml`'dadır (profil `<modal-profile>`). Komutlar PowerShell'de, repo kökünden:

```powershell
cd <LOCAL_WORKSPACE>\adaptive-llm-routing
$env:PYTHONIOENCODING = "utf-8"
$m = "<LOCAL_WORKSPACE>\modal-client\.venv\Scripts"
$e07 = "thesis\experiments\07_deep_finetune_long_context"
& $m\modal.exe run $e07\cloud\modal_e07.py::download     # Laya -> e07-hf (bir kez; ~1 dk, CPU)
```

## 1. Girdi dosyası ve kaynaklar

Girdi dosyası yerelde, temiz bir commit'ten üretilir (README, "Girdi dosyası"):

```powershell
.venv\Scripts\python.exe -X utf8 $e07\export_inputs.py   # -> inputs\e07_inputs.json.xz ve results\inputs_manifest.json
```

Çalıştırılacak commit temiz ağaçta commit'lendikten sonra yüklenir:

```powershell
& $m\python.exe -I $e07\cloud\push_source.py --commit <sha>              # önce --dry-run ile bakılabilir
& $m\modal.exe run $e07\cloud\modal_e07.py::preflight --commit <sha>    # CPU, kuruşlar: checkout, girdi özetleri,
                                                                         # sürümler, run.py'nin temiz ağaç denetimi
```

Yeni bir modül E05/E06'dan başka bir dosya kullanmaya başlarsa `e07_paths.txt` yenilenir:
`.venv\Scripts\python.exe -X utf8 -B $e07\cloud\trace_deps.py --write` (E07'nin üst düzey `.py` dosyaları her
zaman otomatik eklenir).

## 2. Duman testi (isteğe bağlı, ~0,1 $)

```powershell
& $m\modal.exe run $e07\cloud\modal_e07.py::smoke --commit <sha>
# varsayılanlar: --gpu L40S --deep full --amp bf16 --gc-tokens 2048 --vram-cap auto --save-checkpoint-for 42
& $m\python.exe -I $e07\cloud\fetch_results.py --path smoke/l40s_full_bf16_gc2048_<sha7>
```

Duman testi D423 ve Dfull'un seed 42 checkpoint'lerini (2 × 1,6 GB fp32) yazıp yeniden yükleyerek denetler;
checkpoint'ler Volume'da kalır, indirilmez. Bulut birim testleri: `::stage --stage tests --commit <sha>`.

## 3. Gerçek aşamalar (ayrık mod)

Bütün aşamalarda aynı GPU türü, `--deep`, `--amp` ve `--gc-tokens` kullanılır; kod GPU adı (tam ad), hassasiyet,
varyant ya da `--gc-tokens` karışımını reddeder. İlk yazılan tavsiye: bütün plan tek komutla, uzak düzenleyiciyle
(`frozen` ‖ `lr`, sonra `deep423` ‖ `deepfull`; her aşama ayrı bir L40S konteynerinde). **20 Kasım 2026'dan beri
önerilmez:** istemci kapanınca düzenleyici iptal edildi (yukarıdaki uyarı; "Kesinti ve kurtarma"). Komut yalnız
kayıt için duruyor; kullanılırsa istemci açık kalmalıdır.

```powershell
& $m\modal.exe run --detach $e07\cloud\modal_e07.py::plan --commit <sha> --gpu L40S --gc-tokens 2048 --save-checkpoint-for arcc
```

Ya da aşama aşama (her biri ayrı bir ayrık uygulama ve yalnız bir fonksiyon tetikler; `deep423`/`deepfull`, `lr`
bitmeden başlatılmaz). Modal'ın kuralına göre bu yol istemcinin kapanmasına dayanır; E07'de istemci kapatılarak
ayrıca denenmedi:

```powershell
& $m\modal.exe run --detach $e07\cloud\modal_e07.py::stage --stage frozen   --commit <sha> --gpu L40S --gc-tokens 2048
& $m\modal.exe run --detach $e07\cloud\modal_e07.py::stage --stage lr       --commit <sha> --gpu L40S --gc-tokens 2048
& $m\modal.exe run --detach $e07\cloud\modal_e07.py::stage --stage deep423  --commit <sha> --gpu L40S --gc-tokens 2048 --save-checkpoint-for arcc
& $m\modal.exe run --detach $e07\cloud\modal_e07.py::stage --stage deepfull --commit <sha> --gpu L40S --gc-tokens 2048 --save-checkpoint-for arcc
```

Yarıda kalan bir aşama aynı komutla yeniden başlatılır; bitmiş çalıştırmalar atlanır. `--save-checkpoint-for arcc`
iki derin kolun ARC-dışarıda çalıştırmasını fp32 safetensors (~1,6 GB) olarak Volume'da saklar; indirilmez.

### Kesinti ve kurtarma (20 Kasım 2026)

**Ne oldu.** Gerçek çalıştırma 07:35'te (UTC+3) `1d834b2`'den `modal run --detach ...::plan --commit 1d834b2...
--gpu L40S --gc-tokens 2048 --save-checkpoint-for arcc` ile başlatıldı (uygulama `ap-E2BMxuajWQQ3vImirYTYFT`).
Düzenleyici `frozen` ve `lr`'yi 07:35:46'da başlattı. Bilgisayardan bağımsızlığı göstermek için yerel istemci
durdurulunca uygulama logu 07:37:56'da (04:37:56 UTC) şunu yazdı: `Received a cancellation signal while processing
input` ve `Successfully canceled input`. İptal edilen girdi `plan_remote`'unkiydi. Önceden başlatılmış iki aşama
bağımsız çağrılar olarak sürdü ve bitti (çıkış 0; `frozen` 145,6 sn, `lr` 1.449 sn). `deep423` ve `deepfull`'u
başlatacak olan düzenleyici artık yoktu. Kayıt: `logs/run_nvidia-l40s/modal_app_plan_ap-E2BMxuajWQQ3vImirYTYFT.log`
(`modal app logs` çıktısı). Kurulumdaki ayrık mod denemesi (`detach_test.log`) bunu göstermedi: orada tek aşama
(duman testi) düzenleyicinin ilk adımında başlatılmıştı ve sonuna kadar çalıştı; düzenleyicinin kendisinin yaşayıp
yaşamadığına bakılmamıştı.

**Kurtarma (08:04).** Aynı commit'teki başlatıcı dosyası deploy edildi ve iki derin aşama deploy edilmiş uygulamada
`spawn` ile başlatıldı. Aşamaların argümanları planınkiyle aynıdır (commit `1d834b2`, etiket `l40s_full_bf16_gc2048`,
`--deep full --amp bf16 --gc-tokens 2048 --save-checkpoint-for arcc --vram-cap auto`); `lr` aşamasının sonucu
Volume'daydı ve derin aşamalar onu her zamanki denetimle kabul etti:

```powershell
& $m\modal.exe deploy $e07\cloud\modal_e07.py                  # uygulama "e07-laya" deploy edilir (ap-xnteCbiydMlCG5G1CyY0EQ)
& $m\python.exe -I $e07\cloud\spawn_deep.py                     # deep423 ve deepfull'u başlatır, hemen çıkar
# ya da yalnız biri: & $m\python.exe -I $e07\cloud\spawn_deep.py deep423
```

`spawn_deep.py`, `modal.Function.from_name("e07-laya", "run_stage").with_options(gpu="L40S", timeout=...)
.spawn(...)` çağırır ve çağrı kimliklerini yazıp çıkar; deploy edilmiş bir uygulamadaki çağrı istemciye bağlı
değildir. Betikte commit sabittir (`COMMIT`); başka bir commit için değiştirilir. İki aşama 08:04:38'de başladı;
`deep423` 09:14'te (4.175 sn), `deepfull` 10:07'de (7.381 sn) çıkış 0 ile bitti. Deploy edilmiş uygulama 10:19:52'de
durduruldu. Kayıt: `logs/run_nvidia-l40s/modal_app_deploy_ap-xnteCbiydMlCG5G1CyY0EQ.log`.

**Önerilen yol (bundan sonra):**

1. `frozen` ve `lr`: her biri için ayrı `modal run --detach ...::stage` (yukarıda) ya da `modal deploy` sonra
   `spawn_deep.py frozen lr`.
2. `lr` bittikten sonra (`modal volume ls e07-runs /<etiket>/results/lr_selection.json`): `spawn_deep.py`
   (`deep423` ve `deepfull`).
3. Bütün aşamalar bitince deploy edilmiş uygulama durdurulur: `& $m\modal.exe app stop e07-laya -y` (ya da
   uygulama kimliğiyle); `& $m\modal.exe app list` uygulamayı `stopped` göstermelidir. Deploy edilmiş uygulama
   `modal app stop` ile durdurulana kadar deploy edilmiş olarak kalır.

## 4. İzleme, bağımsızlığın denetimi, durdurma

```powershell
& $m\modal.exe app list                       # durum: "ephemeral (detached)", Tasks > 0 => çalışıyor
& $m\modal.exe container list                 # çalışan konteynerler (plan: düzenleyici + her aşama için bir GPU)
& $m\modal.exe app logs <app-id>              # son 100 log satırı; canlı izlemek için -f
& $m\modal.exe volume ls e07-runs /l40s_full_bf16_gc2048/results/runs/Dfull          # bitmiş Dfull çalıştırmaları
& $m\modal.exe volume get e07-runs /l40s_full_bf16_gc2048/live_logs/deepfull.log -   # aşama logu (stdout'a)
& $m\python.exe -I $e07\cloud\fetch_results.py --tag l40s_full_bf16_gc2048 --list   # neyin hazır olduğu
& $m\modal.exe billing report --for today --show-resources                         # harcama
& $m\modal.exe app stop <app-id> -y           # durdurma: düzenleyici ve bütün aşama konteynerleri kapanır
& $m\modal.exe app stop e07-laya -y           # deploy edilmiş uygulama (spawn_deep.py yolu) bitince
& $m\modal.exe app logs <app-id> --tail 1000 --timestamps   # bitmiş ya da durdurulmuş uygulamanın logu (kayıt için)
```

**Not (20 Kasım 2026):** aşağıdaki denetim aşama konteynerlerinin yaşadığını gösterir, `plan`'ın düzenleyicisinin
yaşadığını göstermez; gerçek çalıştırmada düzenleyici iptal edildi ("Kesinti ve kurtarma"). `plan` kullanıldıysa
`modal container list`'te düzenleyici konteynerinin de durduğu denetlenmelidir.

**Bilgisayardan bağımsız olduğunu doğrulamak:** başlatma komutu `--detach` ile çalışırken pencere kapatılır (ya da
internet kesilir); birkaç dakika sonra başka bir makineden ya da yeniden bağlanınca `modal app list` uygulamayı hâlâ
`ephemeral (detached)` ve `Tasks` > 0 gösterir, `modal container list` GPU konteynerlerini listeler ve
`volume ls`/`volume get` ile logların büyüdüğü görülür. Bu akış 20 Kasım 2026'da denendi (`logs/cloud_setup/
detach_test.log`: istemci kapatıldıktan sonra L4 duman testi bitti, uygulama kendiliğinden durdu).

## 5. Sonuçları getirmek ve yerelde değerlendirmek

```powershell
& $m\python.exe -I $e07\cloud\fetch_results.py --tag l40s_full_bf16_gc2048
# results\**, artifacts\probs_*.npz -> deney klasörü (Git'in izlediği bir dosyanın üzerine yazmaz)
# live_logs\* -> %TEMP%\e07_cloud_logs\l40s_full_bf16_gc2048
cmd /c ".venv\Scripts\python.exe -X utf8 $e07\run.py --stage eval > %TEMP%\e07_cloud_logs\l40s_full_bf16_gc2048\eval.log 2>&1"
.venv\Scripts\python.exe -X utf8 $e07\run.py --stage logs --log-dir $env:TEMP\e07_cloud_logs\l40s_full_bf16_gc2048 --log-subdir run_nvidia-l40s
```

`artifacts/checkpoints/` (GB'larca) ve `.cache/` indirilmez; değerlendirme `probs_*.npz` dosyalarıyla çalışır.
`--with-run-cache` çalıştırma başına olasılıkları (`.cache/runs/*.npz`, ~0,4 MB) da getirir.

## 6. Volume temizliği

```powershell
& $m\modal.exe volume ls e07-runs /
& $m\modal.exe volume rm e07-runs /smoke -r                                  # duman testi çıktıları (checkpoint'ler dahil)
& $m\modal.exe volume rm e07-runs /l40s_full_bf16_gc2048/.cache -r           # özellik önbellekleri (tez bitince)
& $m\modal.exe volume rm e07-runs /l40s_full_bf16_gc2048/artifacts/checkpoints -r   # arcc checkpoint'leri (gerekmezse)
& $m\modal.exe volume delete e07-hf -y                                       # model önbelleği (yeniden indirilebilir)
& $m\modal.exe volume delete e07-src -y                                      # kaynak paketleri ve özel girdi dosyası
```

**Volume'un durumu (20 Kasım 2026, gerçek çalıştırmadan sonra; hiçbir şey silinmedi).** `e07-runs` içinde:

- `/l40s_full_bf16_gc2048/artifacts/checkpoints/D423/arcc.safetensors` (1.579.690.072 bayt) ve
  `/Dfull/arcc.safetensors` (1.579.690.080 bayt): iki derin kolun ARC-dışarıda checkpoint'leri, fp32. D423-arcc,
  E07-A'nın (D423) olası bir Mini-Intelligence v2 sürümü için tek tam checkpoint'tir; karar verilmeden silinmemeli.
  SHA-256'ları `results/runs/<kol>/arcc.json` ve `results/checkpoint_manifest.json`'dadır. Gerekirse indirmek için
  (~1,6 GB): `& $m\modal.exe volume get e07-runs /l40s_full_bf16_gc2048/artifacts/checkpoints/D423/arcc.safetensors
  <yerel klasör>`.
- `/l40s_full_bf16_gc2048/artifacts/checkpoints/F423`, `/Ffull`: dondurulmuş başlıklar (~0,5 MB).
- `/l40s_full_bf16_gc2048/.cache/`: iki özellik önbelleği (her biri 51.826.954 bayt) ve çalıştırma başına
  olasılıklar (`runs/`; E07-B için indirildi, SHA-256'ları çalıştırma kayıtlarında).
- `/l40s_full_bf16_gc2048/live_logs/`, `/results/`: loglar ve küçük sonuçlar (repoya indirildi).
- `/bench/`, `/smoke/`: hız ölçümü ve duman testlerinin küçük çıktıları.

Yalnız Dfull-arcc'yi silmek için: `& $m\modal.exe volume rm e07-runs
/l40s_full_bf16_gc2048/artifacts/checkpoints/Dfull -r`.

## Ölçüm ve maliyet

Hız ölçümü (`::bench`, tam fine-tuning, seed 42 fit sorguları, tarifin batch düzeni, görünüm başına 120 sn
kararlı eğitim) `results/cloud_bench/` altındadır; özet ve plan tahmini README'de ("Bulut ölçümü"). Yeniden
hesaplamak için: `& $m\python.exe -I $e07\cloud\estimate_plan.py`.

**Gerçekleşen harcama (20 Kasım 2026).** `modal billing report --start 2026-11-19 -r h --show-resources --json`
(11:20'de alındı; `logs/run_nvidia-l40s/modal_billing_hourly_20261120.json`): toplam 9,08 $. Gerçek çalıştırma
7,93 $: `plan` uygulaması (`frozen` + `lr`) 1,04 $, deploy edilmiş uygulama (`deep423` + `deepfull`) 6,88 $. Kurulum,
hız ölçümü ve duman testleri 1,16 $. Kaynağa göre: L40S 7,62 $, CPU 0,42 $, H100 0,39 $, bellek 0,27 $, A100 0,26 $,
L4 0,12 $. Tahmin (5,2–8,3 $) tuttu: gerçek çalıştırmanın 7,93 $'ı bu aralıktadır. Koordinatörün Modal panelinden
bildirdiği ölçülen tutar 9,28 $'dı; aradaki 0,20 $ bu raporda görünmüyor ve kaynağı bulunamadı. Hepsi Modal aylık
ücretsiz kredisinden; harcama sınırı 0 $.
