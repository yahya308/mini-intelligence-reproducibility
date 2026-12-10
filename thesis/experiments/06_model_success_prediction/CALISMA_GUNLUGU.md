# E06 çalışma günlüğü

## 19 Kasım 2026 · Başlangıç ve veri

1. E05'in kapanış commit'i `ee739fc` incelendi. Temiz çalışma ağacından `experiment/e06-model-success-prediction` dalı açıldı. E05'in beş resmî bölmesi, 20 adayın sırası, kayıt anahtarları ve referans yönlendirmeleri belirlendi.
2. Dondurulmuş kodlayıcı ve kısmi fine-tuning koşulları, doğrulama kümesinde seçilecek geri dönüş eşiği ve iki aktarım testi belirlenerek test başarısına bakılmadan `e93a66b` commit'ine kaydedildi. ARC-Challenge, aday model dosyalarının varlığına göre seçildi. İkinci aktarım kümesi, E05'te de kullanılan LiveCodeBench'tir.
3. E05 ile hizalanmış 11.481 kayda ARC-Challenge'dan 1.172 kayıt eklendi. 20 modelin ARC girdi metinleri ve kayıt kimlikleri eşleşti. 12.653 kaydın her birinde 20 ikili sonuç bulundu. Beş resmî bölmede ve her iki aktarım testinde eğitim ve test arasında özdeş tam prompt sayısı sıfırdı. Seçenekleri ayırt etmek için veri kümesi adı veya aday model yanıtı girdi olarak verilmedi.
4. Yerel GPU ve depolama kontrol edildi. RTX 4070 Laptop GPU, 8.188 MiB VRAM, CUDA destekli PyTorch ve yaklaşık 25 GB boş disk bulundu. Son katmandaki LoRA için tüm tokenların gizli durumlarını saklamak yerine, son dikkat bloğundan çıkan CLS vektörü kullanıldı. Ardındaki MLP konum bazında çalıştığı için bu vektör, CLS üzerindeki çıkış projeksiyonu güncellemesi için yeterlidir. Eski ortamda yalnız sentetik girdilerle donanım/ileri geçiş ön kontrolü yapıldı; sürüm isteği geldiğinde eğitim ve tam veri çıkarımı henüz başlamamıştı.

## Sürüm güncellemesi ve doğrulama

5. Önceki deney ortamında Laya 0.3.20 ve İngilizce checkpoint `7b928d828b7b0e022f929d9bd2e44165aa270148` bulundu. GitHub sorgusu ilk denemede yerel ağ kısıtı nedeniyle ad çözümleme hatası verdi. İzinli ağ erişimiyle resmî deponun HEAD ve main referansları denetlendi; ikisi de `d1282e791d71e92f24f816ff3836e4fd1c2ded4a` commit'ini gösterdi. Kaynak kod proje önbelleğine indirildi, kurulum tanımında sürüm 0.4.37 doğrulandı. [GitHub kaynak kodu](https://github.com/NandhaKishorM/laya/tree/d1282e791d71e92f24f816ff3836e4fd1c2ded4a)
6. Hugging Face'in resmî API'sinden İngilizce modelin güncel revizyonu okundu. Ağırlık, model yapılandırması ve tokenizer güncel `e333cb7c823cd1787276228260f56d02fbf5180b` revizyonuyla yerel önbelleğe alındı. Önceki ve güncel revizyondaki beş dosyanın SHA-256 değerleri aynı çıktı. Eğitim yeni revizyonla başlatılmak üzere sabitlendi. [Model revizyonu](https://huggingface.co/convaiinnovations/laya/tree/e333cb7c823cd1787276228260f56d02fbf5180b)

| Dosya | Her iki revizyonun SHA-256 özeti |
|---|---|
| model.safetensors | `891102d372688fc2a094dac56a384bc537b87c63f21f9f3dac0be2b7cbc8d86c` |
| encoder/config.json | `bf3ab80598fdccf414855a2ce80f22859e4492d06ca8a62ddd1cfb63972f8979` |
| tokenizer/tokenizer.json | `6c8aaa9a542084f2457eab775d4eeb51f92a70c0fd9de28d5edb0ddec3c08d30` |
| tokenizer/tokenizer_config.json | `50044de60daaa73df97d262e15a40d4faf0160e7d742df64b377877a1320dd12` |
| rl_agent_config.json | `ae287b56bbcf5f8c4f4541ae9dfd00c914c4c48b940b8398c3058af37ba92bbd` |

7. Etkin araştırma projesinin kökünde yeni bir `.venv` kuruldu. Eski E05 ortamının PyTorch/CUDA kütüphaneleri bir `.pth` kaydıyla paylaşıldı. GitHub kaynağından Laya 0.4.37 derlenip yeni ortama kuruldu. Yeni bağımlılıklar olarak Vegaml 0.16.5, cryptography 50.0.2, cffi 2.1.1 ve pycparser 3.12 kuruldu. İçe aktarılan Laya'nın dosya yolu yeni ortamı gösterdi. Hem paket metaverisi hem `laya.__version__` 0.4.37 verdi, PyTorch `2.14.0+cu130` ile CUDA doğrulandı ve `pip check` başarılı oldu. Önceki deneyin Python ortamına dokunulmadı.

### Kurulumun tekrarı

PowerShell komutları `adaptive-llm-routing` proje kökünde çalıştırılır. Aşağıdaki kaynak kimliği sabittir; daha ileri bir tarihte yeniden kurulumda da deneyin aynı sürümü seçilir. Mevcut tez CUDA ortamı `../LLMRouterBench/.venv` konumundadır.

```powershell
git clone https://github.com/NandhaKishorM/laya.git .cache/e06-laya-github
git -C .cache/e06-laya-github checkout --detach d1282e791d71e92f24f816ff3836e4fd1c2ded4a
python -m venv .venv
$tezCuda = (Resolve-Path -LiteralPath '../LLMRouterBench/.venv/Lib/site-packages').Path
Set-Content -LiteralPath '.venv/Lib/site-packages/thesis-cuda.pth' -Value $tezCuda -Encoding ascii
& .venv/Scripts/python.exe -m pip install --no-build-isolation ./.cache/e06-laya-github
& .venv/Scripts/python.exe -m pip check
& .venv/Scripts/python.exe -c "from huggingface_hub import snapshot_download; print(snapshot_download('convaiinnovations/laya', revision='e333cb7c823cd1787276228260f56d02fbf5180b', allow_patterns=['model.safetensors','rl_agent_config.json','tokenizer/*','encoder/*']))"
```

## İlk çalıştırma (önceki oturum, commit'lenmedi)

Bu bölümden itibaren zamanlar UTC+3'tür. Commit zamanları `git log`'dan,
çalıştırma zamanları betiklerin bilgi dosyalarından alındı.

8. Önceki oturumda yeni ortamda özellik çıkarımı, iki kolun yedi bölmede eğitimi ve değerlendirme çalıştırıldı. Eski ortamda E05 hibriti ARC'ye uygulandı. Ayrıca `laya-e06-router` klasöründe bir yayın paketi taslağı hazırlandı. Kod ve sonuçlar commit'lenmeden oturum sona erdi (kullanıcının token'ı bitti). Bu çalıştırmanın zamanları ve dosyaları kayıtlı değildir.

## Denetim ve düzeltmeler

9. Bir denetim ajanı kodu, sonuçları ve yayın taslağını inceledi.
   - Sonucu değiştiren bir hata bulunmadı.
   - Sızıntı bulunmadı: ARC hiçbir eğitimde, doğrulamada ve seçimde yok; LiveCodeBench bölmesi LiveCodeBench'i dışarıda bırakıyor; eğitim ve test arasında aynı kodlayıcı girdisi yok.
   - Özellik hesabı doğru. Tokenizasyon E05 ile aynı (E05'in `prompt_token_sha256` değeriyle karşılaştırıldı). Yayın taslağı kayıtlı olasılıkları yeniden üretiyor.
   - B'nin havuzlanmış vektörünün adaptörsüz vektörle kosinüs benzerliği 0,9989'un üstünde; LoRA güncellemesi temsili çok az değiştiriyor.
   - Kayıt eksikleri: protokol paragrafı yerinde değiştirilmişti; `compare_e05_arc.py` için log ve özet kaydı yoktu; aktarım tablosunda E06'da yeniden hesaplanan E05 satırları E05 sonucu gibi adlandırılmıştı; checkpoint'ler yalnız Git'e girmeyen `.cache/` klasöründeydi; ortamların paket listeleri kaydedilmemişti.
   - Yayın taslağındaki eksikler: `LICENSE` dosyası yoktu; README'de sonuçlar ve sınırlılıklar yoktu; varsayılan politika eşikliydi.
   - Bu gözlemlerin ayrı bir kayıt dosyası yoktur.
10. Kayıt eksikleri `de1d528`'de düzeltildi (16:21:45). Yöntem değişmedi.
    - `provenance.py`: her betik Git durumunu başta okur ve içe aktardığı tez kaynaklarının SHA-256 özetlerini yazar.
    - `compare_e05_arc.py`: her aşama (`fit`, `signals`, `score`) kendi kaydını `results/arc_e05_run_info.json`'a yazar. Kayıtta yüklenen Laya sürümü ve model revizyonu da bulunur.
    - `evaluate.py`: `results/run_info.json` yazılır. Aktarım tablosunda yeniden hesaplanan satırlar "yeniden uygulandı" diye işaretlenir. `summary.json`'a `reference_sources` eklenir.
    - `train.py`: 14 checkpoint `artifacts/checkpoints/` klasörüne kopyalanır ve özetleri denetlenir.
    - README: `e93a66b`'deki protokol metni geri kondu. Laya güncellemesi ve protokolün belirtmediği uygulama seçimleri tarihli ayrı bir bölüme yazıldı.
    - İki ortamın `pip freeze` çıktısı `results/` klasörüne kondu. Bu günlüğün 1–7. adımları ilk kez bu commit'te kaydedildi.
11. Temiz yeniden çalıştırmanın ilk denemesi başarısız oldu. `de1d528`'den başlatılan `extract.py` kodlamayı bitirdi, ama bilgi dosyasını yazarken yeni `loaded_sources()` yardımcısında durdu. `torch.ops` ve `torch.classes` modülleri `__file__` olarak göreli bir ad (ör. `_ops.py`) bildirir; bu ad çalışma klasörüne göre çözülünce hata oluştu. `features_info.json` yazılmadı. Bilgi dosyası olmayan önbellek silindi. Düzeltme `921daf1`'de commit'lendi (16:25:49): yalnız mutlak yollu ve var olan tez dosyaları özetlenir.
12. Temiz yeniden çalıştırma `921daf1`'den yapıldı. Her bilgi dosyasında `git.commit` = `921daf1` ve `dirty` = false. Loglar çalışma sırasında repo dışında tutuldu, sonra `logs/` klasörüne taşındı.

    | Adım | Ortam | Başlangıç–bitiş | Süre |
    |---|---|---|---:|
    | `extract.py` | yeni | 16:26:01–16:28:40 | 159,3 sn |
    | `train.py` | yeni | 16:29:00–16:29:47 | 46,8 sn |
    | `compare_e05_arc.py --stage all` | eski | 16:30:05–16:31:30 | 85,0 sn |
    | `evaluate.py` | yeni | 16:31:40–16:32:05 | 25,4 sn |
    | `test_training.py`, `test_evaluation.py` | | | 5 + 5 test geçti |

13. Yeniden çalıştırmanın çıktıları ilk (commit'lenmemiş) çalıştırmayla karşılaştırıldı. Özellikler, yönlendirmeler, olasılıklar, karşılaştırma puanları, ARC'deki E05 dosyaları ve 14 checkpoint bayt bayt aynı çıktı. Yalnız kayıt alanları, süreler ve aktarım tablosunun etiketleri farklıydı. Sonuçlar, artefaktlar, 14 checkpoint (8.508.535 bayt) ve loglar `6418b42`'de commit'lendi (16:33:01).

## Yayın: Mini Intelligence

Bu bölümdeki işler 10–13. adımlarla aynı zaman diliminde yürütüldü: depo 16:02'de oluşturuldu, yayın commit'i 16:20'de (`de1d528`'den önce), etiket ve GitHub sürümü sonuç commit'inden (`6418b42`) sonra yapıldı.

14. Kullanıcı, tez reposundan ayrı ve herkese açık bir depo istedi ve adını "Mini Intelligence" koydu. GitHub depo adlarında boşluk ve Türkçe "İ" kullanılamadığı için depo adı `Mini-Intelligence` oldu. `gh` komut satırı aracının GitHub oturumu cihaz akışıyla (device flow) yenilendi. `yahya308/Mini-Intelligence` herkese açık olarak oluşturuldu (16:02, GitHub `createdAt`).
15. Yayın paketi denetim bulgularına göre düzenlendi. Yerel klasörün adı `laya-e06-router` olarak kaldı.
    - Paket `laya_e06_router` → `mini_intelligence`, sınıf `MiniIntelligence` (takma ad `E06Router`), komut `mini-intelligence` (takma ad `laya-e06`).
    - `LICENSE`: Apache-2.0; metin, Laya'nın GitHub deposundaki lisans dosyasıyla satır sonları dışında aynıdır. `THIRD_PARTY_NOTICE.md` ve `CITATION.cff` eklendi.
    - Varsayılan politika eşikliden hama çevrildi. Ham yönlendirme protokolün birincil politikasıdır. Eşik resmî ortalamaları düşürdü ve yayımlanan checkpoint'in eşiği doğrulamada eşitlikle seçilmişti (0,025, 0,01 ve 0'ın üçü de 1.722 doğrulama sorgusunun 1.220'si).
    - README model kartı olarak yazıldı: kullanım, eğitim, sonuçlar, sınırlılıklar ve kaynak bilgisi. Tez reposu gizli olduğu için README kendi kendine yeterlidir ve tez reposuna bağlantı vermez.
    - Ağırlıklar: E06'nın `arcc_B.pt` checkpoint'i (B kolu, ARC dışarıda, 15 veri kümesinin 11.481 sorgusu; SHA-256 `8de1d26d…`) `tools/export_adapter.py` ile `adapter.safetensors` (165.012 parametre; SHA-256 `6273d478…`) ve `router_config.json` dosyalarına dönüştürüldü. Seçilen epoch 15, eşik 0,025, geri dönüş modeli Qwen3-8B.
    - Commit `33f02fe` (16:20:12). Bu commit temiz yeniden çalıştırmadan önce, ilk çalıştırmanın checkpoint'inden hazırlandı. Yeniden çalıştırmadaki `arcc_B.pt` aynı SHA-256 özetini verdi (`training_info.json`, `router_config.json`).
16. `v1.0.0` etiketi (açıklamalı, 16:34:50) ve GitHub sürümü v1.0.0 (16:35:09) yayımlandı. Depoya konular eklendi: `laya`, `llm-routing`, `lora`, `model-routing`, `modernbert`.

## Yayın doğrulaması

17. Temiz bir v1.0.0 klonunda paketin birim testleri geçti ve kısa bir deneme çalıştırması (smoke test) yapıldı. Bu iki kontrolün log dosyası yoktur.
18. `release_check.py` yazıldı ve `96db2b0`'da commit'lendi (16:50:29). Betik, paketi `%TEMP%\mi_verify\Mini-Intelligence` altındaki temiz v1.0.0 klonundan kurmadan yükledi ve 1.172 ARC sorgusunda altı modda çalıştırdı (16:50:43–16:58:34). Sonuçlar `7aef592`'de commit'lendi (16:59:13).
    - 14 kimlik kontrolünün hepsi geçti.
    - Deneyin batch düzeninde paket kayıtlı olasılıkları en fazla 3,6e-07 farkla yeniden üretti; ham %93,69, eşikli %93,52. İkinci çalıştırma bit düzeyinde aynıydı.
    - Batch 1, 1.172 sorgunun 34'ünde ham, 45'inde eşikli seçimi değiştirdi. CPU float32'de bu sayılar 38 ve 46'ydı. En büyük olasılık farkı yaklaşık 0,1'di. Yönlendirilmiş doğruluk bütün modlarda %93,52–%93,77 arasında kaldı.
19. Genel README'deki sayısal duyarlılık cümleleri, 269 ARC sorgusunda elle yapılmış önceki bir kontrolden geliyordu. `Mini-Intelligence` deposunun `main` dalında `08ba723` commit'iyle (17:00:51) tam ARC kümesinin sayılarıyla düzeltildi. Sürüm notlarına bir düzeltme paragrafı eklendi. Kod, ağırlıklar ve `v1.0.0` etiketi değişmedi.

## Dokümantasyon

20. README'nin gerektirdiği türetilmiş sayılar için `posthoc_analysis.py` yazıldı. Çıktılarını repo dışındaki geçici bir klasöre yazan bir deneme çalıştırmasıyla tablo biçimi düzeltildi. Betik `446db82`'de commit'lendi (17:09:36), temiz ağaçtan çalıştırıldı (yaklaşık 0,1 sn) ve çıktıları `0518e8b`'de commit'lendi (17:09:54). İkinci çalıştırma bayt bayt aynı çıktıyı verdi.
21. E06 README'si (kısa sonuç, amaç, kurulum, yöntem, kayıt notları, sonuçlar, bulgular, hız, sınırlılıklar, yayın, dosyalar, yeniden çalıştırma), bu günlük, `thesis/EXPERIMENTS.md` ve üst README güncellendi. Protokol ve protokol değişikliği bölümleri değiştirilmedi.
22. Belgeler kontrol edilirken genel README'deki "LiveCodeBench'te Brier skoru sabit bir öncülden iyi değildi" cümlesinin E06 dosyalarında bir hesaba dayanmadığı görüldü. Cümle `Mini-Intelligence` deposunun `main` dalında `134b942` commit'iyle `results/posthoc_tables.md`'deki kayıtlı değerlerle değiştirildi: resmî bölmelerde Brier 0,198 ve log kaybı 0,575; LiveCodeBench'te 0,241 ve 0,718. Bu README, `thesis/EXPERIMENTS.md` ve bu günlük buna göre güncellendi.
23. E06 dalı GitHub'a push'landı ve `main` dalı E06'ya ileri sarıldı (fast-forward).
24. Kullanıcı, Claude'un `Mini-Intelligence` deposunda katkıda bulunan olarak görünmemesini istedi. Üç commit mesajının sonundaki `Co-Authored-By: Claude …` satırı `git filter-branch --msg-filter` ile silindi; yazar, tarih ve dosya içerikleri korundu (tree özetleri aynı). `v1.0.0` etiketi aynı mesaj ve tarihle yeni commit'e taşındı. `main` ve etiket `--force-with-lease` ile push'landı; GitHub sürüm sayfası etikete bağlı kaldı. Eski → yeni commit: `33f02fe` → `14623fc`, `08ba723` → `32734cd`, `134b942` → `fc8f252`. GitHub API'deki katkıda bulunanlar listesinde yalnız `yahya308` kaldı.
