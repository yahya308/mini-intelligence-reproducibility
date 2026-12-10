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
