# E05 ek analizleri (`posthoc_analysis.py`)

Bu dosya `posthoc_analysis.py` ile kayıtlı E05 dosyalarından üretilir. Yeni Laya veya model çalıştırması yoktur. Bölümler README'deki sırayı izler. Sayıların ham değerleri `posthoc_summary.json` içindedir. Girdi dosyalarının SHA-256 özetleri en sondadır.

## 1. Amaç ve Kurulum

|  | Değer |
|---|---:|
| Sorgu | 11.481 |
| 423 tokendan uzun sorgu | 4.004 (%34,88) |
| E03 `run_info.json` kesilen sorgu oranı | %34,875 |
| Eğitim sorgusu (bölme başına) | 8.031–8.033 |
| Test sorgusu (bölme başına) | 3.448–3.450 |
| Beş bölmede test sorgusu | 17.247 |
| Beş bölmede karar (× 3 sıra) | 51.741 |

## 2. Kayıt notları

### Commit ve çalıştırma zamanları

| Commit | Kısa özet | Commit zamanı |
|---|---:|---:|
| protocol | `b646624` | 2026-11-18T19:50:16+03:00 |
| inference_code | `e371972` | 2026-11-18T19:51:17+03:00 |
| evaluation_code | `acc65cb` | 2026-11-18T23:04:02+03:00 |
| results | `44f3ef6` | 2026-11-18T23:07:23+03:00 |

| Çalıştırma | UTC | UTC+3 |
|---|---:|---:|
| inference | 2026-11-18T16:51:33.343399+00:00 | 2026-11-18T19:51:33.343399+03:00 |
| inference_finished | 2026-11-18T17:03:25.397994+00:00 | 2026-11-18T20:03:25.397994+03:00 |
| evaluate | 2026-11-18T20:04:12.382796+00:00 | 2026-11-18T23:04:12.382796+03:00 |
| evaluate_secondary | 2026-11-18T20:05:08.161664+00:00 | 2026-11-18T23:05:08.161664+03:00 |

- Laya/kNN kodu commit'i Laya çıkarımından önce: evet.

- Değerlendirme kodu commit'i `evaluate.py`'den önce: evet; `evaluate_secondary.py`'den önce: evet.

### Kodun Git geçmişi (dosyayı değiştiren commit'ler, yeniden eskiye)

| Dosya | Commit'ler |
|---|---:|
| `run.py` | `acc65cb`, `e371972` |
| `knn_baseline.py` | `e371972` |
| `evaluate.py` | `acc65cb` |
| `evaluate_secondary.py` | `acc65cb` |
| `routing.py` | `acc65cb` |

### Özet kontrolleri

- `inference_info.json`'daki `run.py` özeti `d95219b1…`. `acc65cb`'deki `run.py` ile aynı: evet; `e371972`'deki ile aynı: hayır; çalışma ağacındaki ile aynı: evet.

- `run_info.json`'daki `knn_baseline.py` özeti `e371972`'deki dosyayla aynı: evet.

- Üç çalıştırma bilgisindeki (`run_info.json`, `secondary_run_info.json`, `inference_info.json`) 42 özet çalışma ağacıyla karşılaştırıldı. Farklı olan: 0.

## 3. Sonuçlar

### kNN · baş − A (`knn_summary.json`)

Beş bölmenin ortalaması +1,62 puan. Aralığı sıfırın üstünde olan bölmeler: 999, 2024, 2025. Altında olan: —.

### Seçilen modellerde pay değişimi (`summary.json`)

| Model | A | B | B / A | C | D | D / C |
|---|---:|---:|---:|---:|---:|---:|
| GLM-Z1-9B-0414 | %19,01 | %9,16 | 0,48 | %21,13 | %11,88 | 0,56 |
| glm-4-9b-chat | %15,34 | %8,30 | 0,54 | %14,59 | %7,47 | 0,51 |
| Qwen2.5-Coder-7B-Instruct | %0,00 | %5,38 | — | %0,00 | %5,24 | — |
| cogito-v1-preview-llama-8B | %0,00 | %5,25 | — | %0,00 | %3,71 | — |

## Ek analiz A. Zorluk cevabının seçenek sırasına duyarlılığı

Kaynak: `artifacts/e05_laya_predictions.csv`, 11.481 sorgunun tamamı.

| Görünüm | Sıra (seçenek dizilimi) | kolay | orta | zor |
|---|---:|---:|---:|---:|
| Baş | 0 (easy, medium, hard) | %14,96 | %43,75 | %41,29 |
| Baş | 1 (medium, hard, easy) | %21,92 | %6,76 | %71,32 |
| Baş | 2 (hard, easy, medium) | %17,49 | %44,09 | %38,42 |
| Baş+son | 0 (easy, medium, hard) | %16,12 | %44,95 | %38,93 |
| Baş+son | 1 (medium, hard, easy) | %22,70 | %6,12 | %71,18 |
| Baş+son | 2 (hard, easy, medium) | %17,93 | %47,30 | %34,77 |

| Görünüm | Üç sıranın aynı zorluk etiketini verdiği sorgu |
|---|---:|
| Baş | %47,94 |
| Baş+son | %44,26 |

| Sıra | Baş ile baş+son'un kategori etiketi farklı |
|---|---:|
| 0 | %7,46 |
| 1 | %6,94 |
| 2 | %5,01 |

- Sıra 1'de "zor" payı: baş %71,32, baş+son %71,18. "Orta" payı: baş %6,76, baş+son %6,12.

- Sıra 0 ve 2'de "zor" payı %34,77–%41,29.

- Kategori etiketinin görünümler arasında değiştiği sorgu oranı %5,01–%7,46.

## Ek analiz B. Düşük destekli hücreler

Kaynak: `results/learned_cells.csv`, `artifacts/e05_laya_predictions.csv`, E03'ün bölme anahtarları. Her bölme, görünüm ve sırada 24 hücre (8 kategori × 3 zorluk) vardır. "Düşük destek": 30'dan az eğitim sorgusu.

| Görünüm | Sıra | Düşük destekli hücre | Bu hücrelere düşen test kararı | Pay |
|---|---:|---:|---:|---:|
| Baş | 0 | 30 / 120 | 70 / 17.247 | %0,41 |
| Baş | 1 | 40 / 120 | 204 / 17.247 | %1,18 |
| Baş | 2 | 30 / 120 | 54 / 17.247 | %0,31 |
| Baş+son | 0 | 30 / 120 | 29 / 17.247 | %0,17 |
| Baş+son | 1 | 41 / 120 | 177 / 17.247 | %1,03 |
| Baş+son | 2 | 30 / 120 | 48 / 17.247 | %0,28 |

- `general` hücreleri: 90; 30'un altında kalan: 85.

| Görünüm | `general` etiketi, sıra 0 | sıra 1 | sıra 2 |
|---|---:|---:|---:|
| Baş | 48 | 87 | 24 |
| Baş+son | 13 | 35 | 15 |

## Ek analiz C. "Kolay" etiketi hangi sorgulara gidiyor?

Kaynak: `artifacts/e05_laya_predictions.csv` (bütün sorgular), `results/learned_cells.csv`, `artifacts/test_routes.csv.gz`, `results/per_difficulty.csv`.

### Kolay etiketli sorgular (11.481 sorgunun tamamı)

| Görünüm | Sıra | Kolay | En çok gelen veri kümeleri | mbpp + meld + emorynlp payı | `code` × kolay | `code` × kolay: veri kümeleri |
|---|---:|---:|---:|---:|---:|---:|
| Baş | 0 | 1.718 | mbpp 614, meld 384, emorynlp 220, korbench 130 | %70,90 | 508 | mbpp 445, humaneval 34, livecodebench 27 |
| Baş | 1 | 2.517 | meld 970, mbpp 697, emorynlp 387, math500 126 | %81,61 | 505 | mbpp 431, humaneval 43, livecodebench 29 |
| Baş | 2 | 2.008 | mbpp 586, meld 502, math500 302, korbench 158 | %60,06 | 366 | mbpp 296, livecodebench 44, humaneval 25 |
| Baş+son | 0 | 1.851 | mbpp 614, meld 392, emorynlp 257, korbench 223 | %68,23 | 516 | mbpp 445, humaneval 37, livecodebench 30 |
| Baş+son | 1 | 2.606 | meld 974, mbpp 697, emorynlp 404, math500 124 | %79,62 | 515 | mbpp 431, humaneval 41, livecodebench 41 |
| Baş+son | 2 | 2.058 | mbpp 586, meld 502, math500 301, korbench 293 | %58,02 | 385 | mbpp 296, livecodebench 64, humaneval 23 |

### `code` × kolay hücresinin seçtiği model (`learned_cells.csv`)

Kategori × zorluk tablosu (B ve D, seçilen $\lambda$) ve yalnız kategori tablosu (A ve C). Her görünümde 5 bölme × 3 sıra = 15 tablo.

| Görünüm | Qwen2.5-Coder seçen tablo | Kategori × zorluk tablosunun seçimi | Yalnız kategori tablosunun seçimi | Eğitim desteği |
|---|---:|---:|---:|---:|
| Baş | 15 / 15 | Qwen2.5-Coder-7B-Instruct (15) | GLM-Z1-9B-0414 (14), Qwen3-8B (1) | 251–366 |
| Baş+son | 15 / 15 | Qwen2.5-Coder-7B-Instruct (15) | GLM-Z1-9B-0414 (10), Qwen3-8B (5) | 266–371 |

### Veri kümesine göre Qwen2.5-Coder ve cogito payı (test kararları, 5 bölme × 3 sıra)

| Veri kümesi | Qwen2.5-Coder · B | Qwen2.5-Coder · D | cogito · B | cogito · D |
|---|---:|---:|---:|---:|
| aime | %0,00 | %0,00 | %0,00 | %0,00 |
| bbh | %0,00 | %0,00 | %0,00 | %0,00 |
| emorynlp | %8,19 | %5,19 | %21,64 | %17,37 |
| finqa | %0,00 | %0,00 | %0,00 | %0,00 |
| gpqa | %0,22 | %0,67 | %0,00 | %0,00 |
| humaneval | %24,00 | %23,60 | %0,00 | %0,00 |
| kandk | %0,00 | %0,00 | %0,00 | %0,00 |
| korbench | %0,00 | %0,09 | %0,00 | %0,02 |
| livecodebench | %2,61 | %4,25 | %0,00 | %0,00 |
| math500 | %0,00 | %0,00 | %0,00 | %0,00 |
| mathbench | %0,00 | %0,00 | %0,00 | %0,00 |
| mbpp | %38,79 | %38,77 | %0,07 | %0,05 |
| medqa | %0,00 | %0,00 | %0,00 | %0,00 |
| meld | %9,19 | %8,11 | %36,63 | %24,68 |
| mmlupro | %0,09 | %0,04 | %0,00 | %0,00 |

### Sıra bazında ortalama aday başarısı ve kolay kararlardaki kazanç (`per_difficulty.csv`)

Kazanç: kategori × zorluk (B veya D) − kategori (A veya C), kolay etiketli test kararlarında.

| Görünüm | Sıra | Ort. aday başarısı: kolay / orta / zor | Kolay kararlarda Δ (puan) |
|---|---:|---:|---:|
| Baş | 0 | %47,27 / %53,23 / %45,42 | +3,85 |
| Baş | 1 | %47,89 / %63,15 / %48,18 | +1,89 |
| Baş | 2 | %50,88 / %52,02 / %44,90 | +1,13 |
| Baş+son | 0 | %46,96 / %50,97 / %47,83 | +4,09 |
| Baş+son | 1 | %49,20 / %62,87 / %47,93 | +1,70 |
| Baş+son | 2 | %50,33 / %50,40 / %46,70 | +1,50 |

- Altı görünüm–sıra birleşiminin hepsinde kolay < orta (ort. aday başarısı): evet.

- Altı birleşimin hepsinde kolay kararlardaki kazanç pozitif: evet.

## Ek analiz D. Veri kümesi bazında Sample-Avg (5 bölmenin ortalaması, %)

Kaynak: `results/per_dataset.csv` ve karışım için `artifacts/hybrid_scores.csv.gz`.

| Veri kümesi | Test sorgusu (ort.) | A | D | D − A | kNN · baş | Karışım · kat. × zor. | Best Single |
|---|---:|---:|---:|---:|---:|---:|---:|
| aime | 18 | 65,56 | 65,56 | 0,00 | 70,00 | 66,30 | 73,33 |
| bbh | 324 | 83,77 | 85,35 | +1,58 | 91,05 | 90,95 | 83,83 |
| emorynlp | 209,2 | 38,05 | 39,64 | +1,59 | 36,81 | 39,20 | 39,58 |
| finqa | 344,4 | 74,51 | 74,04 | −0,47 | 71,37 | 73,13 | 74,51 |
| gpqa | 60 | 54,78 | 56,44 | +1,67 | 55,67 | 55,89 | 54,00 |
| humaneval | 50 | 60,00 | 64,13 | +4,13 | 74,00 | 66,67 | 58,40 |
| kandk | 211 | 75,36 | 75,36 | 0,00 | 75,73 | 77,95 | 75,36 |
| korbench | 375,8 | 55,51 | 56,50 | +0,99 | 61,31 | 60,88 | 54,28 |
| livecodebench | 317 | 64,29 | 64,56 | +0,27 | 66,31 | 64,54 | 67,57 |
| math500 | 150 | 95,07 | 94,67 | −0,40 | 91,47 | 93,69 | 93,47 |
| mathbench | 45 | 94,81 | 94,96 | +0,15 | 93,33 | 94,81 | 92,89 |
| mbpp | 293 | 60,46 | 63,69 | +3,23 | 71,88 | 70,22 | 53,92 |
| medqa | 382 | 80,02 | 79,74 | −0,28 | 77,75 | 79,44 | 77,80 |
| meld | 370 | 55,28 | 54,47 | −0,81 | 53,08 | 53,17 | 53,51 |
| mmlupro | 300 | 69,53 | 69,53 | 0,00 | 68,80 | 70,31 | 67,73 |

Satırların ortalaması kayıtlı Dataset-Avg değerlerini verir (fark < 1e-12):

| Yöntem | Satırların ortalaması | Kayıtlı Dataset-Avg |
|---|---:|---:|
| A | %68,47 | %68,47 |
| D | %69,24 | %69,24 |
| knn_prefix | %70,57 | %70,57 |
| best_single | %68,01 | %68,01 |
| hybrid_difficulty | %70,48 | %70,48 |

D − A en yüksek üç veri kümesi: humaneval (+4,13), mbpp (+3,23), gpqa (+1,67). En düşük üç: math500 (−0,40), finqa (−0,47), meld (−0,81).

## Ek analiz E. LiveCodeBench aktarımında etiketler ve seçilen modeller

Kaynak: `artifacts/transfer_scores.csv.gz`, `artifacts/e05_laya_predictions.csv`, E01'in puan matrisi.

1.055 LiveCodeBench sorgusundan `code` etiketi alanlar:

| Görünüm | Sıra 0 | Sıra 1 | Sıra 2 |
|---|---:|---:|---:|
| Baş | 439 | 400 | 557 |
| Baş+son | 737 | 835 | 890 |

Diğer 14 veri kümesinin 10.426 sorgusunda `code` etiketi alanlar:

| Görünüm | Sıra | `code` etiketli sorgu | En çok gelen veri kümeleri |
|---|---:|---:|---:|
| Baş | 0 | 985 | mbpp 729, humaneval 144, korbench 50 |
| Baş | 1 | 863 | mbpp 619, humaneval 133, bbh 40 |
| Baş | 2 | 840 | mbpp 577, humaneval 146, mmlupro 53 |
| Baş+son | 0 | 920 | mbpp 728, humaneval 133, bbh 37 |
| Baş+son | 1 | 800 | mbpp 618, humaneval 123, bbh 22 |
| Baş+son | 2 | 834 | mbpp 577, humaneval 138, mmlupro 52 |

Aktarımda tablo kollarının kategori etiketine göre seçtiği model. Yalnız LiveCodeBench'te görülen etiketler; "—": o sırada bu etiket hiç verilmedi.

| Kol | Kategori | Sıra 0 | Sıra 1 | Sıra 2 |
|---|---:|---:|---:|---:|
| A (baş) | `code` | Qwen2.5-Coder-7B-Instruct | Qwen2.5-Coder-7B-Instruct | Qwen2.5-Coder-7B-Instruct |
| A (baş) | `emotion` | glm-4-9b-chat | — | — |
| A (baş) | `general` | Qwen3-8B | — | — |
| A (baş) | `logic` | Qwen3-8B | Qwen3-8B | Qwen3-8B |
| A (baş) | `math` | GLM-Z1-9B-0414 | GLM-Z1-9B-0414 | GLM-Z1-9B-0414 |
| C (baş+son) | `code` | Qwen2.5-Coder-7B-Instruct | Qwen2.5-Coder-7B-Instruct | Qwen2.5-Coder-7B-Instruct |
| C (baş+son) | `finance` | — | — | Qwen3-8B |
| C (baş+son) | `logic` | Qwen3-8B | Qwen3-8B | Qwen3-8B |
| C (baş+son) | `math` | GLM-Z1-9B-0414 | — | — |

- B'nin seçimleri A ile aynı: evet. D'nin seçimleri C ile aynı: evet.

- Her etiket tek bir modele gidiyor ve `code` → Qwen2.5-Coder, `logic` → Qwen3-8B, `math` → GLM-Z1-9B-0414 kuralı bütün kol ve sıralarda geçerli: evet.

Qwen2.5-Coder'ın karar payı (üç sıralı yöntemlerde 3 × 1.055 karar, kNN ve Best Single'da 1.055):

| Yöntem | Qwen2.5-Coder payı |
|---|---:|
| A | %44,11 |
| B | %44,11 |
| C | %77,79 |
| D | %77,79 |
| kNN · baş+son | %41,61 |
| Karışım · kat. | %49,54 |
| Karışım · kat. × zor. | %57,73 |
| Best Single | %0,00 |

C'nin üç sırada da Qwen2.5-Coder'a gönderdiği 707 sorguda doğru cevap oranı: Qwen2.5-Coder %24,75, Qwen3-8B %64,78.

## Ek analiz F. Eğitim sorgularında doğru model sayısı

Kaynak: `../01_strict_zero_shot/artifacts/per_query.csv` (20 modelin 0/1 puanları) ve E03'ün bölme anahtarları. Matrisin SHA-256 özeti `9824bd31…`; E05'in `score_matrix_sha256` değeriyle aynı (betik farklıysa durur).

| Seed | Eğitim sorgusu | Birden fazla model doğru | Tek model doğru | Hiçbir model doğru değil |
|---|---:|---:|---:|---:|
| 42 | 8.031 | 6.985 | 307 | 739 |
| 999 | 8.031 | 6.965 | 306 | 760 |
| 2024 | 8.031 | 6.938 | 303 | 790 |
| 2025 | 8.033 | 6.987 | 296 | 750 |
| 3407 | 8.032 | 6.949 | 317 | 766 |

## Ek analiz G. Ortalamalar arası farklar (eşleştirilmiş test yok)

| Fark | Sample-Avg (puan) | Dataset-Avg (puan) |
|---|---:|---:|
| Karışım · kat. × zor. − kNN · baş | +0,42 | −0,09 |
| kNN · baş+son − kNN · baş | −0,28 | — |
| kNN · baş − E03 tür kusursuz + tablo (%67,94) | +1,37 | — |
| Karışım · kat. × zor. − E03 veri kümesi kusursuz + tablo (%70,34) | −0,61 | — |
| Karışım · kat. × zor. − E03 Dataset Oracle (%71,30) | −1,57 | — |

- `knn_summary.json`'da kNN · baş+son − kNN · baş aralığı sıfırı dışarıda bırakan bölmeler: —.

## Hız ve kaynak kullanımı

Kaynak: `results/inference_info.json`; E03 için `../03_benchmark_informed/results/run_info.json`.

|  | Değer |
|---|---:|
| 6 Laya geçişinin toplam süresi | 677,69 sn (11,3 dk) |
| Bütün çalışma (başlangıç–bitiş) | 11 dk 52 sn (16:51:33–17:03:25 UTC) |
| Kategori sorusu, ms / sorgu (baş / baş+son) | 15,81 / 12,37 |
| Zorluk sorusu, ms / sorgu (baş / baş+son) | 11,51 / 11,65 |
| D'nin iki sorusu (baş+son) | 24,01 ms |
| Zorluk sorusunun eklediği süre | 11,51–11,65 ms |
| E03 kategori sorusu, sıra başına | 13,22–13,89 ms |

## Sınırlılıklar: SHA-256 özetleri ve satır sonları

`run_info.json`'daki 17 özet, çalışma ağacındaki dosya ve `44f3ef6` commit'indeki Git içeriği (`git cat-file blob`) ile karşılaştırıldı.

| Dosya | Çalışma ağacında CRLF | Çalışma ağacı = kayıtlı özet | Git içeriği = kayıtlı özet | CRLF → LF sonrası = Git içeriği |
|---|---:|---:|---:|---:|
| `thesis/experiments/05_difficulty_routing/evaluate.py` | hayır | evet | evet | evet |
| `thesis/experiments/05_difficulty_routing/routing.py` | hayır | evet | evet | evet |
| `thesis/experiments/05_difficulty_routing/bench_inputs.py` | hayır | evet | evet | evet |
| `thesis/experiments/05_difficulty_routing/input_design.py` | hayır | evet | evet | evet |
| `thesis/experiments/05_difficulty_routing/knn_baseline.py` | hayır | evet | evet | evet |
| `thesis/experiments/03_benchmark_informed/e03_design.py` | evet | evet | hayır | evet |
| `thesis/experiments/02_profile_assisted_zero_shot/e02_design.py` | evet | evet | hayır | evet |
| `thesis/shared/benchmark.py` | evet | evet | hayır | evet |
| `thesis/shared/metrics.py` | evet | evet | hayır | evet |
| `thesis/config/llmrouterbench_performance.yaml` | evet | evet | hayır | evet |
| `thesis/experiments/05_difficulty_routing/artifacts/e05_laya_predictions.csv` | hayır | evet | evet | evet |
| `thesis/experiments/05_difficulty_routing/artifacts/knn_scores.csv` | hayır | evet | evet | evet |
| `thesis/experiments/04_top_k_category_routing/artifacts/test_routes.csv` | hayır | evet | evet | evet |
| `thesis/experiments/05_difficulty_routing/results/inference_info.json` | evet | evet | hayır | evet |
| `thesis/experiments/05_difficulty_routing/results/knn_summary.json` | evet | evet | hayır | evet |
| `thesis/experiments/03_benchmark_informed/artifacts/e03_laya_types.csv` | evet | evet | hayır | evet |
| `thesis/experiments/03_benchmark_informed/artifacts/per_query_scores.csv` | evet | evet | hayır | evet |

- CRLF satır sonlu dosya: 9 / 17. Kayıtlı özeti Git içeriğinden farklı olan: 9 / 17.

## Girdi dosyaları (SHA-256, çalışma ağacındaki baytlar)

| Dosya | SHA-256 |
|---|---:|
| `thesis/experiments/05_difficulty_routing/artifacts/e05_laya_predictions.csv` | `0a114eb7424de40c7c4f2721ec85ce19a56a3471948890c439e329e000b460df` |
| `thesis/experiments/05_difficulty_routing/artifacts/test_routes.csv.gz` | `66c8e9d64672201e221812ea1f1afeb3f7ca8f657ba412ca253a440c9fbe0316` |
| `thesis/experiments/05_difficulty_routing/artifacts/hybrid_scores.csv.gz` | `7deffd8a475c9f4c3772035a80cda51c88dcfe2b3c64a7784a6379cbd73f3265` |
| `thesis/experiments/05_difficulty_routing/artifacts/transfer_scores.csv.gz` | `a04bff190d0b367e654cbcc885390aef2c57cb2051a577861115ef8a8cb43cba` |
| `thesis/experiments/05_difficulty_routing/results/summary.json` | `e5fea9c9428088fc79d6788ff244a3e4eab287d4ce9063c77d80a70a7dd93a4e` |
| `thesis/experiments/05_difficulty_routing/results/secondary_summary.json` | `918839e477c6ee2eeb258b20b4b0d89ccdc7cc6635189230411ebf11969b8f23` |
| `thesis/experiments/05_difficulty_routing/results/knn_summary.json` | `ad804c85c8a7ef55dcaceba3f0dba1149a17a83b1820bc5d74f21a188819ecda` |
| `thesis/experiments/05_difficulty_routing/results/inference_info.json` | `0166221171b967ec00d62d7ef4f8282f4ac9eaa28c961cea3455844c6b678b6e` |
| `thesis/experiments/05_difficulty_routing/results/run_info.json` | `dc46c3530c7bf08a2f6a85b2a76c72203af7c4e092cdf8d324d0b885795fae64` |
| `thesis/experiments/05_difficulty_routing/results/secondary_run_info.json` | `fc71bb7cfdf87146abf2d8e92d1e825ca7bc063a167747c6def1c354b48e00f8` |
| `thesis/experiments/05_difficulty_routing/results/learned_cells.csv` | `9e0abb50c1cdc1865c782c9285fc7545ede08b44631a41ba49bc0b9f09e89004` |
| `thesis/experiments/05_difficulty_routing/results/per_dataset.csv` | `7add873fa17d25de8f90b1ebe1fe5dc643c9d6f11559e18648b46f90c3fc3db1` |
| `thesis/experiments/05_difficulty_routing/results/per_difficulty.csv` | `d20800901d81936ba4e85bf7e116771fef6b854b1130188263116a44c621c384` |
| `thesis/experiments/01_strict_zero_shot/artifacts/per_query.csv` | `405e928a83b518b9dd90b2a57bf3f9eae2d961798d479993b30067f42eb26a88` |
| `thesis/experiments/03_benchmark_informed/artifacts/e03_laya_types.csv` | `571eef83072fd3880b201c633353d9d59067217022a00ac50e97a1e9f68f3b8e` |
| `thesis/experiments/03_benchmark_informed/artifacts/per_query_scores.csv` | `098a45d8ca5a43fc4c177476c3353b0cef6dfaf5c204077a3e9ffb14b0f297a7` |
| `thesis/experiments/03_benchmark_informed/results/summary.json` | `d51113d81aa63d9265b5ba3e62a912ede7c6306ae16a34ce525d4522a6fae6be` |
| `thesis/experiments/03_benchmark_informed/results/run_info.json` | `28617dd87e2f853c54f7dce3084f9ba17565045070e6cdb7c77245471f68c5fb` |
