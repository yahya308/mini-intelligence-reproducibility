# E05 sonuçları

## Beş bölmenin ortalaması

| Yöntem | Sample-Avg | Dataset-Avg | Sample-Avg SS (puan) |
|---|---:|---:|---:|
| A · baş, kategori (E04-A) | 67.69% | 68.47% | 0.77 |
| B · baş, kategori × zorluk | 68.11% | 69.22% | 0.81 |
| C · baş+son, kategori | 67.65% | 68.17% | 0.74 |
| D · baş+son, kategori × zorluk (ana) | 68.25% | 69.24% | 0.81 |
| Best Single (eğitim) | 66.72% | 68.01% | 0.87 |
| kNN · baş | 69.31% | 70.57% | 0.51 |
| kNN · baş+son | 69.03% | 70.33% | 0.42 |

A ve B sorgunun ilk 423 tokenını kullanır. C ve D ilk 211 ve son 212 tokenı kullanır. A ve C kategoriye, B ve D kategori ve zorluğa göre seçim yapar. Ana yöntem D'dir. A'nın her seçimi E04-A'nın kayıtlı seçimiyle birebir aynıdır (her bölme ve seçenek sırası için doğrulandı).

## Bölme bazında Sample-Avg

| Seed | Eğitim | Test | A | B | C | D | best_single | knn_prefix | knn_headtail |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 42 | 8031 | 3450 | 67.73% | 67.55% | 67.57% | 67.70% | 66.23% | 68.67% | 68.87% |
| 999 | 8031 | 3450 | 66.71% | 67.05% | 66.70% | 67.34% | 65.71% | 69.10% | 68.81% |
| 2024 | 8031 | 3450 | 67.97% | 68.63% | 68.08% | 68.83% | 67.22% | 70.17% | 69.83% |
| 2025 | 8033 | 3448 | 67.09% | 67.98% | 67.10% | 67.85% | 66.27% | 69.52% | 69.03% |
| 3407 | 8032 | 3449 | 68.94% | 69.36% | 68.79% | 69.54% | 68.16% | 69.09% | 68.63% |

## Eşleştirilmiş farklar ve değişen kararlar

Güven aralıkları bölme başına 2.000 eşleştirilmiş sorgu örneklemiyle hesaplanır. Model değişimleri her sorguda üç seçenek sırası için ayrı sayılır.

### Sample-Avg

| Kıyas | Δ Sample-Avg (puan) | GA > 0 | GA < 0 | Değişim | Kazanım | Kayıp | Eşit |
|---|---:|---:|---:|---:|---:|---:|---:|
| D-A | +0.56 | 2024, 2025 | — | 16835 | 1933 | 1642 | 13260 |
| B-A | +0.43 | 2024, 2025 | — | 14188 | 1646 | 1426 | 11116 |
| D-C | +0.60 | 999, 2024, 2025, 3407 | — | 14676 | 1802 | 1489 | 11385 |
| C-A | -0.04 | — | — | 6874 | 632 | 654 | 5588 |
| D-B | +0.14 | — | — | 12416 | 1263 | 1192 | 9961 |
| D-best_single | +1.53 | 42, 999, 2024, 2025, 3407 | — | 24736 | 2866 | 2073 | 19797 |
| D-knn_prefix | -1.06 | — | 999, 2024, 2025 | 38108 | 3815 | 4363 | 29930 |
| D-knn_headtail | -0.78 | — | 999 | 38281 | 3896 | 4300 | 30085 |

### Dataset-Avg

Dataset-Avg aralıkları için eşleştirilmiş farklar her veri kümesi içinde yeniden örneklenir; veri kümeleri eşit ağırlık alır.

| Kıyas | Δ Dataset-Avg (puan) | GA > 0 | GA < 0 |
|---|---:|---:|---:|
| D-A | +0.78 | 2024 | — |
| B-A | +0.76 | 3407 | — |
| D-C | +1.07 | 999, 2024, 2025, 3407 | — |
| C-A | -0.29 | — | — |
| D-B | +0.02 | — | — |
| D-best_single | +1.23 | 2025 | — |
| D-knn_prefix | -1.33 | — | — |
| D-knn_headtail | -1.09 | — | — |

## Kategori ortalamasına verilen ağırlık

Seçim her bölmenin eğitim sorgularında, aynı promptları aynı katta tutan beş katlı çapraz doğrulamayla yapılır. Değerler üç seçenek sırası ve beş kat üzerinden havuzlanmış ortalama sorgu başarısıdır. Eşitlikte kategori ortalamasına daha çok ağırlık veren değer seçilir. `category_only` sonsuz sözde gözlemdir; bu durumda B = A ve D = C olur.

| Seed | Görünüm | Seçilen | category_only | 300 | 100 | 30 | 0 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 42 | Baş (423) | 30 | 68.078% | 68.700% | 68.825% | 68.920% | 68.912% |
| 42 | Baş+son (211+212) | 30 | 68.061% | 68.418% | 68.891% | 68.929% | 68.887% |
| 999 | Baş (423) | 30 | 68.617% | 69.020% | 69.124% | 69.169% | 69.161% |
| 999 | Baş+son (211+212) | 30 | 68.534% | 68.891% | 69.302% | 69.348% | 69.340% |
| 2024 | Baş (423) | 100 | 68.389% | 68.277% | 68.518% | 68.368% | 68.348% |
| 2024 | Baş+son (211+212) | 100 | 68.298% | 68.385% | 68.676% | 68.547% | 68.539% |
| 2025 | Baş (423) | 100 | 68.289% | 68.721% | 68.762% | 68.712% | 68.658% |
| 2025 | Baş+son (211+212) | 0 | 68.256% | 68.762% | 68.932% | 68.978% | 68.982% |
| 3407 | Baş (423) | 100 | 67.704% | 68.227% | 68.414% | 68.194% | 68.144% |
| 3407 | Baş+son (211+212) | 100 | 67.717% | 68.127% | 68.422% | 68.372% | 68.215% |

## Zorluk düzeyine göre

Laya'nın tahmin ettiği zorluk düzeyine göre test kararları. Beş bölme ve üç seçenek sırası toplanır. Ortalama aday başarısı 20 modelin o sorulardaki ortalama doğruluğudur. Kategori sütunu A veya C'nin, kategori × zorluk sütunu B veya D'nin başarısıdır.

| Görünüm | Zorluk | Karar | Pay | Ort. aday başarısı | Kategori | Kategori × zorluk | Δ (puan) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baş (423) | kolay | 9379 | 18.13% | 48.68% | 59.70% | 61.88% | +2.19 |
| Baş (423) | orta | 16280 | 31.46% | 53.35% | 68.97% | 69.03% | +0.06 |
| Baş (423) | zor | 26082 | 50.41% | 46.59% | 69.76% | 69.78% | +0.02 |
| Baş+son (211+212) | kolay | 9745 | 18.83% | 48.93% | 60.07% | 62.38% | +2.31 |
| Baş+son (211+212) | orta | 16886 | 32.64% | 51.41% | 68.13% | 68.28% | +0.15 |
| Baş+son (211+212) | zor | 25110 | 48.53% | 47.61% | 70.26% | 70.51% | +0.25 |

## Seçilen modeller

Her kolun paydası 51741 karardır (beş bölmenin test sorguları × üç seçenek sırası). Yalnız en az bir kolda seçilen modeller gösterilir.

| Model | A | B | C | D |
|---|---:|---:|---:|---:|
| Qwen3-8B | 23761 (45.92%) | 25060 (48.43%) | 25293 (48.88%) | 27005 (52.19%) |
| DeepSeek-R1-0528-Qwen3-8B | 7154 (13.83%) | 8937 (17.27%) | 6942 (13.42%) | 8470 (16.37%) |
| GLM-Z1-9B-0414 | 9834 (19.01%) | 4741 (9.16%) | 10934 (21.13%) | 6146 (11.88%) |
| glm-4-9b-chat | 7938 (15.34%) | 4297 (8.30%) | 7548 (14.59%) | 3864 (7.47%) |
| Qwen2.5-Coder-7B-Instruct | 0 (0.00%) | 2782 (5.38%) | 0 (0.00%) | 2709 (5.24%) |
| cogito-v1-preview-llama-8B | 0 (0.00%) | 2715 (5.25%) | 0 (0.00%) | 1918 (3.71%) |
| NVIDIA-Nemotron-Nano-9B-v2 | 2489 (4.81%) | 2828 (5.47%) | 444 (0.86%) | 1165 (2.25%) |
| gemma-2-9b-it | 565 (1.09%) | 381 (0.74%) | 580 (1.12%) | 290 (0.56%) |
| MiniCPM4.1-8B | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 94 (0.18%) |
| Fin-R1 | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 47 (0.09%) |
| Intern-S1-mini | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 33 (0.06%) |
