# E04 sonuçları

## Beş bölmenin ortalaması

| Yöntem | Sample-Avg ± SS | Dataset-Avg | Δ E03 tek kategori (puan) | Δ E03 ana (puan) |
|---|---:|---:|---:|---:|
| E04-A | 67.69% ± 0.77 puan | 68.47% | +0.00 | +0.29 |
| E04-B | 67.46% ± 0.90 puan | 68.55% | -0.23 | +0.06 |
| E04-C | 67.45% ± 0.83 puan | 68.59% | -0.24 | +0.05 |
| E03 · tek kategori | 67.69% ± 0.77 puan | 68.47% | +0.00 | +0.29 |
| E03 · ana sonuç | 67.40% ± 0.73 puan | 68.51% | -0.29 | +0.00 |

## Bölme bazında Sample-Avg

| Seed | Eğitim | Test | E04-A | E04-B | E04-C | E03 · tek kategori | E03 · ana sonuç |
|---|---:|---:|---:|---:|---:|---:|---:|
| 42 | 8031 | 3450 | 67.73% | 67.21% | 67.18% | 67.73% | 67.00% |
| 999 | 8031 | 3450 | 66.71% | 66.14% | 66.25% | 66.71% | 66.54% |
| 2024 | 8031 | 3450 | 67.97% | 67.86% | 67.85% | 67.97% | 67.74% |
| 2025 | 8033 | 3448 | 67.09% | 67.19% | 67.19% | 67.09% | 67.04% |
| 3407 | 8032 | 3449 | 68.94% | 68.89% | 68.76% | 68.94% | 68.65% |

## Eşleştirilmiş bootstrap

Her bölmede 2.000 yeniden örnekleme ile %95 güven aralığı hesaplandı.

| Karşılaştırma | Fark (puan) | GA > 0 olan bölme | GA < 0 olan bölme |
|---|---:|---:|---:|
| E04-A − E03 · tek kategori | +0.00 | 0/5 | 0/5 |
| E04-A − E03 · ana sonuç | +0.29 | 0/5 | 0/5 |
| E04-B − E03 · tek kategori | -0.23 | 0/5 | 0/5 |
| E04-B − E03 · ana sonuç | +0.06 | 0/5 | 0/5 |
| E04-C − E03 · tek kategori | -0.24 | 0/5 | 0/5 |
| E04-C − E03 · ana sonuç | +0.05 | 0/5 | 0/5 |
| E04-C − E04-B | -0.01 | 0/5 | 0/5 |

## Seçilen modeller

Her yöntemin paydası 51741 seçimdir. Her bölmenin her test sorgusu üç seçenek sırasında ayrı ayrı sayılır.

| Model | E04-A | E04-B | E04-C |
|---|---:|---:|---:|
| Qwen3-8B | 23761 (45.92%) | 32746 (63.29%) | 33479 (64.70%) |
| GLM-Z1-9B-0414 | 9834 (19.01%) | 4713 (9.11%) | 4765 (9.21%) |
| glm-4-9b-chat | 7938 (15.34%) | 4778 (9.23%) | 4543 (8.78%) |
| DeepSeek-R1-0528-Qwen3-8B | 7154 (13.83%) | 7408 (14.32%) | 7109 (13.74%) |
| NVIDIA-Nemotron-Nano-9B-v2 | 2489 (4.81%) | 1934 (3.74%) | 1663 (3.21%) |
| gemma-2-9b-it | 565 (1.09%) | 61 (0.12%) | 77 (0.15%) |
| DeepHermes-3-Llama-3-8B-Preview | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| DeepSeek-R1-Distill-Qwen-7B | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| Fin-R1 | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| Intern-S1-mini | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| Llama-3.1-8B-Instruct | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| Llama-3.1-8B-UltraMedical | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| Llama-3.1-Nemotron-Nano-8B-v1 | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| MiMo-7B-RL-0530 | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| MiniCPM4.1-8B | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| OpenThinker3-7B | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| Qwen2.5-Coder-7B-Instruct | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| cogito-v1-preview-llama-8B | 0 (0.00%) | 101 (0.20%) | 105 (0.20%) |
| granite-3.3-8b-instruct | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| internlm3-8b-instruct | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
