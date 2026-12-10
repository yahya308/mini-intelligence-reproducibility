# E04 sonuçları · ağırlıklı eğitim ve yönlendirme

## Beş bölmenin ortalaması

| Yöntem | Sample-Avg ± SS | Dataset-Avg | Δ E03 tek kategori (puan) | Δ E03 ana (puan) |
|---|---:|---:|---:|---:|
| E04-A | 67.69% ± 0.77 puan | 68.47% | +0.00 | +0.29 |
| E04-B | 67.22% ± 0.96 puan | 68.37% | -0.47 | -0.18 |
| E04-C | 67.18% ± 0.94 puan | 68.36% | -0.51 | -0.21 |
| E03 · tek kategori | 67.69% ± 0.77 puan | 68.47% | +0.00 | +0.29 |
| E03 · ana sonuç | 67.40% ± 0.73 puan | 68.51% | -0.29 | +0.00 |

## Önceki E04 ile karşılaştırma

| Yöntem | Arşiv Sample-Avg | Güncel Sample-Avg | Δ (puan) | Arşiv Dataset-Avg | Güncel Dataset-Avg | Δ (puan) |
|---|---:|---:|---:|---:|---:|---:|
| E04-A | 67.69% | 67.69% | +0.00 | 68.47% | 68.47% | +0.00 |
| E04-B | 67.46% | 67.22% | -0.24 | 68.55% | 68.37% | -0.18 |
| E04-C | 67.45% | 67.18% | -0.26 | 68.59% | 68.36% | -0.23 |

## Bölme bazında Sample-Avg

| Seed | Eğitim | Test | E04-A | E04-B | E04-C | E03 · tek kategori | E03 · ana sonuç |
|---|---:|---:|---:|---:|---:|---:|---:|
| 42 | 8031 | 3450 | 67.73% | 66.99% | 66.97% | 67.73% | 67.00% |
| 999 | 8031 | 3450 | 66.71% | 65.72% | 65.72% | 66.71% | 66.54% |
| 2024 | 8031 | 3450 | 67.97% | 67.58% | 67.48% | 67.97% | 67.74% |
| 2025 | 8033 | 3448 | 67.09% | 67.12% | 67.11% | 67.09% | 67.04% |
| 3407 | 8032 | 3449 | 68.94% | 68.68% | 68.64% | 68.94% | 68.65% |

## Eşleştirilmiş bootstrap

Her bölmede 2.000 yeniden örnekleme ile %95 güven aralığı hesaplandı. Dataset-Avg için eşleştirilmiş farklar her veri kümesi içinde yeniden örneklendi.

### Sample-Avg

| Karşılaştırma | Fark (puan) | GA > 0 olan seed’ler | GA < 0 olan seed’ler |
|---|---:|---:|---:|
| E04-A − E03 · tek kategori | +0.00 | — | — |
| E04-A − E03 · ana sonuç | +0.29 | — | — |
| E04-A · güncel − arşiv | +0.00 | — | — |
| E04-B − E03 · tek kategori | -0.47 | — | 999 |
| E04-B − E03 · ana sonuç | -0.18 | — | 999 |
| E04-B · güncel − arşiv | -0.24 | — | 999 |
| E04-C − E03 · tek kategori | -0.51 | — | 999 |
| E04-C − E03 · ana sonuç | -0.21 | — | 999 |
| E04-C · güncel − arşiv | -0.26 | — | 999, 2024 |
| E04-C − E04-B | -0.03 | — | — |

### Dataset-Avg

| Karşılaştırma | Fark (puan) | GA > 0 olan seed’ler | GA < 0 olan seed’ler |
|---|---:|---:|---:|
| E04-A − E03 · tek kategori | +0.00 | — | — |
| E04-A − E03 · ana sonuç | -0.05 | — | — |
| E04-A · güncel − arşiv | +0.00 | — | — |
| E04-B − E03 · tek kategori | -0.09 | — | — |
| E04-B − E03 · ana sonuç | -0.14 | — | 999 |
| E04-B · güncel − arşiv | -0.18 | — | 999 |
| E04-C − E03 · tek kategori | -0.10 | — | — |
| E04-C − E03 · ana sonuç | -0.15 | — | 999 |
| E04-C · güncel − arşiv | -0.23 | — | 999 |
| E04-C − E04-B | -0.01 | — | — |

## Seçilen modeller

Her yöntemin paydası 51741 seçimdir. Her bölmenin her test sorgusu üç seçenek sırasında ayrı ayrı sayılır.

| Model | E04-A | E04-B | E04-C |
|---|---:|---:|---:|
| Qwen3-8B | 23761 (45.92%) | 38193 (73.82%) | 39888 (77.09%) |
| GLM-Z1-9B-0414 | 9834 (19.01%) | 3473 (6.71%) | 3139 (6.07%) |
| glm-4-9b-chat | 7938 (15.34%) | 2899 (5.60%) | 2158 (4.17%) |
| DeepSeek-R1-0528-Qwen3-8B | 7154 (13.83%) | 6780 (13.10%) | 6242 (12.06%) |
| NVIDIA-Nemotron-Nano-9B-v2 | 2489 (4.81%) | 0 (0.00%) | 0 (0.00%) |
| gemma-2-9b-it | 565 (1.09%) | 0 (0.00%) | 0 (0.00%) |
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
| cogito-v1-preview-llama-8B | 0 (0.00%) | 396 (0.77%) | 314 (0.61%) |
| granite-3.3-8b-instruct | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| internlm3-8b-instruct | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
