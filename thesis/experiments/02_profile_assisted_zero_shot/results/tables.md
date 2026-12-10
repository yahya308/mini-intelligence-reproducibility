# E02 sonuc tablolari (evaluate.py tarafindan uretildi)

## Ana sonuclar

| Yontem | Tum sorgular (%) | Test, 5 seed (%) | Test Dataset-Avg (%) |
|---|---:|---:|---:|
| E01 Strict Zero-Shot (sadece ad) | 47.72 | 47.76 ± 0.32 | 44.70 |
| E02a Tur -> profil tablosu | 57.14 | 56.81 ± 0.40 | 58.08 |
| E02b Model basina evet/hayir | 50.30 | 50.03 ± 0.19 | 52.30 |
| Random Expected | 49.14 | 49.10 ± 0.49 | 48.22 |
| Best Single | 67.35 | 66.72 ± 0.87 | 68.01 |
| Dataset Oracle | 71.18 | 71.30 ± 0.60 | 73.74 |
| Query Oracle | 90.42 | 90.17 ± 0.50 | 91.64 |
| (Analiz) E02a, tur kusursuz bilinseydi | 57.08 | 56.96 ± 0.47 | 58.52 |

## Paired bootstrap farklari (tum sorgular, puan)

| Karsilastirma | Fark | %95 GA |
|---|---:|---:|
| e02a_task_type_profiles_minus_random_expected | +8.00 | [+7.54, +8.45] |
| e02a_task_type_profiles_minus_e01_strict_zero_shot | +9.42 | [+8.59, +10.24] |
| e02a_task_type_profiles_minus_best_single | -10.21 | [-10.95, -9.48] |
| e02b_per_model_fit_minus_random_expected | +1.16 | [+0.39, +1.93] |
| e02b_per_model_fit_minus_e01_strict_zero_shot | +2.58 | [+1.60, +3.57] |
| e02b_per_model_fit_minus_best_single | -17.05 | [-17.95, -16.07] |

## E02a secenek sirasi

| Sira | Sample-Avg (%) | Dataset turuyle uyum (%) |
|---|---:|---:|
| Sira 0 | 57.44 | 74.83 |
| Sira 1 | 57.09 | 74.47 |
| Sira 2 | 56.88 | 75.79 |

## E02a profil tablosu (tur -> aday modeller)

| Tur | Aday modeller |
|---|---:|
| math | DeepSeek-R1-0528-Qwen3-8B, DeepSeek-R1-Distill-Qwen-7B, Fin-R1, GLM-Z1-9B-0414, OpenThinker3-7B |
| code | Qwen2.5-Coder-7B-Instruct |
| medical | Llama-3.1-8B-UltraMedical |
| finance | Fin-R1 |
| science | Intern-S1-mini |
| logic | DeepSeek-R1-0528-Qwen3-8B, DeepSeek-R1-Distill-Qwen-7B, Fin-R1, GLM-Z1-9B-0414, OpenThinker3-7B, Qwen3-8B |
| emotion | Llama-3.1-8B-Instruct, gemma-2-9b-it |
| general | internlm3-8b-instruct |

## E02a: dataset bazinda tahmin edilen tur (sira 0)

| Dataset | code | emotion | finance | general | logic | math | medical | science |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| aime | 0% | 0% | 0% | 0% | 3% | 97% | 0% | 0% |
| bbh | 4% | 0% | 0% | 0% | 95% | 0% | 0% | 1% |
| emorynlp | 0% | 94% | 1% | 1% | 3% | 0% | 0% | 1% |
| finqa | 0% | 0% | 98% | 0% | 0% | 0% | 0% | 1% |
| gpqa | 2% | 0% | 0% | 0% | 40% | 24% | 1% | 34% |
| humaneval | 88% | 0% | 0% | 0% | 5% | 7% | 0% | 0% |
| kandk | 0% | 0% | 0% | 0% | 100% | 0% | 0% | 0% |
| korbench | 4% | 0% | 0% | 2% | 55% | 29% | 0% | 10% |
| livecodebench | 42% | 0% | 0% | 0% | 38% | 20% | 0% | 0% |
| math500 | 1% | 0% | 0% | 0% | 3% | 96% | 0% | 0% |
| mathbench | 1% | 0% | 0% | 0% | 29% | 67% | 0% | 4% |
| mbpp | 75% | 0% | 0% | 0% | 12% | 13% | 0% | 0% |
| medqa | 0% | 0% | 0% | 0% | 4% | 0% | 90% | 5% |
| meld | 0% | 99% | 0% | 0% | 0% | 0% | 0% | 0% |
| mmlupro | 1% | 0% | 9% | 1% | 45% | 24% | 5% | 15% |

## Dataset bazli sonuclar (tum sorgular)

| Dataset | e01 | e02a | e02b | random | best_single | E02b en cok secilen |
|---|---:|---:|---:|---:|---:|---:|
| aime | 15.00 | 45.09 | 56.67 | 29.42 | 76.67 | DeepSeek-R1-Distill-Qwen-7B (50%) |
| bbh | 65.00 | 70.16 | 59.91 | 60.90 | 83.98 | Llama-3.1-Nemotron-Nano-8B-v1 (29%) |
| emorynlp | 30.56 | 36.61 | 35.58 | 34.85 | 38.74 | Qwen3-8B (48%) |
| finqa | 64.60 | 68.76 | 63.38 | 59.63 | 74.46 | DeepSeek-R1-Distill-Qwen-7B (44%) |
| gpqa | 34.85 | 47.48 | 45.96 | 36.09 | 57.58 | internlm3-8b-instruct (19%) |
| humaneval | 50.00 | 72.80 | 65.85 | 54.45 | 62.20 | internlm3-8b-instruct (79%) |
| kandk | 28.86 | 45.43 | 50.14 | 33.56 | 77.00 | DeepSeek-R1-Distill-Qwen-7B (55%) |
| korbench | 29.12 | 42.14 | 38.40 | 37.20 | 53.92 | internlm3-8b-instruct (55%) |
| livecodebench | 23.03 | 39.28 | 26.54 | 32.60 | 67.68 | internlm3-8b-instruct (68%) |
| math500 | 56.40 | 86.87 | 89.40 | 70.10 | 93.60 | DeepSeek-R1-Distill-Qwen-7B (44%) |
| mathbench | 59.33 | 80.63 | 64.67 | 63.57 | 95.33 | Intern-S1-mini (27%) |
| mbpp | 55.03 | 65.73 | 46.41 | 52.22 | 54.72 | NVIDIA-Nemotron-Nano-9B-v2 (33%) |
| medqa | 66.46 | 69.43 | 57.34 | 61.23 | 79.18 | DeepSeek-R1-Distill-Qwen-7B (31%) |
| meld | 48.30 | 50.20 | 48.13 | 47.55 | 54.22 | MiMo-7B-RL-0530 (28%) |
| mmlupro | 50.55 | 56.04 | 48.95 | 51.49 | 69.13 | DeepSeek-R1-Distill-Qwen-7B (22%) |

## E02b secim dagilimi

| Model | Secilme | Oran | Profil kelime | Etiket sayisi |
|---|---:|---:|---:|---:|
| internlm3-8b-instruct | 2485 | 21.64% | 17 | 5 |
| DeepSeek-R1-Distill-Qwen-7B | 1868 | 16.27% | 24 | 4 |
| Qwen3-8B | 1144 | 9.96% | 25 | 8 |
| NVIDIA-Nemotron-Nano-9B-v2 | 901 | 7.85% | 22 | 7 |
| MiMo-7B-RL-0530 | 753 | 6.56% | 20 | 5 |
| Intern-S1-mini | 551 | 4.80% | 23 | 6 |
| MiniCPM4.1-8B | 517 | 4.50% | 19 | 5 |
| Llama-3.1-Nemotron-Nano-8B-v1 | 436 | 3.80% | 25 | 7 |
| cogito-v1-preview-llama-8B | 425 | 3.70% | 26 | 7 |
| DeepSeek-R1-0528-Qwen3-8B | 413 | 3.60% | 21 | 4 |
| GLM-Z1-9B-0414 | 383 | 3.34% | 20 | 4 |
| OpenThinker3-7B | 252 | 2.19% | 21 | 4 |
| Llama-3.1-8B-Instruct | 239 | 2.08% | 14 | 4 |
| Fin-R1 | 219 | 1.91% | 21 | 4 |
| granite-3.3-8b-instruct | 200 | 1.74% | 18 | 6 |
| Qwen2.5-Coder-7B-Instruct | 200 | 1.74% | 23 | 6 |
| gemma-2-9b-it | 198 | 1.72% | 10 | 4 |
| DeepHermes-3-Llama-3-8B-Preview | 132 | 1.15% | 20 | 6 |
| Llama-3.1-8B-UltraMedical | 131 | 1.14% | 15 | 5 |
| glm-4-9b-chat | 34 | 0.30% | 21 | 8 |
