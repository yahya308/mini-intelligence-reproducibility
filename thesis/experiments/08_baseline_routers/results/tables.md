# E08 değerlendirme

## Beş resmî bölmenin ortalaması (kayıt düzeyi, 11.481 kaydın test kısmı)

| Yöntem | Sample-Avg ± SS | Dataset-Avg ± SS |
|---|---:|---:|
| E07-A (D423, kayıtlı) | 70.78 ± 0.58 | 72.40 ± 1.06 |
| Avengers · adil | 70.35 ± 1.08 | 71.74 ± 1.69 |
| EmbedLLM · adil | 70.69 ± 0.47 | 71.85 ± 0.61 |
| GraphRouter · adil | 67.95 ± 0.85 | 69.70 ± 0.95 |
| gte-kNN (kontrol) | 70.67 ± 0.81 | 71.82 ± 0.86 |
| gte-başlık (kontrol) | 69.32 ± 0.68 | 70.83 ± 0.92 |
| Best Single · dış eğitim | 66.72 ± 0.87 | 68.01 ± 1.08 |
| replikasyon · avengers · routed | 70.48 ± 0.66 | 72.05 ± 0.76 |
| replikasyon · embedllm_d1024 · last | 67.25 ± 0.46 | 68.81 ± 0.58 |
| replikasyon · embedllm_d1024 · last_noisefree | 71.07 ± 0.37 | 72.17 ± 0.84 |
| replikasyon · embedllm_d1024 · peak | 69.66 ± 0.57 | 71.83 ± 0.77 |
| replikasyon · embedllm_d1024 · peak_noisefree | 70.99 ± 0.44 | 72.03 ± 0.69 |
| replikasyon · graphrouter · last | 66.52 ± 0.32 | 68.05 ± 0.26 |
| replikasyon · graphrouter · peak | 69.06 ± 0.48 | 70.90 ± 0.77 |

## Eşleştirilmiş kıyaslar (beş bölme; Dataset-Avg birincil)

| Kıyas | Δ Dataset-Avg | GA > 0 | GA < 0 | Sağlam? | Δ Sample-Avg | GA > 0 | GA < 0 | Sağlam? |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| E07A-ctrl_gte_head | +1.57 | 999, 2025 | — | no | +1.46 | 999, 2025, 3407 | — | positive |
| E07A-ctrl_gte_knn | +0.59 | 2025 | — | no | +0.10 | 2025 | — | no |
| E07A-fair_avengers | +0.66 | 2025 | — | no | +0.42 | 2025 | — | no |
| E07A-fair_embedllm | +0.55 | — | — | no | +0.09 | — | — | no |
| E07A-fair_graphrouter | +2.70 | 999, 2024, 2025, 3407 | — | positive | +2.82 | 42, 999, 2024, 2025, 3407 | — | positive |
| ctrl_gte_head-best_outer | +2.82 | 42, 2024, 2025 | — | positive | +2.60 | 42, 999, 2024, 2025, 3407 | — | positive |
| ctrl_gte_knn-best_outer | +3.80 | 42, 999, 2024, 2025, 3407 | — | positive | +3.95 | 42, 999, 2024, 2025, 3407 | — | positive |
| fair_avengers-best_outer | +3.73 | 42, 999, 2024, 2025, 3407 | — | positive | +3.64 | 42, 999, 2024, 2025, 3407 | — | positive |
| fair_embedllm-best_outer | +3.84 | 42, 999, 2024, 2025, 3407 | — | positive | +3.97 | 42, 999, 2024, 2025, 3407 | — | positive |
| fair_graphrouter-best_outer | +1.69 | 42, 999, 2024, 2025, 3407 | — | positive | +1.24 | 42, 999, 2025, 3407 | — | positive |
| rep_avengers:routed-fair_avengers | +0.31 | 2025 | — | no | +0.13 | — | — | no |
| rep_embedllm_d1024:last-fair_embedllm | -3.04 | — | 42, 999, 2025, 3407 | negative | -3.44 | — | 42, 999, 2024, 2025, 3407 | negative |
| rep_embedllm_d1024:last_noisefree-fair_embedllm | +0.32 | — | — | no | +0.38 | 2025 | — | no |
| rep_embedllm_d1024:peak-fair_embedllm | -0.02 | — | — | no | -1.03 | — | 999 | no |
| rep_embedllm_d1024:peak_noisefree-fair_embedllm | +0.18 | — | — | no | +0.30 | — | — | no |
| rep_graphrouter:last-fair_graphrouter | -1.66 | — | 3407 | no | -1.43 | — | 2024, 3407 | no |
| rep_graphrouter:peak-fair_graphrouter | +1.19 | 999, 2024, 2025 | — | positive | +1.11 | 42, 999, 2024, 2025 | — | positive |

Önceden kayıtlı tez ifadesi (birincil kıyaslar): E07A-fair_avengers: aynı düzeyde / fark gösterilemedi; E07A-fair_embedllm: aynı düzeyde / fark gösterilemedi; E07A-fair_graphrouter: E07-A daha iyi (Dataset-Avg'de sağlam)

## Replikasyon kolu: Table 11 ile karşılaştırma (Dataset-Avg, %)

| Koşu | Yönlendirici | Table 11 | Bizde (kodun ölçüsü) | Fark | Hüküm | Bizde (kayıt düzeyi) | Tepe − son epoch |
|---|---:|---:|---:|---:|---:|---:|---:|
| rep_avengers | Avengers | 71.94 | 72.05 | +0.11 | yeniden üretildi | 72.05 | — |
| rep_embedllm_d1024 | EmbedLLM | 71.24 | 71.83 | +0.59 | yeniden üretildi | 71.83 | +3.02 |
| rep_graphrouter | GraphRouter | 70.29 | 70.90 | +0.61 | yeniden üretildi | 70.90 | +2.85 |

## Veri kümesi bazında doğruluk (beş bölmenin ortalaması, %)

| Veri kümesi | E07-A (D423, kayıtlı) | Avengers · adil | EmbedLLM · adil | GraphRouter · adil | gte-kNN (kontrol) | gte-başlık (kontrol) | Best Single · dış eğitim |
|---|---:|---:|---:|---:|---:|---:|---:|
| aime | 71.11 | 71.11 | 70.00 | 73.33 | 68.89 | 68.89 | 73.33 |
| bbh | 90.31 | 90.80 | 89.32 | 83.95 | 89.75 | 89.75 | 83.83 |
| emorynlp | 38.72 | 38.72 | 38.24 | 37.00 | 39.20 | 37.10 | 39.58 |
| finqa | 73.87 | 73.40 | 74.45 | 73.52 | 74.04 | 72.01 | 74.51 |
| gpqa | 58.67 | 59.00 | 57.67 | 53.67 | 58.00 | 60.67 | 54.00 |
| humaneval | 77.60 | 73.60 | 74.80 | 70.40 | 73.20 | 70.80 | 58.40 |
| kandk | 80.19 | 76.49 | 78.96 | 80.95 | 79.53 | 78.67 | 75.36 |
| korbench | 60.51 | 61.10 | 61.31 | 57.64 | 62.43 | 61.73 | 54.28 |
| livecodebench | 66.94 | 64.86 | 67.07 | 67.57 | 66.94 | 64.10 | 67.57 |
| math500 | 93.47 | 92.93 | 93.73 | 93.07 | 93.60 | 93.60 | 93.47 |
| mathbench | 95.56 | 95.11 | 92.89 | 92.89 | 94.22 | 94.67 | 92.89 |
| mbpp | 75.15 | 74.54 | 74.68 | 68.33 | 74.95 | 72.56 | 53.92 |
| medqa | 79.69 | 79.90 | 79.63 | 77.75 | 77.17 | 78.01 | 77.80 |
| meld | 53.14 | 53.95 | 54.22 | 48.76 | 54.92 | 51.19 | 53.51 |
| mmlupro | 71.13 | 70.60 | 70.80 | 66.73 | 70.40 | 68.73 | 67.73 |

## Aktarım (tek veri kümesi; Sample-Avg = Dataset-Avg)

| Yöntem | livecodebench | arcc |
|---|---:|---:|
| E07-A (D423, kayıtlı) | 27.87 | 94.03 |
| Avengers · adil | 22.46 | 93.52 |
| gte-kNN (kontrol) | 25.02 | 93.43 |
| gte-başlık (kontrol) | 41.90 | 93.69 |
| Best Single · dış eğitim | 67.68 | 93.77 |

| Kıyas | livecodebench | arcc |
|---|---:|---:|
| E07A-ctrl_gte_head | -14.03 [-16.78; -11.37] | +0.34 [-0.60; +1.28] |
| E07A-ctrl_gte_knn | +2.84 [+1.61; +4.08] | +0.60 [-0.43; +1.54] |
| E07A-fair_avengers | +5.40 [+3.98; +7.01] | +0.51 [-0.26; +1.28] |
| ctrl_gte_head-best_outer | -25.78 [-28.44; -23.13] | -0.09 [-0.85; +0.68] |
| ctrl_gte_knn-best_outer | -42.65 [-45.88; -39.43] | -0.34 [-1.28; +0.60] |
| fair_avengers-best_outer | -45.21 [-48.44; -42.09] | -0.26 [-1.37; +0.85] |

## Çalıştırılmayan yönlendiriciler

- RouterDC: yeniden çalıştırılmadı (gte-Qwen2-7B'nin tam fine-tuning'i, 8 × A800; ≈ 150–300 $); yayımlanan değer Table 11'de (†).
- MODEL-SAT: yeniden çalıştırılmadı (iki 7B modelin birlikte fine-tuning'i; ≈ 1.000–2.500 $); yayımlanan değer Table 11'de (†).

## Çalıştırılmadı (Değişiklik 1, maliyet)

- rep_embedllm_d3584: maliyet (Değişiklik 1, kesinti 3); seed 42 adil ızgarası d3584'ü yine eğitir
- fair_graphrouter_const: maliyet (Değişiklik 1, kesinti 2)
- rep_embedllm_d1024:42_repeat: maliyet (kesinti 1); yerine 300 epoch'luk bit düzeyinde belirlenimcilik denetimi
- rep_graphrouter:42_repeat: maliyet (kesinti 1); yerine 300 epoch'luk bit düzeyinde belirlenimcilik denetimi
- fair_embedllm:transfer: maliyet (kesinti 4): LiveCodeBench- ve ARC-dışarıda adil çalıştırmalar
- fair_graphrouter:transfer: maliyet (kesinti 4): LiveCodeBench- ve ARC-dışarıda adil çalıştırmalar

## Belirlenimcilik denetimi (seed 42 tekrarlarının yerine)

- embedllm: 300 epoch × 2, bit düzeyinde aynı (NVIDIA L4)
- graphrouter: 300 epoch × 2, bit düzeyinde aynı (NVIDIA L4)

