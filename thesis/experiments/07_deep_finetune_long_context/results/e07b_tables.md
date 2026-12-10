# E07-A ve E07-B değerlendirmesi

E07-A = D423 (değişmeden). E07-B = E07-A ile E05 TF-IDF kNN'nin (baş, k = 32, komşular yalnız fit satırlarından) karışımı; w her çalıştırmada iç doğrulamada seçildi (README, "E07-A ve E07-B (20 Kasım 2026, ön kayıt)"). Bootstrap: E06'nınki (2.000 örneklem, tohum 0). Sayılar yüzde.

## Sağlık denetimleri

| Denetim (yedi çalıştırma) | Sonuç |
|---|---:|
| a_gate_models_equal_e07_routes | geçti |
| a_gate_scores_equal_e07_D423_gate | geçti |
| knn_fv_models_equal_e05_knn_scores_csv | geçti |
| knn_fv_scores_equal_e07_knn_prefix | geçti |
| w0_choices_equal_e05_select_models_fit_pool | geçti |
| w0_choices_equal_e05_select_models_fv_pool | geçti |
| w1_test_choices_equal_argmax_pA | geçti |
| w1_test_models_equal_e07_routes | geçti |
| w1_test_scores_equal_e07_D423_raw | geçti |
| w1_valid_choices_equal_argmax_pA | geçti |
| no_kNN_neighbour_outside_the_pool | geçti |
| kNN_mirror_equals_e05_neighbor_scores | geçti |
| A_metrics_equal_e07_summary | geçti |

- w = 1, E07-A: Sample-Avg 70.78, Dataset-Avg 72.40 (E07 `tables.md`: 70.78 / 72.40; `summary.json` ile bölme bazında en büyük fark 0.0e+00).
- Fit + doğrulama havuzlu kNN tek başına: Sample-Avg 69.31, Dataset-Avg 70.57 (E05: 69.31 / 70.57); E05'in kayıtlı seçimlerinden farklı sorgu: 0.

Ek denetimler (raporlanır):

| Bölme | D423 eşiği doğrulamadan yeniden üretildi | D423 `val_successes_by_threshold` yeniden üretildi | kNN (fit + doğrulama) seçimi E05'ten farklı sorgu |
|---|---:|---:|---:|
| 42 | evet | evet | 0 |
| 999 | evet | evet | 0 |
| 2024 | evet | evet | 0 |
| 2025 | evet | evet | 0 |
| 3407 | evet | evet | 0 |
| livecodebench | evet | evet | — |
| arcc | evet | evet | — |

## Seçilen w (iç doğrulama)

| Bölme | w (birincil) | w (BCE, a) | w (k = 8) | w (k = 16) | w (k = 64) | B eşiği | Doğrulama sorgusu | Başarı: seçilen w | Başarı: w = 1 (A) | Başarı: w = 0 (kNN) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 42 | 0,3 | 0,8 | 0,7 | 0,5 | 0,4 | 0.025 | 1206 | 880 | 862 | 868 |
| 999 | 0,7 | 0,8 | 0,9 | 0,8 | 0,6 | 0.0 | 1203 | 878 | 866 | 837 |
| 2024 | 0,7 | 0,7 | 0,8 | 0,8 | 0,7 | 0.05 | 1206 | 871 | 868 | 841 |
| 2025 | 0,3 | 0,8 | 1,0 | 1,0 | 1,0 | 0.05 | 1203 | 877 | 870 | 873 |
| 3407 | 1,0 | 0,8 | 1,0 | 1,0 | 1,0 | 0.0 | 1204 | 836 | 836 | 800 |
| livecodebench | 0,5 | 0,8 | 0,8 | 0,5 | 0,1 | 0.1 | 1564 | 1101 | 1095 | 1079 |
| arcc | 0,4 | 0,7 | 0,8 | 1,0 | 1,0 | 0.01 | 1722 | 1235 | 1232 | 1214 |

### Doğrulama eğrisi (başarı sayısı, w = 0,0 … 1,0)

| Bölme | 0,0 | 0,1 | 0,2 | 0,3 | 0,4 | 0,5 | 0,6 | 0,7 | 0,8 | 0,9 | 1,0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 42 | 868 | 876 | 880 | 880 | 878 | 878 | 879 | 878 | 874 | 873 | 862 |
| 999 | 837 | 848 | 848 | 846 | 853 | 863 | 865 | 878 | 877 | 868 | 866 |
| 2024 | 841 | 852 | 852 | 850 | 858 | 859 | 869 | 871 | 868 | 863 | 868 |
| 2025 | 873 | 874 | 877 | 877 | 874 | 876 | 870 | 867 | 867 | 872 | 870 |
| 3407 | 800 | 806 | 802 | 809 | 812 | 811 | 822 | 826 | 828 | 829 | 836 |
| livecodebench | 1079 | 1088 | 1091 | 1090 | 1095 | 1101 | 1091 | 1090 | 1093 | 1098 | 1095 |
| arcc | 1214 | 1225 | 1228 | 1229 | 1235 | 1232 | 1230 | 1225 | 1234 | 1230 | 1232 |

## Beş resmî bölmenin ortalaması

| Yöntem | Sample-Avg ± SS | Dataset-Avg ± SS |
|---|---:|---:|
| E07-A · D423 ham | 70.78 ± 0.58 | 72.40 ± 1.06 |
| E07-A · eşikli | 70.40 ± 0.83 | 72.08 ± 0.93 |
| kNN · baş, k = 32, fit havuzu | 69.09 ± 0.74 | 70.25 ± 1.20 |
| kNN · baş, k = 32, fit + doğrulama havuzu | 69.31 ± 0.51 | 70.57 ± 0.99 |
| E07-B · karışım (birincil) | 70.74 ± 0.95 | 71.78 ± 1.44 |
| E07-B · eşikli (b) | 70.75 ± 0.74 | 72.16 ± 0.99 |
| E07-B · w BCE ile (a) | 71.18 ± 0.69 | 72.68 ± 1.04 |
| E07-B · test komşuları fit + doğrulama | 70.90 ± 0.82 | 71.92 ± 1.21 |
| E07-B · k = 8 (d) | 70.91 ± 0.61 | 72.38 ± 1.19 |
| E07-B · k = 16 (d) | 71.03 ± 0.73 | 72.30 ± 1.46 |
| E07-B · k = 64 (d) | 70.98 ± 0.71 | 72.46 ± 1.10 |
| kNN · baş, k = 8, fit havuzu | 67.44 ± 0.71 | 68.98 ± 0.60 |
| kNN · baş, k = 16, fit havuzu | 68.08 ± 0.55 | 69.36 ± 0.99 |
| kNN · baş, k = 64, fit havuzu | 70.22 ± 0.79 | 71.70 ± 1.45 |
| E06-A (kayıtlı) | 70.08 ± 0.91 | 71.27 ± 0.88 |
| E06-B (kayıtlı; Mini-Intelligence v1) | 70.10 ± 0.92 | 71.35 ± 1.11 |
| Dfull · derin, tam | 69.92 ± 0.45 | 71.38 ± 0.51 |
| Best Single · dış eğitim | 66.72 ± 0.87 | 68.01 ± 1.08 |
| E05 kNN · baş (kayıtlı) | 69.31 ± 0.51 | 70.57 ± 0.99 |
| E05 kNN · baş+son | 69.03 ± 0.42 | 70.33 ± 0.75 |
| E05 hibrit | 69.73 ± 0.41 | 70.48 ± 0.86 |
| Oracle (sorgu bazında) | 90.17 ± 0.50 | 91.64 ± 0.85 |
| Dataset-Oracle (test kümesinde) | 71.30 ± 0.60 | 73.74 ± 1.22 |

## Bölme bazında Sample-Avg (%)

| Bölme | Test | E07-A · D423 ham | kNN · baş, k = 32, fit havuzu | E07-B · karışım (birincil) | E07-B · eşikli (b) | E06-B (kayıtlı; Mini-Intelligence v1) | Best Single · dış eğitim | E05 kNN · baş (kayıtlı) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 42 | 3450 | 70.09 | 68.55 | 69.45 | 69.59 | 68.87 | 66.23 | 68.67 |
| 999 | 3450 | 70.35 | 68.84 | 70.29 | 70.29 | 69.22 | 65.71 | 69.10 |
| 2024 | 3450 | 70.72 | 70.32 | 71.91 | 71.13 | 71.33 | 67.22 | 70.17 |
| 2025 | 3448 | 70.97 | 69.49 | 70.27 | 70.97 | 70.36 | 66.27 | 69.52 |
| 3407 | 3449 | 71.76 | 68.25 | 71.76 | 71.76 | 70.72 | 68.16 | 69.09 |

## Bölme bazında Dataset-Avg (%)

| Bölme | Test | E07-A · D423 ham | kNN · baş, k = 32, fit havuzu | E07-B · karışım (birincil) | E07-B · eşikli (b) | E06-B (kayıtlı; Mini-Intelligence v1) | Best Single · dış eğitim | E05 kNN · baş (kayıtlı) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 42 | 3450 | 70.50 | 68.62 | 69.42 | 70.87 | 69.32 | 66.73 | 69.27 |
| 999 | 3450 | 72.37 | 69.81 | 71.06 | 71.06 | 71.03 | 67.20 | 69.63 |
| 2024 | 3450 | 72.54 | 71.86 | 73.50 | 72.76 | 72.31 | 68.29 | 71.56 |
| 2025 | 3448 | 73.71 | 71.38 | 72.04 | 73.22 | 72.17 | 67.99 | 71.73 |
| 3407 | 3449 | 72.90 | 69.59 | 72.90 | 72.90 | 71.92 | 69.86 | 70.66 |

## Birincil kıyas: E07-B − E07-A (ham)

| Bölme | Δ Sample-Avg | %95 GA | Δ Dataset-Avg | %95 GA |
|---|---:|---:|---:|---:|
| 42 | -0.64 | [-1.71; +0.38] | -1.08 | [-2.59; +0.45] |
| 999 | -0.06 | [-0.93; +0.78] | -1.32 | [-3.14; +0.45] |
| 2024 | +1.19 | [+0.38; +2.03] | +0.96 | [+0.07; +1.84] |
| 2025 | -0.70 | [-1.68; +0.29] | -1.67 | [-3.33; -0.11] |
| 3407 | +0.00 | [+0.00; +0.00] | +0.00 | [+0.00; +0.00] |
| **ortalama** | **-0.04** | GA > 0: 2024; GA < 0: — | **-0.62** | GA > 0: 2024; GA < 0: 2025 |

Karar (≥ 3/5 bölmede aynı yönde): Sample-Avg **no**, Dataset-Avg **no**.

## İkincil kıyaslar (önceden belirlenen)

| Kıyas | Δ Sample-Avg | GA > 0 | GA < 0 | Sağlam? | Δ Dataset-Avg | GA > 0 | GA < 0 | Sağlam? |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| E07-B · karışım (birincil) − E05 kNN · baş (kayıtlı) | +1.43 | 999, 2024, 2025, 3407 | — | positive | +1.21 | 2024, 3407 | — | no |
| E07-B · karışım (birincil) − E05 hibrit | +1.01 | 999, 2024, 3407 | — | positive | +1.31 | 2024, 3407 | — | no |
| E07-B · karışım (birincil) − Best Single · dış eğitim | +4.02 | 42, 999, 2024, 2025, 3407 | — | positive | +3.77 | 42, 999, 2024, 2025, 3407 | — | positive |
| E07-A · D423 ham − E06-B (kayıtlı; Mini-Intelligence v1) | +0.68 | 42, 999, 3407 | — | positive | +1.05 | — | — | no |
| E07-B · karışım (birincil) − E06-B (kayıtlı; Mini-Intelligence v1) | +0.64 | 999, 3407 | — | no | +0.43 | — | — | no |
| E07-A · D423 ham − E06-A (kayıtlı) | +0.70 | 999 | — | no | +1.13 | 999 | — | no |
| E07-B · karışım (birincil) − Dfull · derin, tam | +0.82 | 2024, 3407 | — | no | +0.40 | 2024 | — | no |
| E07-B · eşikli (b) − E07-A · eşikli | +0.35 | 2025 | — | no | +0.08 | — | — | no |
| E07-B · eşikli (b) − E07-B · karışım (birincil) | +0.01 | 2025 | — | no | +0.38 | 42, 2025 | — | no |
| E07-B · karışım (birincil) − kNN · baş, k = 32, fit havuzu | +1.65 | 42, 999, 2024, 2025, 3407 | — | positive | +1.53 | 2024, 3407 | — | no |
| E07-A · D423 ham − kNN · baş, k = 32, fit havuzu | +1.69 | 42, 999, 2025, 3407 | — | positive | +2.15 | 999, 2025, 3407 | — | positive |

E06-B ile kıyaslar farklı donanımlar arasındadır (E07-A: bulut L40S, bf16; E06-B: yerel RTX 4070).

## Ek kıyaslar (varyantlar ve referanslar)

| Kıyas | Δ Sample-Avg | GA > 0 | GA < 0 | Sağlam? | Δ Dataset-Avg | GA > 0 | GA < 0 | Sağlam? |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| E07-B · w BCE ile (a) − E07-A · D423 ham | +0.41 | 2024 | — | no | +0.28 | 2024 | — | no |
| E07-B · test komşuları fit + doğrulama − E07-A · D423 ham | +0.12 | 2024 | — | no | -0.48 | — | — | no |
| E07-B · k = 8 (d) − E07-A · D423 ham | +0.13 | — | — | no | -0.02 | — | 999 | no |
| E07-B · k = 16 (d) − E07-A · D423 ham | +0.25 | 2024 | — | no | -0.10 | 2024 | — | no |
| E07-B · k = 64 (d) − E07-A · D423 ham | +0.20 | 2024 | — | no | +0.06 | — | — | no |
| E07-B · karışım (birincil) − kNN · baş, k = 32, fit + doğrulama havuzu | +1.43 | 999, 2024, 2025, 3407 | — | positive | +1.21 | 2024, 3407 | — | no |
| E07-A · D423 ham − E05 kNN · baş (kayıtlı) | +1.47 | 42, 999, 2025, 3407 | — | positive | +1.83 | 999, 3407 | — | no |
| kNN · baş, k = 32, fit havuzu − E05 kNN · baş (kayıtlı) | -0.22 | — | 3407 | no | -0.32 | — | — | no |
| kNN · baş, k = 32, fit + doğrulama havuzu − E05 kNN · baş (kayıtlı) | +0.00 | — | — | no | +0.00 | — | — | no |
| E07-A · D423 ham − Best Single · dış eğitim | +4.06 | 42, 999, 2024, 2025, 3407 | — | positive | +4.39 | 42, 999, 2024, 2025, 3407 | — | positive |
| E07-A · eşikli − Best Single · dış eğitim | +3.68 | 42, 999, 2024, 2025, 3407 | — | positive | +4.07 | 42, 999, 2024, 2025, 3407 | — | positive |
| E07-B · eşikli (b) − Best Single · dış eğitim | +4.03 | 42, 999, 2024, 2025, 3407 | — | positive | +4.15 | 42, 999, 2024, 2025, 3407 | — | positive |
| kNN · baş, k = 32, fit havuzu − Best Single · dış eğitim | +2.37 | 42, 999, 2024, 2025 | — | positive | +2.24 | 999, 2024, 2025 | — | positive |
| kNN · baş, k = 32, fit + doğrulama havuzu − Best Single · dış eğitim | +2.59 | 42, 999, 2024, 2025 | — | positive | +2.56 | 42, 999, 2024, 2025 | — | positive |
| E07-B · eşikli (b) − E06-B (kayıtlı; Mini-Intelligence v1) | +0.65 | 999, 3407 | — | no | +0.81 | 42 | — | no |
| E07-A · eşikli − E07-A · D423 ham | -0.38 | — | — | no | -0.32 | — | — | no |

## İkincil kıyasların bölme bazında %95 GA'ları (Sample-Avg)

| Bölme | Kıyas | Δ (puan) | %95 GA |
|---|---:|---:|---:|
| 42 | E07-B · karışım (birincil) − E05 kNN · baş (kayıtlı) | +0.78 | [+0.00; +1.57] |
| 42 | E07-B · karışım (birincil) − E05 hibrit | +0.13 | [-0.63; +0.88] |
| 42 | E07-B · karışım (birincil) − Best Single · dış eğitim | +3.22 | [+2.06; +4.41] |
| 42 | E07-A · D423 ham − E06-B (kayıtlı; Mini-Intelligence v1) | +1.22 | [+0.17; +2.32] |
| 42 | E07-B · karışım (birincil) − E06-B (kayıtlı; Mini-Intelligence v1) | +0.58 | [-0.55; +1.80] |
| 42 | E07-A · D423 ham − E06-A (kayıtlı) | +0.93 | [-0.06; +2.03] |
| 42 | E07-B · karışım (birincil) − Dfull · derin, tam | -0.67 | [-1.80; +0.41] |
| 42 | E07-B · eşikli (b) − E07-A · eşikli | +0.29 | [-0.64; +1.19] |
| 42 | E07-B · eşikli (b) − E07-B · karışım (birincil) | +0.14 | [-0.41; +0.70] |
| 42 | E07-B · karışım (birincil) − kNN · baş, k = 32, fit havuzu | +0.90 | [+0.35; +1.51] |
| 42 | E07-A · D423 ham − kNN · baş, k = 32, fit havuzu | +1.54 | [+0.46; +2.72] |
| 999 | E07-B · karışım (birincil) − E05 kNN · baş (kayıtlı) | +1.19 | [+0.23; +2.17] |
| 999 | E07-B · karışım (birincil) − E05 hibrit | +1.14 | [+0.14; +2.17] |
| 999 | E07-B · karışım (birincil) − Best Single · dış eğitim | +4.58 | [+3.25; +5.86] |
| 999 | E07-A · D423 ham − E06-B (kayıtlı; Mini-Intelligence v1) | +1.13 | [+0.09; +2.20] |
| 999 | E07-B · karışım (birincil) − E06-B (kayıtlı; Mini-Intelligence v1) | +1.07 | [+0.06; +2.09] |
| 999 | E07-A · D423 ham − E06-A (kayıtlı) | +1.30 | [+0.29; +2.32] |
| 999 | E07-B · karışım (birincil) − Dfull · derin, tam | +0.90 | [-0.06; +1.94] |
| 999 | E07-B · eşikli (b) − E07-A · eşikli | -0.06 | [-0.93; +0.78] |
| 999 | E07-B · eşikli (b) − E07-B · karışım (birincil) | +0.00 | [+0.00; +0.00] |
| 999 | E07-B · karışım (birincil) − kNN · baş, k = 32, fit havuzu | +1.45 | [+0.49; +2.41] |
| 999 | E07-A · D423 ham − kNN · baş, k = 32, fit havuzu | +1.51 | [+0.32; +2.70] |
| 2024 | E07-B · karışım (birincil) − E05 kNN · baş (kayıtlı) | +1.74 | [+0.81; +2.73] |
| 2024 | E07-B · karışım (birincil) − E05 hibrit | +1.84 | [+0.93; +2.75] |
| 2024 | E07-B · karışım (birincil) − Best Single · dış eğitim | +4.70 | [+3.45; +5.91] |
| 2024 | E07-A · D423 ham − E06-B (kayıtlı; Mini-Intelligence v1) | -0.61 | [-1.74; +0.49] |
| 2024 | E07-B · karışım (birincil) − E06-B (kayıtlı; Mini-Intelligence v1) | +0.58 | [-0.46; +1.68] |
| 2024 | E07-A · D423 ham − E06-A (kayıtlı) | -0.58 | [-1.65; +0.52] |
| 2024 | E07-B · karışım (birincil) − Dfull · derin, tam | +2.03 | [+1.07; +2.99] |
| 2024 | E07-B · eşikli (b) − E07-A · eşikli | +0.41 | [-0.52; +1.36] |
| 2024 | E07-B · eşikli (b) − E07-B · karışım (birincil) | -0.78 | [-1.54; +0.03] |
| 2024 | E07-B · karışım (birincil) − kNN · baş, k = 32, fit havuzu | +1.59 | [+0.67; +2.55] |
| 2024 | E07-A · D423 ham − kNN · baş, k = 32, fit havuzu | +0.41 | [-0.78; +1.62] |
| 2025 | E07-B · karışım (birincil) − E05 kNN · baş (kayıtlı) | +0.75 | [+0.06; +1.51] |
| 2025 | E07-B · karışım (birincil) − E05 hibrit | +0.18 | [-0.51; +0.92] |
| 2025 | E07-B · karışım (birincil) − Best Single · dış eğitim | +4.00 | [+2.76; +5.31] |
| 2025 | E07-A · D423 ham − E06-B (kayıtlı; Mini-Intelligence v1) | +0.61 | [-0.41; +1.62] |
| 2025 | E07-B · karışım (birincil) − E06-B (kayıtlı; Mini-Intelligence v1) | -0.09 | [-1.13; +1.02] |
| 2025 | E07-A · D423 ham − E06-A (kayıtlı) | +1.02 | [-0.06; +2.06] |
| 2025 | E07-B · karışım (birincil) − Dfull · derin, tam | +0.73 | [-0.32; +1.86] |
| 2025 | E07-B · eşikli (b) − E07-A · eşikli | +1.10 | [+0.32; +1.89] |
| 2025 | E07-B · eşikli (b) − E07-B · karışım (birincil) | +0.70 | [+0.03; +1.39] |
| 2025 | E07-B · karışım (birincil) − kNN · baş, k = 32, fit havuzu | +0.78 | [+0.23; +1.36] |
| 2025 | E07-A · D423 ham − kNN · baş, k = 32, fit havuzu | +1.48 | [+0.41; +2.52] |
| 3407 | E07-B · karışım (birincil) − E05 kNN · baş (kayıtlı) | +2.67 | [+1.51; +3.86] |
| 3407 | E07-B · karışım (birincil) − E05 hibrit | +1.75 | [+0.79; +2.79] |
| 3407 | E07-B · karışım (birincil) − Best Single · dış eğitim | +3.60 | [+2.46; +4.70] |
| 3407 | E07-A · D423 ham − E06-B (kayıtlı; Mini-Intelligence v1) | +1.04 | [+0.06; +2.03] |
| 3407 | E07-B · karışım (birincil) − E06-B (kayıtlı; Mini-Intelligence v1) | +1.04 | [+0.06; +2.03] |
| 3407 | E07-A · D423 ham − E06-A (kayıtlı) | +0.84 | [-0.12; +1.80] |
| 3407 | E07-B · karışım (birincil) − Dfull · derin, tam | +1.10 | [+0.14; +2.03] |
| 3407 | E07-B · eşikli (b) − E07-A · eşikli | +0.00 | [+0.00; +0.00] |
| 3407 | E07-B · eşikli (b) − E07-B · karışım (birincil) | +0.00 | [+0.00; +0.00] |
| 3407 | E07-B · karışım (birincil) − kNN · baş, k = 32, fit havuzu | +3.51 | [+2.26; +4.76] |
| 3407 | E07-A · D423 ham − kNN · baş, k = 32, fit havuzu | +3.51 | [+2.26; +4.76] |

## Testte w eğrisi (c; yalnız duyarlılık, seçimde kullanılmadı)

| w | Sample-Avg (5 bölme) | Dataset-Avg (5 bölme) | 42 Sample-Avg | 999 Sample-Avg | 2024 Sample-Avg | 2025 Sample-Avg | 3407 Sample-Avg | livecodebench Sample-Avg | arcc Sample-Avg |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0,0 | 69.09 | 70.25 | 68.55 | 68.84 | 70.32 | 69.49 | 68.25 | 39.53 | 93.86 |
| 0,1 | 69.54 | 70.70 | 69.19 | 69.45 | 70.41 | 69.78 | 68.86 | 40.09 | 94.11 |
| 0,2 | 69.94 | 71.12 | 69.51 | 69.83 | 71.01 | 70.01 | 69.35 | 39.05 | 94.11 |
| 0,3 | 70.20 | 71.31 | 69.45 | 70.06 | 71.45 | 70.27 | 69.79 | 38.20 | 93.94 |
| 0,4 | 70.34 | 71.56 | 69.39 | 70.14 | 71.57 | 70.62 | 69.96 | 35.45 | 94.11 |
| 0,5 | 70.69 | 72.10 | 69.71 | 70.32 | 71.80 | 70.85 | 70.77 | 33.18 | 94.03 |
| 0,6 | 70.82 | 72.35 | 69.94 | 70.20 | 71.83 | 70.74 | 71.38 | 29.67 | 94.03 |
| 0,7 | 70.95 | 72.43 | 70.09 | 70.29 | 71.91 | 70.59 | 71.88 | 28.06 | 93.77 |
| 0,8 | 71.20 | 72.71 | 70.32 | 70.81 | 72.00 | 70.79 | 72.08 | 27.87 | 94.03 |
| 0,9 | 70.96 | 72.64 | 70.23 | 70.64 | 71.36 | 70.91 | 71.67 | 27.87 | 94.20 |
| 1,0 | 70.78 | 72.40 | 70.09 | 70.35 | 70.72 | 70.97 | 71.76 | 27.87 | 94.03 |

w = 0 kNN tek başına (fit havuzu), w = 1 E07-A'dır.

## Uyum analizi (E07-A ile kNN, fit havuzu)

| Bölme | Sorgu | Aynı model (%) | Doğruluk: uyuştuğunda | Uyuşmayan | A doğruluğu | kNN doğruluğu | B doğruluğu | B → A'nın modeli | B → kNN'nin modeli | B → üçüncü model |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 42 | 3450 | 29.94 | 74.73 | 2417 | 68.10 | 65.91 | 67.19 | 491 | 1655 | 271 |
| 999 | 3450 | 31.25 | 72.36 | 2372 | 69.44 | 67.24 | 69.35 | 1257 | 689 | 426 |
| 2024 | 3450 | 30.43 | 72.38 | 2400 | 70.00 | 69.42 | 71.71 | 1276 | 852 | 272 |
| 2025 | 3448 | 33.27 | 77.51 | 2301 | 67.71 | 65.49 | 66.67 | 556 | 1550 | 195 |
| 3407 | 3449 | 30.12 | 74.59 | 2410 | 70.54 | 65.52 | 70.54 | 2410 | 0 | 0 |
| livecodebench | 1055 | 34.69 | 37.98 | 689 | 22.50 | 40.35 | 30.62 | 544 | 100 | 45 |
| arcc | 1172 | 8.70 | 95.10 | 1070 | 93.93 | 93.74 | 94.02 | 118 | 811 | 141 |
| **5 bölme (toplam / ortalama)** | 17247 | 31.00 | 74.31 | 11900 | 69.16 | 66.72 | 69.09 | 5990 | 4746 | 1164 |

Uyuşmayan sorgularda (5 bölme toplamı): yalnız A doğru 1225, yalnız kNN doğru 934, ikisi de doğru 7006, ikisi de yanlış 2735. B, A'nın modelini seçtiğinde doğruluk 75.31, kNN'nin modelini seçtiğinde 65.20 (bölme ortalaması).

## Girdisi değişen sorgular (içerik > 423 token)

| Yöntem | Alt küme | Tümleyen |
|---|---:|---:|
| E07-A · D423 ham | 67.18 | 72.68 |
| E07-A · eşikli | 67.18 | 72.11 |
| kNN · baş, k = 32, fit havuzu | 66.41 | 70.51 |
| kNN · baş, k = 32, fit + doğrulama havuzu | 66.37 | 70.86 |
| E07-B · karışım (birincil) | 67.72 | 72.34 |
| E07-B · eşikli (b) | 67.73 | 72.35 |
| E06-B (kayıtlı; Mini-Intelligence v1) | 66.78 | 71.86 |
| Best Single · dış eğitim | 64.26 | 68.03 |

| Kıyas | Δ alt küme | GA > 0 | GA < 0 | Δ tümleyen | GA > 0 | GA < 0 |
|---|---:|---:|---:|---:|---:|---:|
| E07-B · karışım (birincil) − E07-A · D423 ham | +0.54 | 2024 | — | -0.35 | — | — |
| E07-B · karışım (birincil) − kNN · baş, k = 32, fit havuzu | +1.31 | 3407 | — | +1.82 | 42, 999, 2024, 2025, 3407 | — |
| E07-A · D423 ham − kNN · baş, k = 32, fit havuzu | +0.77 | 3407 | — | +2.17 | 42, 999, 2025, 3407 | — |

## Veri kümesi bazında doğruluk (beş bölmenin ortalaması, %)

| Veri kümesi | E07-A · D423 ham | kNN · baş, k = 32, fit havuzu | kNN · baş, k = 32, fit + doğrulama havuzu | E07-B · karışım (birincil) | E07-B · eşikli (b) | E06-B (kayıtlı; Mini-Intelligence v1) | Best Single · dış eğitim | Dataset-Oracle (test kümesinde) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| aime | 71.11 | 68.89 | 70.00 | 65.56 | 71.11 | 71.11 | 73.33 | 82.22 |
| bbh | 90.31 | 91.23 | 91.05 | 90.68 | 90.56 | 89.38 | 83.83 | 89.07 |
| emorynlp | 38.72 | 37.58 | 36.81 | 38.63 | 38.91 | 38.15 | 39.58 | 41.40 |
| finqa | 73.87 | 71.60 | 71.37 | 74.04 | 74.33 | 73.87 | 74.51 | 74.51 |
| gpqa | 58.67 | 53.33 | 55.67 | 56.33 | 56.00 | 54.67 | 54.00 | 59.33 |
| humaneval | 77.60 | 74.40 | 74.00 | 77.60 | 77.60 | 74.40 | 58.40 | 77.60 |
| kandk | 80.19 | 76.49 | 75.73 | 79.15 | 79.43 | 79.62 | 75.36 | 79.62 |
| korbench | 60.51 | 60.93 | 61.31 | 61.41 | 61.31 | 60.51 | 54.28 | 58.54 |
| livecodebench | 66.94 | 65.93 | 66.31 | 67.13 | 67.82 | 66.37 | 67.57 | 67.76 |
| math500 | 93.47 | 89.60 | 91.47 | 92.80 | 93.33 | 93.47 | 93.47 | 95.87 |
| mathbench | 95.56 | 93.78 | 93.33 | 94.67 | 94.67 | 93.33 | 92.89 | 97.33 |
| mbpp | 75.15 | 72.22 | 71.88 | 74.95 | 74.95 | 73.11 | 53.92 | 75.49 |
| medqa | 79.69 | 77.70 | 77.75 | 79.48 | 78.59 | 78.95 | 77.80 | 79.90 |
| meld | 53.14 | 51.62 | 53.08 | 53.51 | 53.68 | 53.89 | 53.51 | 56.11 |
| mmlupro | 71.13 | 68.47 | 68.80 | 70.80 | 70.13 | 69.40 | 67.73 | 71.33 |

## Olasılık kalitesi (test; 20 aday üzerinde ortalama)

| Bölme | Olasılık | Brier | Log kaybı |
|---|---:|---:|---:|
| 42 | A | 0.1924 | 0.5628 |
| 42 | kNN | 0.2107 | 0.6304 |
| 42 | B | 0.1983 | 0.5754 |
| 42 | B_bce | 0.1908 | 0.5579 |
| 42 | kNN_fv | 0.2115 | 0.6346 |
| 42 | B_fv | 0.1987 | 0.5758 |
| 999 | A | 0.1909 | 0.5570 |
| 999 | kNN | 0.2037 | 0.5979 |
| 999 | B | 0.1892 | 0.5530 |
| 999 | B_bce | 0.1893 | 0.5529 |
| 999 | kNN_fv | 0.2068 | 0.6113 |
| 999 | B_fv | 0.1891 | 0.5527 |
| 2024 | A | 0.1971 | 0.5753 |
| 2024 | kNN | 0.2082 | 0.6183 |
| 2024 | B | 0.1910 | 0.5573 |
| 2024 | B_bce | 0.1910 | 0.5573 |
| 2024 | kNN_fv | 0.2117 | 0.6230 |
| 2024 | B_fv | 0.1908 | 0.5566 |
| 2025 | A | 0.1946 | 0.5665 |
| 2025 | kNN | 0.2130 | 0.6206 |
| 2025 | B | 0.2000 | 0.5775 |
| 2025 | B_bce | 0.1926 | 0.5614 |
| 2025 | kNN_fv | 0.2124 | 0.6210 |
| 2025 | B_fv | 0.1996 | 0.5768 |
| 3407 | A | 0.1925 | 0.5606 |
| 3407 | kNN | 0.2082 | 0.6166 |
| 3407 | B | 0.1925 | 0.5606 |
| 3407 | B_bce | 0.1916 | 0.5588 |
| 3407 | kNN_fv | 0.2079 | 0.6110 |
| 3407 | B_fv | 0.1925 | 0.5606 |
| livecodebench | A | 0.2454 | 0.7146 |
| livecodebench | kNN | 0.2594 | 0.7602 |
| livecodebench | B | 0.2406 | 0.6838 |
| livecodebench | B_bce | 0.2407 | 0.6899 |
| livecodebench | kNN_fv | 0.2566 | 0.7462 |
| livecodebench | B_fv | 0.2388 | 0.6793 |
| arcc | A | 0.1391 | 0.4453 |
| arcc | kNN | 0.1781 | 0.5539 |
| arcc | B | 0.1530 | 0.4775 |
| arcc | B_bce | 0.1425 | 0.4534 |
| arcc | kNN_fv | 0.1833 | 0.5777 |
| arcc | B_fv | 0.1549 | 0.4814 |
| **5 bölme ortalaması** | A | 0.1935 | 0.5644 |
| **5 bölme ortalaması** | kNN | 0.2088 | 0.6168 |
| **5 bölme ortalaması** | B | 0.1942 | 0.5648 |
| **5 bölme ortalaması** | B_bce | 0.1910 | 0.5577 |
| **5 bölme ortalaması** | kNN_fv | 0.2101 | 0.6202 |
| **5 bölme ortalaması** | B_fv | 0.1941 | 0.5645 |

kNN tahmini 0 ya da 1 olabilir; log kaybı E06'daki gibi 1e-12 kırpmasıyla hesaplandı.

## Aktarım (tek veri kümesi; Sample-Avg = Dataset-Avg)

| Yöntem | livecodebench | arcc |
|---|---:|---:|
| E07-A · D423 ham | 27.87 | 94.03 |
| E07-A · eşikli | 27.87 | 94.03 |
| kNN · baş, k = 32, fit havuzu | 39.53 | 93.86 |
| kNN · baş, k = 32, fit + doğrulama havuzu | 39.43 | 93.69 |
| E07-B · karışım (birincil) | 33.18 | 94.11 |
| E07-B · eşikli (b) | 44.17 | 93.94 |
| E07-B · w BCE ile (a) | 27.87 | 93.77 |
| E07-B · test komşuları fit + doğrulama | 32.70 | 93.86 |
| E07-B · k = 8 (d) | 28.15 | 93.94 |
| E07-B · k = 16 (d) | 37.82 | 94.03 |
| E07-B · k = 64 (d) | 38.67 | 94.03 |
| E06-A (kayıtlı) | 38.58 | 93.94 |
| E06-B (kayıtlı; Mini-Intelligence v1) | 36.49 | 93.69 |
| Dfull · derin, tam | 39.91 | 94.20 |
| Best Single · dış eğitim | 67.68 | 93.77 |
| Best Single · %85 eğitim kısmı | 67.68 | 93.77 |
| E05 kNN · baş (kayıtlı) | 39.43 | 93.69 |
| E05 kNN · baş+son | 31.28 | 93.77 |
| E05 hibrit | 38.42 | 93.66 |
| Oracle (sorgu bazında) | 80.76 | 97.44 |

| Kıyas | livecodebench | arcc |
|---|---:|---:|
| E07-B · karışım (birincil) − E07-A · D423 ham | +5.31 [+3.98; +6.82] | +0.09 [-0.85; +1.02] |
| E07-B · eşikli (b) − E07-A · eşikli | +16.30 [+14.12; +18.67] | -0.09 [-1.11; +0.94] |
| E07-B · karışım (birincil) − kNN · baş, k = 32, fit havuzu | -6.35 [-8.82; -3.88] | +0.26 [-0.09; +0.60] |
| E07-A · D423 ham − Best Single · dış eğitim | -39.81 [-43.13; -36.68] | +0.26 [-0.77; +1.28] |
| E07-A · eşikli − Best Single · dış eğitim | -39.81 [-43.13; -36.68] | +0.26 [-0.77; +1.28] |
| E07-B · karışım (birincil) − Best Single · dış eğitim | -34.50 [-37.63; -31.37] | +0.34 [-0.26; +1.02] |
| E07-B · eşikli (b) − Best Single · dış eğitim | -23.51 [-26.26; -20.85] | +0.17 [-0.34; +0.68] |
| kNN · baş, k = 32, fit havuzu − Best Single · dış eğitim | -28.15 [-31.18; -25.12] | +0.09 [-0.60; +0.77] |
| kNN · baş, k = 32, fit + doğrulama havuzu − Best Single · dış eğitim | -28.25 [-31.37; -25.31] | -0.09 [-0.94; +0.77] |
| E07-B · karışım (birincil) − E06-B (kayıtlı; Mini-Intelligence v1) | -3.32 [-5.59; -0.95] | +0.43 [-0.60; +1.45] |

Aktarımda kNN · baş (kayıtlı) E06'nın dış eğitim havuzuyla yeniden hesapladığı değerdir.

## Eşiğin değiştirdiği kararlar (E07-B)

| Bölme | Kol | Sorgu | Eşik tetiklendi | Model değişti | Düzeltti | Bozdu | Eşik |
|---|---:|---:|---:|---:|---:|---:|---:|
| 42 | B | 3450 | 1884 | 683 | 50 | 45 | 0.025 |
| 999 | B | 3450 | 0 | 0 | 0 | 0 | 0.0 |
| 2024 | B | 3450 | 2609 | 1255 | 77 | 104 | 0.05 |
| 2025 | B | 3448 | 2103 | 1040 | 82 | 58 | 0.05 |
| 3407 | B | 3449 | 0 | 0 | 0 | 0 | 0.0 |
| livecodebench | B | 1055 | 393 | 367 | 125 | 9 | 0.1 |
| arcc | B | 1172 | 876 | 133 | 2 | 4 | 0.01 |

## Oracle bağlamı (beş resmî bölme)

| Yöntem | Sample-Avg | Dataset-Avg | Oracle − yöntem (Sample) | Dataset-Oracle − yöntem (Dataset) |
|---|---:|---:|---:|---:|
| E07-A · D423 ham | 70.78 | 72.40 | +19.39 | +1.34 |
| kNN · baş, k = 32, fit havuzu | 69.09 | 70.25 | +21.08 | +3.49 |
| E07-B · karışım (birincil) | 70.74 | 71.78 | +19.44 | +1.96 |
| Best Single · dış eğitim | 66.72 | 68.01 | +23.45 | +5.73 |

Oracle: Sample-Avg 90.17; Dataset-Oracle (her veri kümesinde testte en iyi tek model): Dataset-Avg 73.74. Yalnız bağlam.

## Literatür bağlamı (yalnız bağlam; anlamlılık iddiası yok)

LLMRouterBench Table 13'te yayımlanan Dataset-Avg değerleri (E05 README Bulgu 9; bu repoda yeniden üretilmedi): RouterDC %61.33, GraphRouter %70.29, EmbedLLM %71.24, MODEL-SAT %71.88, Avengers %71.94. E07-A %72.40, E07-B %71.78.

