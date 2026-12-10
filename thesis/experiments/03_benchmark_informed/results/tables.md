# E03 sonuç tabloları (evaluate.py tarafından üretildi)

## Ana sonuçlar (test bölmesi, 5 seed)

| Yöntem | Sample-Avg (%) | Dataset-Avg (%) |
|---|---:|---:|
| E01 · sadece model adları | 47.76 ± 0.32 | 44.70 |
| E02a · profil tablosu (kayıtlı sonuç) | 56.81 ± 0.40 | 58.08 |
| E02a · profil tablosu (E03'ün Laya çıktısıyla) | 56.81 ± 0.40 | 58.08 |
| E03 · Fikir 1: öğrenilmiş tablo (sert karar) | 67.69 ± 0.77 | 68.47 |
| E03 · Fikir 1+2: + yumuşak karar | 67.46 ± 0.86 | 68.62 |
| E03 · Fikir 1+3: + güvenli geri dönüş | 67.46 ± 0.81 | 68.28 |
| E03 · Fikir 1+2+3 (ana sonuç) | 67.40 ± 0.73 | 68.51 |
| Best Single (eğitimde seçilen) | 66.72 ± 0.87 | 68.01 |
| Random Expected | 49.10 ± 0.49 | 48.22 |
| Best Single (test içinde seçilen) | 66.72 ± 0.87 | 68.01 |
| Dataset Oracle | 71.30 ± 0.60 | 73.74 |
| Query Oracle | 90.17 ± 0.50 | 91.64 |
| (Analiz) Tür kusursuz + öğrenilmiş tablo | 67.94 ± 0.57 | 69.20 |
| (Analiz) Dataset kusursuz + öğrenilmiş tablo | 70.34 ± 0.57 | 71.79 |

## Eşleştirilmiş bootstrap farkları (seed başına, puan)

| Karşılaştırma | Ortalama fark | GA > 0 olan seed | GA < 0 olan seed |
|---|---:|---:|---:|
| E03 · Fikir 1+2+3 (ana sonuç) − E02a · profil tablosu (kayıtlı sonuç) | +10.58 | 5/5 | 0/5 |
| E03 · Fikir 1+2+3 (ana sonuç) − Best Single (eğitimde seçilen) | +0.68 | 3/5 | 0/5 |
| E03 · Fikir 1+2+3 (ana sonuç) − E01 · sadece model adları | +19.64 | 5/5 | 0/5 |
| E03 · Fikir 1+2+3 (ana sonuç) − Random Expected | +18.30 | 5/5 | 0/5 |
| E03 · Fikir 1: öğrenilmiş tablo (sert karar) − E02a · profil tablosu (kayıtlı sonuç) | +10.88 | 5/5 | 0/5 |
| E03 · Fikir 1: öğrenilmiş tablo (sert karar) − Best Single (eğitimde seçilen) | +0.97 | 1/5 | 0/5 |
| E03 · Fikir 1+2+3 (ana sonuç) − E03 · Fikir 1: öğrenilmiş tablo (sert karar) | -0.29 | 0/5 | 0/5 |

## Öğrenilen tablo örneği (seed 42, sıra 0)

| Tür | Eğitim sorgusu | Uzman model | Uzman doğruluk (%) | Best Single doğruluk (%) | CV kazancı (puan) | Geri dönüş testi | Son karar |
|---|---:|---:|---:|---:|---:|---:|---:|
| math | 1151 | NVIDIA-Nemotron-Nano-9B-v2 | 76.37 | 74.20 | +2.17 | geçti | NVIDIA-Nemotron-Nano-9B-v2 |
| code | 1001 | GLM-Z1-9B-0414 | 66.13 | 63.74 | +2.40 | geçti | GLM-Z1-9B-0414 |
| medical | 842 | DeepSeek-R1-0528-Qwen3-8B | 80.05 | 77.91 | +2.14 | geçti | DeepSeek-R1-0528-Qwen3-8B |
| finance | 870 | Qwen3-8B | 74.37 | 74.37 | +0.00 | geçmedi | Qwen3-8B |
| science | 305 | DeepSeek-R1-0528-Qwen3-8B | 83.28 | 79.02 | +4.26 | geçti | DeepSeek-R1-0528-Qwen3-8B |
| logic | 2526 | Qwen3-8B | 68.73 | 68.73 | +0.00 | geçmedi | Qwen3-8B |
| emotion | 1309 | glm-4-9b-chat | 50.27 | 49.96 | -2.52 | geçmedi | Qwen3-8B |
| general | 27 | GLM-Z1-9B-0414 | 81.48 | 77.78 | -7.41 | geçmedi | Qwen3-8B |

## Tablonun kararlılığı (5 seed × 3 sıra)

| Tür | En sık son karar | Oran | Uzmanın geçtiği oran |
|---|---:|---:|---:|
| math | GLM-Z1-9B-0414 | 53% | 80% |
| code | GLM-Z1-9B-0414 | 73% | 73% |
| medical | DeepSeek-R1-0528-Qwen3-8B | 100% | 100% |
| finance | Qwen3-8B | 100% | 0% |
| science | DeepSeek-R1-0528-Qwen3-8B | 100% | 100% |
| logic | Qwen3-8B | 100% | 0% |
| emotion | Qwen3-8B | 73% | 27% |
| general | Qwen3-8B | 100% | 0% |

## E03 (ana sonuç) test sorgularını nereye yönlendirdi

| Model | Oran |
|---|---:|
| Qwen3-8B | 71.60% |
| DeepSeek-R1-0528-Qwen3-8B | 13.30% |
| GLM-Z1-9B-0414 | 10.10% |
| glm-4-9b-chat | 2.81% |
| NVIDIA-Nemotron-Nano-9B-v2 | 2.19% |

## Fikir 2 ve 3 kararı ne kadar değiştirdi

| Ölçüt | Değer |
|---|---:|
| E03 · Fikir 1+2: + yumuşak karar: sert karardan farklı model seçilen test sorgusu | 21.60% |
| E03 · Fikir 1+3: + güvenli geri dönüş: sert karardan farklı model seçilen test sorgusu | 16.51% |
| E03 · Fikir 1+2+3 (ana sonuç): sert karardan farklı model seçilen test sorgusu | 26.73% |
| Laya tür olasılığı (en yüksek), ortalama | 0.772 |
| Laya tür olasılığı (en yüksek), medyan | 0.836 |
| En yüksek olasılığı 0,5'in altında olan sorgu | 13.76% |
| En yüksek olasılığı 0,9'un üstünde olan sorgu | 39.47% |

## Dataset bazlı (test, 5 seed ortalaması)

| Dataset | e02a | e03 | best_single | dataset_oracle |
|---|---:|---:|---:|---:|
| aime | 47.17 | 70.74 | 73.33 | 82.22 |
| bbh | 70.45 | 84.03 | 83.83 | 89.07 |
| emorynlp | 36.46 | 39.17 | 39.58 | 41.40 |
| finqa | 68.71 | 74.51 | 74.51 | 74.51 |
| gpqa | 44.54 | 55.11 | 54.00 | 59.33 |
| humaneval | 71.48 | 58.40 | 58.40 | 77.60 |
| kandk | 44.91 | 75.36 | 75.36 | 79.62 |
| korbench | 41.81 | 55.06 | 54.28 | 58.54 |
| livecodebench | 39.29 | 66.12 | 67.57 | 67.76 |
| math500 | 86.90 | 94.36 | 93.47 | 95.87 |
| mathbench | 80.43 | 94.67 | 92.89 | 97.33 |
| mbpp | 65.14 | 58.04 | 53.92 | 75.49 |
| medqa | 70.29 | 79.84 | 77.80 | 79.90 |
| meld | 48.91 | 53.46 | 53.51 | 56.11 |
| mmlupro | 54.75 | 68.80 | 67.73 | 71.33 |

## Laya çıktısının E02a ile tutarlılığı

| Ölçüt | Değer |
|---|---:|
| order_0_same_type_as_e02a | 1.0000 |
| order_1_same_type_as_e02a | 1.0000 |
| order_2_same_type_as_e02a | 1.0000 |
| order_0_max_abs_probability_diff | 0.0000 |
| order_0_mean_abs_probability_diff | 0.0000 |
