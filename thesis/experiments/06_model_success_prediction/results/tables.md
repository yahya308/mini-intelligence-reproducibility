# E06 değerlendirme

## Beş resmî bölmenin ortalaması

| Yöntem | Sample-Avg | Dataset-Avg |
|---|---:|---:|
| A · dondurulmuş | 70.08% | 71.27% |
| B · kısmi fine-tuning | 70.10% | 71.35% |
| A · eşikli | 69.94% | 71.16% |
| B · eşikli | 69.91% | 71.32% |
| Best Single · dış eğitim | 66.72% | 68.01% |
| Best Single · ağırlıkların eğitildiği altküme | 66.72% | 68.01% |
| E05 kNN · baş | 69.31% | 70.57% |
| E05 kNN · baş+son | 69.03% | 70.33% |
| E05 hibrit · baş+son | 69.73% | 70.48% |

## Birincil eşleştirilmiş kıyas

| Tohum | Sorgu | A | B | Eşikli A | Eşikli B | B − A (puan) | %95 GA |
|---|---:|---:|---:|---:|---:|---:|---:|
| 42 | 3450 | 69.16% | 68.87% | 68.67% | 68.49% | -0.29 | [-0.87, +0.32] |
| 999 | 3450 | 69.04% | 69.22% | 69.28% | 69.45% | +0.17 | [-0.38, +0.67] |
| 2024 | 3450 | 71.30% | 71.33% | 70.26% | 70.99% | +0.03 | [-0.46, +0.49] |
| 2025 | 3448 | 69.95% | 70.36% | 70.59% | 69.75% | +0.41 | [-0.41, +1.28] |
| 3407 | 3449 | 70.92% | 70.72% | 70.89% | 70.86% | -0.20 | [-0.72, +0.32] |

## Eğitim dışında bırakılan veri kümeleri

| Yöntem | LiveCodeBench | ARC-Challenge |
|---|---:|---:|
| A · dondurulmuş | 38.58% | 93.94% |
| B · kısmi fine-tuning | 36.49% | 93.69% |
| A · eşikli | 45.40% | 93.94% |
| B · eşikli | 38.10% | 93.52% |
| Best Single · dış eğitim | 67.68% | 93.77% |
| Best Single · ağırlıkların eğitildiği altküme | 67.68% | 93.77% |
| E05 kNN · baş (iki kümede yeniden uygulandı) | 39.43% | 93.69% |
| E05 kNN · baş+son (ARC'de yeniden uygulandı) | 31.28% | 93.77% |
| E05 hibrit · baş+son (ARC için yeniden uygulandı) | 38.42% | 93.66% |

Her iki aktarım kümesinde tek veri kümesi bulunduğundan Sample-Avg ve Dataset-Avg aynıdır.

“Yeniden uygulandı” işaretli değerler E05 sonucu değildir; E05 yöntemi bu deneyde aynı aktarım eğitim kümesiyle yeniden çalıştırıldı. LiveCodeBench'teki E05 kNN · baş+son ve E05 hibrit değerleri E05'in kayıtlı aktarım çıktısından okunur.

## Eşiğin değiştirdiği kararlar

| Bölme | Kol | Sorgu | Eşik tetiklendi | Model değişti | Düzeltti | Bozdu |
|---|---:|---:|---:|---:|---:|---:|
| 42 | A | 3450 | 2337 | 1294 | 110 | 127 |
| 42 | B | 3450 | 2488 | 1428 | 119 | 132 |
| 999 | A | 3450 | 1068 | 388 | 27 | 19 |
| 999 | B | 3450 | 1707 | 918 | 78 | 70 |
| 2024 | A | 3450 | 2928 | 2081 | 175 | 211 |
| 2024 | B | 3450 | 1859 | 953 | 73 | 85 |
| 2025 | A | 3448 | 1849 | 1334 | 103 | 81 |
| 2025 | B | 3448 | 2742 | 2043 | 164 | 185 |
| 3407 | A | 3449 | 1213 | 292 | 20 | 21 |
| 3407 | B | 3449 | 1068 | 292 | 26 | 21 |
| livecodebench | A | 1055 | 468 | 330 | 92 | 20 |
| livecodebench | B | 1055 | 276 | 130 | 24 | 7 |
| arcc | A | 1172 | 0 | 0 | 0 | 0 |
| arcc | B | 1172 | 236 | 228 | 2 | 4 |

Tüm yöntemlerin sorgu ve veri kümesi ağırlıklı eşleştirilmiş farkları, %95 aralıklar ve 20 adayın başarı tahminleri üzerinde ortalanmış Brier ve log kayıpları summary.json dosyasındadır. Beş resmî test bölmesi örtüşür.
