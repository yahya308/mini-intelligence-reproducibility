# E06 ek hesapları (`posthoc_analysis.py`)

Bu dosya `posthoc_analysis.py` ile kayıtlı E06 dosyalarından üretilir. Yeni model çalıştırması yoktur. Bölümler README'deki sırayı izler. Ham değerler `posthoc_summary.json` içindedir. SS, beş resmî bölme arasındaki standart sapmadır (ddof = 0, E05 ile aynı). GA > 0 / GA < 0 sütunları eşleştirilmiş %95 bootstrap aralığının sıfırı dışarıda bıraktığı bölmeleri listeler.

## 1. Beş resmî bölmenin ortalaması ve SS

| Yöntem | Sample-Avg ± SS | Dataset-Avg ± SS |
|---|---:|---:|
| E06-A · ham | %70,08 ± 0,91 | %71,27 ± 0,88 |
| E06-B · ham | %70,10 ± 0,92 | %71,35 ± 1,11 |
| E06-A · eşikli | %69,94 ± 0,84 | %71,16 ± 1,02 |
| E06-B · eşikli | %69,91 ± 0,93 | %71,32 ± 1,22 |
| Best Single · dış eğitim | %66,72 ± 0,87 | %68,01 ± 1,08 |
| Best Single · %85 eğitim kısmı | %66,72 ± 0,87 | %68,01 ± 1,08 |
| E05 kNN · baş | %69,31 ± 0,51 | %70,57 ± 0,99 |
| E05 kNN · baş+son | %69,03 ± 0,42 | %70,33 ± 0,75 |
| E05 hibrit · baş+son | %69,73 ± 0,41 | %70,48 ± 0,86 |

### Bölme bazında Sample-Avg (%)

| Tohum | E06-A · ham | E06-B · ham | E06-A · eşikli | E06-B · eşikli | Best Single · dış eğitim | Best Single · %85 eğitim kısmı | E05 kNN · baş | E05 kNN · baş+son | E05 hibrit · baş+son |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 42 | 69,16 | 68,87 | 68,67 | 68,49 | 66,23 | 66,23 | 68,67 | 68,87 | 69,32 |
| 999 | 69,04 | 69,22 | 69,28 | 69,45 | 65,71 | 65,71 | 69,10 | 68,81 | 69,15 |
| 2024 | 71,30 | 71,33 | 70,26 | 70,99 | 67,22 | 67,22 | 70,17 | 69,83 | 70,08 |
| 2025 | 69,95 | 70,36 | 70,59 | 69,75 | 66,27 | 66,27 | 69,52 | 69,03 | 70,09 |
| 3407 | 70,92 | 70,72 | 70,89 | 70,86 | 68,16 | 68,16 | 69,09 | 68,63 | 70,01 |

### Bölme bazında Dataset-Avg (%)

| Tohum | E06-A · ham | E06-B · ham | E06-A · eşikli | E06-B · eşikli | Best Single · dış eğitim | Best Single · %85 eğitim kısmı | E05 kNN · baş | E05 kNN · baş+son | E05 hibrit · baş+son |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 42 | 69,98 | 69,32 | 69,40 | 69,17 | 66,73 | 66,73 | 69,27 | 69,44 | 69,43 |
| 999 | 70,50 | 71,03 | 70,67 | 70,81 | 67,20 | 67,20 | 69,63 | 69,70 | 69,62 |
| 2024 | 72,29 | 72,31 | 71,62 | 72,36 | 68,29 | 68,29 | 71,56 | 70,87 | 70,78 |
| 2025 | 71,90 | 72,17 | 72,12 | 71,78 | 67,99 | 67,99 | 71,73 | 71,47 | 71,79 |
| 3407 | 71,69 | 71,92 | 72,00 | 72,46 | 69,86 | 69,86 | 70,66 | 70,20 | 70,76 |

## 2. Birincil kıyas B − A, bölme bazında (Sample-Avg ve Dataset-Avg)

| Tohum | Δ Sample-Avg (puan) | %95 GA | Δ Dataset-Avg (puan) | %95 GA |
|---|---:|---:|---:|---:|
| 42 | −0,29 | [−0,87; +0,32] | −0,66 | [−1,36; −0,01] |
| 999 | +0,17 | [−0,38; +0,67] | +0,53 | [−0,14; +1,46] |
| 2024 | +0,03 | [−0,46; +0,49] | +0,02 | [−0,57; +0,62] |
| 2025 | +0,41 | [−0,41; +1,28] | +0,27 | [−0,89; +1,56] |
| 3407 | −0,20 | [−0,72; +0,32] | +0,23 | [−0,58; +1,20] |
| Ortalama | +0,02 |  | +0,08 |  |

## 3. Eşleştirilmiş farklar (beş bölmenin ortalaması)

| Kıyas | Δ Sample-Avg | GA > 0 | GA < 0 | Δ Dataset-Avg | Dataset GA > 0 | Dataset GA < 0 |
|---|---:|---:|---:|---:|---:|---:|
| E06-B · ham − E06-A · ham | +0,02 | — | — | +0,08 | — | 42 |
| E06-A · eşikli − E06-A · ham | −0,14 | — | — | −0,11 | — | — |
| E06-B · eşikli − E06-B · ham | −0,19 | — | — | −0,03 | — | — |
| E06-B · eşikli − E06-A · eşikli | −0,03 | — | — | +0,15 | — | — |
| E06-A · ham − Best Single · dış eğitim | +3,36 | 42, 999, 2024, 2025, 3407 | — | +3,26 | 42, 999, 2024, 2025 | — |
| E06-A · ham − E05 kNN · baş | +0,77 | 3407 | — | +0,70 | — | — |
| E06-A · ham − E05 kNN · baş+son | +1,04 | 2024, 3407 | — | +0,94 | — | — |
| E06-A · ham − E05 hibrit · baş+son | +0,35 | 2024 | — | +0,80 | — | — |
| E06-B · ham − Best Single · dış eğitim | +3,38 | 42, 999, 2024, 2025, 3407 | — | +3,34 | 42, 999, 2024, 2025 | — |
| E06-B · ham − E05 kNN · baş | +0,79 | 3407 | — | +0,78 | — | — |
| E06-B · ham − E05 kNN · baş+son | +1,07 | 2024, 2025, 3407 | — | +1,01 | — | — |
| E06-B · ham − E05 hibrit · baş+son | +0,37 | 2024 | — | +0,87 | — | — |
| E06-A · eşikli − Best Single · dış eğitim | +3,22 | 42, 999, 2024, 2025, 3407 | — | +3,15 | 42, 999, 2024, 2025, 3407 | — |
| E06-A · eşikli − E05 kNN · baş | +0,63 | 3407 | — | +0,59 | — | — |
| E06-A · eşikli − E05 kNN · baş+son | +0,90 | 2025, 3407 | — | +0,83 | — | — |
| E06-A · eşikli − E05 hibrit · baş+son | +0,21 | — | — | +0,69 | — | — |
| E06-B · eşikli − Best Single · dış eğitim | +3,19 | 42, 999, 2024, 2025, 3407 | — | +3,31 | 42, 999, 2024, 2025, 3407 | — |
| E06-B · eşikli − E05 kNN · baş | +0,60 | 3407 | — | +0,75 | — | — |
| E06-B · eşikli − E05 kNN · baş+son | +0,88 | 2024, 3407 | — | +0,98 | 3407 | — |
| E06-B · eşikli − E05 hibrit · baş+son | +0,18 | — | — | +0,84 | — | — |

Best Single · %85 eğitim kısmı satırları, yedi bölmenin hepsinde aynı model (Qwen3-8B) seçildiği için Best Single · dış eğitim satırlarıyla aynıdır ve gösterilmez.

### E06-A · ham − E05 hibrit · baş+son, bölme bazında

| Tohum | Δ Sample-Avg (puan) | %95 GA | Δ Dataset-Avg (puan) | %95 GA |
|---|---:|---:|---:|---:|
| 42 | −0,16 | [−1,37; +1,01] | +0,55 | [−1,19; +2,33] |
| 999 | −0,11 | [−1,19; +0,98] | +0,88 | [−0,74; +2,46] |
| 2024 | +1,23 | [+0,10; +2,34] | +1,51 | [−0,27; +3,16] |
| 2025 | −0,14 | [−1,26; +1,02] | +0,12 | [−1,84; +1,98] |
| 3407 | +0,91 | [−0,20; +1,98] | +0,93 | [−1,18; +2,93] |

### E06-B · ham − E05 hibrit · baş+son, bölme bazında

| Tohum | Δ Sample-Avg (puan) | %95 GA | Δ Dataset-Avg (puan) | %95 GA |
|---|---:|---:|---:|---:|
| 42 | −0,45 | [−1,61; +0,71] | −0,11 | [−1,87; +1,57] |
| 999 | +0,07 | [−1,04; +1,15] | +1,41 | [−0,16; +2,93] |
| 2024 | +1,26 | [+0,10; +2,35] | +1,53 | [−0,23; +3,15] |
| 2025 | +0,27 | [−0,85; +1,39] | +0,39 | [−1,57; +2,33] |
| 3407 | +0,71 | [−0,38; +1,81] | +1,15 | [−0,92; +3,20] |

## 4. Eğitim: bölme boyutları, seçilen epoch ve eşik

| Bölme | Dış eğitim | %85 eğitim | %15 doğrulama | Test | Geri dönüş modeli | A epoch | A doğr. BCE | A eşik | B epoch | B doğr. BCE | B eşik |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 42 | 8.031 | 6.825 | 1.206 | 3.450 | Qwen3-8B | 13 | 0,5753 | 0,05 | 13 | 0,5734 | 0,05 |
| 999 | 8.031 | 6.828 | 1.203 | 3.450 | Qwen3-8B | 14 | 0,5644 | 0,01 | 14 | 0,5634 | 0,025 |
| 2024 | 8.031 | 6.825 | 1.206 | 3.450 | Qwen3-8B | 8 | 0,5731 | 0,1 | 8 | 0,5732 | 0,025 |
| 2025 | 8.033 | 6.830 | 1.203 | 3.448 | Qwen3-8B | 16 | 0,5718 | 0,05 | 14 | 0,5694 | 0,1 |
| 3407 | 8.032 | 6.828 | 1.204 | 3.449 | Qwen3-8B | 15 | 0,5790 | 0,01 | 15 | 0,5793 | 0,01 |
| LiveCodeBench | 10.426 | 8.862 | 1.564 | 1.055 | Qwen3-8B | 12 | 0,5781 | 0,05 | 12 | 0,5778 | 0,025 |
| ARC-Challenge | 11.481 | 9.759 | 1.722 | 1.172 | Qwen3-8B | 15 | 0,5678 | 0 | 15 | 0,5677 | 0,025 |

### Doğrulamada eşik başına doğru yönlendirilen sorgu

Eşik sırası: ∞ (hep geri dön); 0,2; 0,1; 0,05; 0,025; 0,01; 0. Eşitlikte ilk (daha yüksek) eşik seçilir.

| Bölme | Kol | Doğrulama | ∞ (hep geri dön) | 0,2 | 0,1 | 0,05 | 0,025 | 0,01 | 0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 42 | A | 1.206 | 818 | 841 | 858 | 866 | 860 | 860 | 859 |
| 42 | B | 1.206 | 818 | 831 | 857 | 863 | 860 | 863 | 863 |
| 999 | A | 1.203 | 807 | 820 | 846 | 866 | 874 | 877 | 868 |
| 999 | B | 1.203 | 807 | 821 | 848 | 866 | 876 | 871 | 869 |
| 2024 | A | 1.206 | 820 | 840 | 856 | 851 | 846 | 845 | 848 |
| 2024 | B | 1.206 | 820 | 838 | 853 | 853 | 855 | 848 | 848 |
| 2025 | A | 1.203 | 833 | 848 | 863 | 866 | 861 | 856 | 855 |
| 2025 | B | 1.203 | 833 | 847 | 865 | 846 | 853 | 849 | 852 |
| 3407 | A | 1.204 | 787 | 809 | 817 | 828 | 828 | 832 | 832 |
| 3407 | B | 1.204 | 787 | 811 | 822 | 831 | 834 | 835 | 831 |
| LiveCodeBench | A | 1.564 | 1.052 | 1.076 | 1.095 | 1.104 | 1.104 | 1.089 | 1.083 |
| LiveCodeBench | B | 1.564 | 1.052 | 1.079 | 1.098 | 1.104 | 1.106 | 1.094 | 1.090 |
| ARC-Challenge | A | 1.722 | 1.151 | 1.184 | 1.213 | 1.217 | 1.223 | 1.229 | 1.232 |
| ARC-Challenge | B | 1.722 | 1.151 | 1.185 | 1.210 | 1.213 | 1.220 | 1.220 | 1.220 |

Eğitilen parametre: A 135.828, B 165.012 (LoRA matrisleri 29.184). Resmî bölmelerde boyut aralıkları: dış eğitim 8.031–8.033, %85 eğitim 6.825–6.830, doğrulama 1.203–1.206, test 3.448–3.450.

## 5. Eşiğin etkisi, beş resmî bölmenin toplamı

| Kol | Sorgu | Eşik tetiklendi | Model değişti | Düzeltti | Bozdu | Net |
|---|---:|---:|---:|---:|---:|---:|
| A | 17.247 | 9.395 | 5.389 | 435 | 459 | −24 |
| B | 17.247 | 9.864 | 5.634 | 460 | 493 | −33 |

## 6. Olasılık kalitesi (20 adayın başarı tahmini üzerinde ortalama)

| Bölme | Brier A | Brier B | Log kaybı A | Log kaybı B |
|---|---:|---:|---:|---:|
| 42 | 0,1974 | 0,1970 | 0,5732 | 0,5724 |
| 999 | 0,1976 | 0,1980 | 0,5736 | 0,5747 |
| 2024 | 0,2004 | 0,2001 | 0,5806 | 0,5800 |
| 2025 | 0,1988 | 0,1984 | 0,5776 | 0,5765 |
| 3407 | 0,1987 | 0,1978 | 0,5755 | 0,5735 |
| LiveCodeBench | 0,2373 | 0,2414 | 0,7071 | 0,7179 |
| ARC-Challenge | 0,1893 | 0,1955 | 0,5622 | 0,5753 |
| Beş resmî bölmenin ortalaması | 0,1986 | 0,1983 | 0,5761 | 0,5754 |
| Sabit 0,5 tahmini (matematiksel referans) | 0,2500 | 0,2500 | 0,6931 | 0,6931 |

## 7. Aktarım: eşleştirilmiş farklar ve %95 GA (Sample-Avg)

### LiveCodeBench (1.055 test, 10.426 dış eğitim sorgusu)

| Kıyas | Δ (puan) | %95 GA |
|---|---:|---:|
| E06-B · ham − E06-A · ham | −2,09 | [−3,41; −0,66] |
| E06-A · eşikli − E06-A · ham | +6,82 | [+4,93; +8,82] |
| E06-B · eşikli − E06-B · ham | +1,61 | [+0,57; +2,66] |
| E06-B · eşikli − E06-A · eşikli | −7,30 | [−9,00; −5,59] |
| E06-A · ham − Best Single · dış eğitim | −29,10 | [−32,23; −25,97] |
| E06-A · ham − E05 kNN · baş | −0,85 | [−3,98; +2,09] |
| E06-A · ham − E05 kNN · baş+son | +7,30 | [+4,45; +10,14] |
| E06-A · ham − E05 hibrit · baş+son | +0,16 | [−2,21; +2,43] |
| E06-B · ham − Best Single · dış eğitim | −31,18 | [−34,22; −28,15] |
| E06-B · ham − E05 kNN · baş | −2,94 | [−6,07; +0,09] |
| E06-B · ham − E05 kNN · baş+son | +5,21 | [+2,46; +7,96] |
| E06-B · ham − E05 hibrit · baş+son | −1,93 | [−4,11; +0,28] |
| E06-A · eşikli − Best Single · dış eğitim | −22,27 | [−24,93; −19,71] |
| E06-A · eşikli − E05 kNN · baş | +5,97 | [+2,75; +9,19] |
| E06-A · eşikli − E05 kNN · baş+son | +14,12 | [+11,09; +17,16] |
| E06-A · eşikli − E05 hibrit · baş+son | +6,98 | [+4,49; +9,38] |
| E06-B · eşikli − Best Single · dış eğitim | −29,57 | [−32,42; −26,54] |
| E06-B · eşikli − E05 kNN · baş | −1,33 | [−4,45; +1,71] |
| E06-B · eşikli − E05 kNN · baş+son | +6,82 | [+3,89; +9,67] |
| E06-B · eşikli − E05 hibrit · baş+son | −0,32 | [−2,65; +1,99] |

### ARC-Challenge (1.172 test, 11.481 dış eğitim sorgusu)

| Kıyas | Δ (puan) | %95 GA |
|---|---:|---:|
| E06-B · ham − E06-A · ham | −0,26 | [−0,94; +0,34] |
| E06-A · eşikli − E06-A · ham | 0,00 | [0,00; 0,00] |
| E06-B · eşikli − E06-B · ham | −0,17 | [−0,60; +0,26] |
| E06-B · eşikli − E06-A · eşikli | −0,43 | [−1,11; +0,26] |
| E06-A · ham − Best Single · dış eğitim | +0,17 | [−0,85; +1,11] |
| E06-A · ham − E05 kNN · baş | +0,26 | [−0,85; +1,37] |
| E06-A · ham − E05 kNN · baş+son | +0,17 | [−0,86; +1,28] |
| E06-A · ham − E05 hibrit · baş+son | +0,28 | [−0,77; +1,34] |
| E06-B · ham − Best Single · dış eğitim | −0,09 | [−1,19; +0,94] |
| E06-B · ham − E05 kNN · baş | 0,00 | [−1,11; +1,11] |
| E06-B · ham − E05 kNN · baş+son | −0,09 | [−1,11; +0,94] |
| E06-B · ham − E05 hibrit · baş+son | +0,03 | [−0,97; +1,05] |
| E06-A · eşikli − Best Single · dış eğitim | +0,17 | [−0,85; +1,11] |
| E06-A · eşikli − E05 kNN · baş | +0,26 | [−0,85; +1,37] |
| E06-A · eşikli − E05 kNN · baş+son | +0,17 | [−0,86; +1,28] |
| E06-A · eşikli − E05 hibrit · baş+son | +0,28 | [−0,77; +1,34] |
| E06-B · eşikli − Best Single · dış eğitim | −0,26 | [−1,19; +0,60] |
| E06-B · eşikli − E05 kNN · baş | −0,17 | [−1,28; +0,94] |
| E06-B · eşikli − E05 kNN · baş+son | −0,26 | [−1,37; +0,85] |
| E06-B · eşikli − E05 hibrit · baş+son | −0,14 | [−1,19; +0,94] |

## 8. Süreler ve bellek

| Betik | Başlangıç (UTC+3) | Bitiş (UTC+3) | Süre (sn) |
|---|---:|---:|---:|
| extract.py | 16:26:01 | 16:28:40 | 159,3 |
| train.py | 16:29:00 | 16:29:47 | 46,8 |
| compare_e05_arc.py fit | 16:30:05 | 16:30:35 | 30,2 |
| compare_e05_arc.py signals | 16:30:36 | 16:31:29 | 53,2 |
| compare_e05_arc.py score | 16:31:30 | 16:31:30 | 0,6 |
| evaluate.py | 16:31:40 | 16:32:05 | 25,4 |
| release_check.py | 16:50:43 | 16:58:34 | 470,7 |

- `compare_e05_arc.py`, ilk aşamanın başlangıcından son aşamanın bitişine: 85,0 sn.
- `extract.py` kodlayıcı ileri geçişleri: 155,7 sn. `train.py` kayıtlı toplam süre: 46,75 sn; 14 kolun eğitim süreleri toplamı 26,8 sn.
- En yüksek GPU belleği, `extract.py`: 1.842.980.352 bayt = 1,84 GB = 1,72 GiB.
- En yüksek GPU belleği, `release_check.py`: 1.706.957.824 bayt = 1,71 GB = 1,59 GiB.

| release_check modu | Süre (sn) | Prompt başına (ms) |
|---|---:|---:|
| d | 6,33 | 5,4 |
| b | 23,65 | 20,2 |
| e | 51,11 | 43,6 |
| c | 361,64 | 308,6 |

Yönlendiricinin yüklenmesi (release_check süreci içinde): CUDA 1,35 sn, CPU 0,79 sn. Mod a 251 batch çalıştırdı; bu batch'ler ARC dışı girdiler de içerdiği için prompt başına süre verilmez.

## 9. Checkpoint'ler ve yayın kontrolü

- `artifacts/checkpoints/`: 14 dosya, toplam 8.508.535 bayt (8,51 MB). Her dosyanın SHA-256 özeti `training_info.json` ile, `arcc_B.pt` özeti `release_check.json` ile aynıdır.

| Kıyas (referans: mod a) | Ham seçimi değişen | Eşikli seçimi değişen | maks. \|Δp\| | ort. \|Δp\| |
|---|---:|---:|---:|---:|
| b-a | 34 | 45 | 0,0752 | 0,00487 |
| c-a | 38 | 46 | 0,101 | 0,00468 |
| d-a | 0 | 1 | 0,0306 | 0,000118 |
| e-a | 0 | 1 | 0,0306 | 0,000166 |
| a_repeat-a | 0 | 0 | 0 | 0 |

Bütün modlarda yönlendirilmiş ARC doğruluğu (ham ve eşikli): %93,52–%93,77 (1.172 sorgu).

## Girdi dosyaları (SHA-256)

| Dosya | SHA-256 |
|---|---:|
| results/summary.json | `713cf2e2b6c57dc36662ebef3320a45f4db7136122848eec792443e2110b7f24` |
| results/training_info.json | `b0c49cc652e006844ee17b5613d19a12b13f413d7a1f7c05d7631a20e7172e3d` |
| results/features_info.json | `5e5cf5e3d56a32d87c895e88b605068afc1bab67cfb3ca443f45e5937dc3a38b` |
| results/run_info.json | `e480d3e8023e7731da8a2ccd545f85aa37c63b62ae1611acc53f7e1352f2be91` |
| results/arc_e05_run_info.json | `944c23707e29faa4aab679ae8e1a948dfdf3a3466b591821b836b4206a8f2c95` |
| results/arc_e05_fit.json | `2221c5e13408e6517da8bb22ef4910a1dabfda9edd3885236fce0d2a40f53f07` |
| results/release_check.json | `1d2c88040f85dba13a1602b2710ad236f7dca43b9640ea29f367242fa1624551` |
