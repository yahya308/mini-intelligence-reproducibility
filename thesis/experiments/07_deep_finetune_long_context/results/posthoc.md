# E07 ek hesaplar (post-hoc; önceden kayıtlı değil)

> **Önceden kayıtlı değil.** Bu tablolar 2 × 2'nin değerlendirmesi (`tables.md`) ve E07-B (`e07b_tables.md`) bilindikten sonra hesaplandı. Hiçbiri önceden belirlenmiş bir kıyas değildir ve hiçbir önceden kayıtlı kararı değiştirmez. Betik: `posthoc_analysis.py`; bütün sayılar `posthoc.json`'dadır. Bootstrap E06'nınkidir (2.000 örneklem, tohum 0). Sayılar yüzde ya da puandır (aksi yazılmadıkça).

## 1. D423 (E07-A) − E06-B ve D423 − E06-A

Beş resmî bölmenin ortalaması: D423 70,78 / 72,40, E06-B 70,10 / 71,35, E06-A 70,08 / 71,27 (Sample-Avg / Dataset-Avg). Bu iki kıyas E07-B'nin önceden kayıtlı ikincil kıyaslarıyla aynıdır (`A_raw-E06_B_raw`, `A_raw-E06_A_raw`); burada aynı kodla yeniden hesaplandı ve `e07b_summary.json` ile birebir aynı çıktı (fark 0). **Farklı donanım:** D423 bulutta (L40S, bf16), E06-A/B yerel RTX 4070'te üretildi.

| Kıyas | Bölme | Δ Sample-Avg | %95 GA | Δ Dataset-Avg | %95 GA |
|---|---:|---:|---:|---:|---:|
| D423 − E06-B | 42 | +1,22 | [+0,17; +2,32] | +1,18 | [−0,51; +2,78] |
| D423 − E06-B | 999 | +1,13 | [+0,09; +2,20] | +1,35 | [−0,28; +3,06] |
| D423 − E06-B | 2024 | −0,61 | [−1,74; +0,49] | +0,23 | [−0,91; +1,42] |
| D423 − E06-B | 2025 | +0,61 | [−0,41; +1,62] | +1,53 | [−0,17; +3,18] |
| D423 − E06-B | 3407 | +1,04 | [+0,06; +2,03] | +0,98 | [−0,63; +2,58] |
| **D423 − E06-B** | **ortalama** | **+0,68** | GA > 0: 42, 999, 3407; GA < 0: —; sağlam: evet (+) | **+1,05** | GA > 0: —; GA < 0: —; sağlam: hayır |
| D423 − E06-A | 42 | +0,93 | [−0,06; +2,03] | +0,52 | [−1,24; +2,16] |
| D423 − E06-A | 999 | +1,30 | [+0,29; +2,32] | +1,88 | [+0,53; +3,39] |
| D423 − E06-A | 2024 | −0,58 | [−1,65; +0,52] | +0,25 | [−1,00; +1,42] |
| D423 − E06-A | 2025 | +1,02 | [−0,06; +2,06] | +1,80 | [−0,03; +3,60] |
| D423 − E06-A | 3407 | +0,84 | [−0,12; +1,80] | +1,21 | [−0,56; +2,91] |
| **D423 − E06-A** | **ortalama** | **+0,70** | GA > 0: 999; GA < 0: —; sağlam: hayır | **+1,13** | GA > 0: 999; GA < 0: —; sağlam: hayır |

## 2. F423 ile E06-A: aynı tarif, farklı GPU

F423, E06-A'nın tarifinin L40S'te (bf16) yeniden çalıştırılmasıdır; E06-A yerel RTX 4070'te üretildi. "Değişen": F423'ün ham seçimi E06-A'nın kayıtlı ham seçiminden farklı. "Net": F423'ün doğru, E06-A'nın yanlış olduğu satırlar eksi tersi.

| Bölme | Sorgu | Değişen | F423 doğru, E06-A yanlış | E06-A doğru, F423 yanlış | İkisi doğru | İkisi yanlış | Net | Δ doğruluk | En büyük mutlak Δp | Eşik F423 / E06-A | Aynı epoch |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 42 | 3.450 | 380 | 32 | 49 | 194 | 105 | −17 | −0,49 | 0,135 | 0,025 / 0,05 | evet |
| 999 | 3.450 | 274 | 31 | 25 | 150 | 68 | +6 | +0,17 | 0,243 | 0,01 / 0,01 | evet |
| 2024 | 3.450 | 191 | 18 | 14 | 106 | 53 | +4 | +0,12 | 0,094 | 0,1 / 0,1 | evet |
| 2025 | 3.448 | 1.264 | 121 | 113 | 743 | 287 | +8 | +0,23 | 0,353 | 0,1 / 0,05 | hayır |
| 3407 | 3.449 | 1.150 | 112 | 123 | 628 | 287 | −11 | −0,32 | 0,267 | 0,01 / 0,01 | hayır |
| LCB | 1.055 | 52 | 9 | 12 | 7 | 24 | −3 | −0,28 | 0,074 | 0,05 / 0,05 | evet |
| ARC | 1.172 | 213 | 5 | 11 | 191 | 6 | −6 | −0,51 | 0,175 | 0,0 / 0,0 | evet |
| **5 resmî bölme** | 17.247 | 3.259 | 314 | 324 | 1.821 | 800 | −10 | −0,06 | — | — | — |
| **7 çalıştırma** | 19.474 | 3.524 | 328 | 347 | 2.019 | 830 | −19 | −0,10 | — | — | — |

"Δ doğruluk" satırdaki sorgular üzerinden F423 − E06-A'dır (beş bölme satırında sorgu ağırlıklı; bölme ortalamalarının farkı −0,06 puandır, `tables.md`).

En yüksek iki olasılık arasındaki fark (p₁ − p₂), değişen ve değişmeyen satırlarda:

| Satırlar | Yönlendirici | Seçim | Sorgu | Ortalama p₁ − p₂ | Medyan | p₁ − p₂ < 0,01 (%) | < 0,02 (%) | < 0,05 (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 resmî bölme | E06-A | değişen | 3.259 | 0,0126 | 0,0077 | 56,9 | 78,3 | 97,5 |
| 5 resmî bölme | E06-A | değişmeyen | 13.988 | 0,0305 | 0,0225 | 25,3 | 45,8 | 80,9 |
| 5 resmî bölme | F423 | değişen | 3.259 | 0,0112 | 0,0070 | 59,6 | 81,0 | 98,7 |
| 5 resmî bölme | F423 | değişmeyen | 13.988 | 0,0279 | 0,0211 | 27,0 | 47,8 | 84,0 |
| 7 çalıştırma | E06-A | değişen | 3.524 | 0,0122 | 0,0074 | 58,1 | 79,2 | 97,7 |
| 7 çalıştırma | E06-A | değişmeyen | 15.950 | 0,0305 | 0,0224 | 25,0 | 46,0 | 80,9 |
| 7 çalıştırma | F423 | değişen | 3.524 | 0,0109 | 0,0067 | 61,0 | 81,7 | 98,8 |
| 7 çalıştırma | F423 | değişmeyen | 15.950 | 0,0283 | 0,0212 | 26,7 | 47,6 | 83,3 |

Beş resmî bölmede değişen satırlar arasında F423'ün seçtiği modelin E06-A'nın ikinci sıradaki modeli olduğu satırların payı %62,6; E06-A'nın seçtiği modelin F423'ün ikinci sıradaki modeli olduğu satırların payı %61,0. Satır × model başına ortalama mutlak olasılık farkı: 0,0234.

## 3. Aşırı uyum eğrileri (eğitim ve doğrulama BCE'si)

Eğitim BCE'si epoch boyunca optimizer adımlarının ortalama kaybıdır (eğitim modunda, dropout açık, ağırlıklar değişirken); doğrulama BCE'si epoch'tan sonra ölçülür. "Fark" = en iyi epoch'ta doğrulama − eğitim. En iyi epoch `*` ile işaretli. Takvim 5. epoch'un sonunda lr'yi 0'a indirir.

| Çalıştırma | Epoch 1 (eğitim / doğrulama) | Epoch 2 | Epoch 3 | Epoch 4 | Epoch 5 | En iyi epoch | Fark (en iyi) | Doğrulama artışı (en iyi → son) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| D423 · 42 | 0,619 / 0,5878 | 0,585 / 0,5793 | 0,544 / 0,5638 * | 0,460 / 0,5821 | 0,394 / 0,5947 | 3 | 0,0201 | +0,0309 |
| D423 · 999 | 0,618 / 0,5852 | 0,576 / 0,5670 | 0,535 / 0,5510 * | 0,462 / 0,5598 | 0,393 / 0,5738 | 3 | 0,0156 | +0,0228 |
| D423 · 2024 | 0,623 / 0,5840 | 0,583 / 0,5998 | 0,536 / 0,5715 | 0,465 / 0,5699 * | 0,396 / 0,5855 | 4 | 0,1049 | +0,0156 |
| D423 · 2025 | 0,620 / 0,5941 | 0,581 / 0,5886 | 0,536 / 0,5598 * | 0,458 / 0,5728 | 0,394 / 0,5831 | 3 | 0,0234 | +0,0234 |
| D423 · 3407 | 0,626 / 0,6001 | 0,584 / 0,5882 | 0,550 / 0,5628 * | 0,486 / 0,5827 | 0,424 / 0,5956 | 3 | 0,0125 | +0,0328 |
| D423 · LCB | 0,620 / 0,6029 | 0,581 / 0,5788 | 0,529 / 0,5594 * | 0,445 / 0,5834 | 0,388 / 0,5845 | 3 | 0,0303 | +0,0251 |
| D423 · ARC | 0,612 / 0,5858 | 0,572 / 0,5647 | 0,525 / 0,5609 * | 0,445 / 0,5715 | 0,381 / 0,5807 | 3 | 0,0363 | +0,0199 |
| Dfull · 42 | 0,630 / 0,5910 | 0,583 / 0,5691 * | 0,538 / 0,5711 | 0,457 / 0,5907 | — | 2 | −0,0144 | +0,0216 |
| Dfull · 999 | 0,619 / 0,6051 | 0,575 / 0,5747 | 0,524 / 0,5542 * | 0,450 / 0,5635 | 0,388 / 0,5724 | 3 | 0,0306 | +0,0183 |
| Dfull · 2024 | 0,625 / 0,5920 | 0,585 / 0,5748 | 0,560 / 0,5619 * | 0,510 / 0,5674 | 0,447 / 0,5764 | 3 | 0,0022 | +0,0145 |
| Dfull · 2025 | 0,629 / 0,5954 | 0,583 / 0,5780 | 0,552 / 0,5662 * | 0,488 / 0,5724 | 0,430 / 0,5731 | 3 | 0,0142 | +0,0068 |
| Dfull · 3407 | 0,627 / 0,6073 | 0,589 / 0,5866 | 0,556 / 0,5722 * | 0,500 / 0,5796 | 0,436 / 0,5913 | 3 | 0,0163 | +0,0192 |
| Dfull · LCB | 0,622 / 0,6071 | 0,586 / 0,5902 | 0,555 / 0,5666 | 0,503 / 0,5641 * | 0,448 / 0,5686 | 4 | 0,0612 | +0,0046 |
| Dfull · ARC | 0,622 / 0,5984 | 0,578 / 0,5727 | 0,537 / 0,5619 * | 0,470 / 0,5729 | 0,405 / 0,5704 | 3 | 0,0252 | +0,0085 |
| Aşama 0 · D423-42 · lr 1e-05 | 0,616 / 0,5858 | 0,558 / 0,5738 * | 0,480 / 0,5843 | 0,417 / 0,6206 | — | 2 | 0,0159 | +0,0467 |
| Aşama 0 · D423-42 · lr 2e-05 | 0,617 / 0,5838 | 0,562 / 0,5676 * | 0,488 / 0,5721 | 0,414 / 0,6001 | — | 2 | 0,0053 | +0,0325 |
| Aşama 0 · D423-42 · lr 5e-05 | 0,619 / 0,5878 | 0,585 / 0,5793 | 0,544 / 0,5638 * | 0,460 / 0,5821 | 0,394 / 0,5947 | 3 | 0,0201 | +0,0309 |

| Kol | Çalıştırmalar | En iyi epoch (epoch: sayı) | Erken durdu | Ort. en iyi doğrulama BCE | Ort. fark (en iyi) | Ort. doğrulama artışı (en iyi → son) | Ort. son eğitim BCE | Ort. doğrulama düşüşü (1 → en iyi) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| D423 | 5 resmî bölme | 3: 4, 4: 1 | 0 | 0,56146 | 0,0353 | +0,0251 | 0,4002 | 0,0288 |
| D423 | 7 çalıştırma | 3: 6, 4: 1 | 0 | 0,56108 | 0,0347 | +0,0243 | 0,3957 | 0,0303 |
| Dfull | 5 resmî bölme | 2: 1, 3: 4 | 1 | 0,56472 | 0,0098 | +0,0161 | 0,4316 | 0,0334 |
| Dfull | 7 çalıştırma | 2: 1, 3: 5, 4: 1 | 1 | 0,56422 | 0,0193 | +0,0133 | 0,4302 | 0,0353 |

Karşılaştırma için dondurulmuş kolların başlığı (16 epoch, E06-A tarifi) en iyi epoch'a F423'te 8–15. epoch'ta; Ffull'te 8–15. epoch'ta ulaştı (yedi çalıştırma).

## 4. Veri kümesi bazında farklar (beş bölmenin ortalaması, sıralı)

Her veri kümesinin bölme başına ortalama test sorgusu sayısı ve bir sorgunun değeri (puan) verilir; küçük kümelerde tek bir sorgu farkı büyük görünür.

### D423 − F423

| Veri kümesi | D423 | F423 | Δ | Bölme başına test sorgusu | 1 sorgu (puan) |
|---|---:|---:|---:|---:|---:|
| humaneval | 77,60 | 74,40 | +3,20 | 50,0 | 2,00 |
| gpqa | 58,67 | 56,33 | +2,33 | 60,0 | 1,67 |
| aime | 71,11 | 68,89 | +2,22 | 18,0 | 5,56 |
| mathbench | 95,56 | 93,78 | +1,78 | 45,0 | 2,22 |
| mbpp | 75,15 | 73,45 | +1,71 | 293,0 | 0,34 |
| bbh | 90,31 | 89,01 | +1,30 | 324,0 | 0,31 |
| mmlupro | 71,13 | 69,93 | +1,20 | 300,0 | 0,33 |
| livecodebench | 66,94 | 65,74 | +1,20 | 317,0 | 0,32 |
| kandk | 80,19 | 79,72 | +0,47 | 211,0 | 0,47 |
| finqa | 73,87 | 73,40 | +0,46 | 344,4 | 0,29 |
| meld | 53,14 | 52,70 | +0,43 | 370,0 | 0,27 |
| medqa | 79,69 | 79,27 | +0,42 | 382,0 | 0,26 |
| math500 | 93,47 | 93,33 | +0,13 | 150,0 | 0,67 |
| emorynlp | 38,72 | 38,72 | 0,00 | 209,2 | 0,48 |
| korbench | 60,51 | 60,67 | −0,16 | 375,8 | 0,27 |

Pozitif 13, negatif 2, sıfır 0 veri kümesi; veri kümesi farklarının ortalaması +1,11 puan. emorynlp: tabloda 0,00 görünür, fark −0,0005 puandır.

### Dfull − D423

| Veri kümesi | Dfull | D423 | Δ | Bölme başına test sorgusu | 1 sorgu (puan) |
|---|---:|---:|---:|---:|---:|
| math500 | 93,87 | 93,47 | +0,40 | 150,0 | 0,67 |
| finqa | 74,10 | 73,87 | +0,23 | 344,4 | 0,29 |
| aime | 71,11 | 71,11 | 0,00 | 18,0 | 5,56 |
| medqa | 79,69 | 79,69 | 0,00 | 382,0 | 0,26 |
| korbench | 60,24 | 60,51 | −0,27 | 375,8 | 0,27 |
| mbpp | 74,68 | 75,15 | −0,48 | 293,0 | 0,34 |
| kandk | 79,62 | 80,19 | −0,57 | 211,0 | 0,47 |
| mmlupro | 70,27 | 71,13 | −0,87 | 300,0 | 0,33 |
| bbh | 89,20 | 90,31 | −1,11 | 324,0 | 0,31 |
| meld | 51,95 | 53,14 | −1,19 | 370,0 | 0,27 |
| humaneval | 76,40 | 77,60 | −1,20 | 50,0 | 2,00 |
| mathbench | 93,33 | 95,56 | −2,22 | 45,0 | 2,22 |
| livecodebench | 64,42 | 66,94 | −2,52 | 317,0 | 0,32 |
| emorynlp | 36,14 | 38,72 | −2,58 | 209,2 | 0,48 |
| gpqa | 55,67 | 58,67 | −3,00 | 60,0 | 1,67 |

Pozitif 2, negatif 11, sıfır 2 veri kümesi; veri kümesi farklarının ortalaması −1,03 puan.

## 5. Bağlam: Oracle, Dataset-Oracle ve yayımlanan değerler

Oracle ve Dataset-Oracle bizim 0/1 etiketlerimizden, beş resmî bölmenin test satırlarında hesaplandı (`shared.metrics.reference_scores`). Sayılar `e07b_summary.json`'dan alındı ve E03'ün kayıtlı `results/summary.json` değerleriyle birebir aynı (E02/E03 raporlarındaki %90,17 / %91,64 ve %71,30 / %73,74 bu değerlerdir). Dataset-Oracle her veri kümesinde test kümesinin en iyi tek modelini seçer; test bilgisi kullandığı için ulaşılabilir bir yönlendirici değildir.

| Yöntem | Sample-Avg | Dataset-Avg |
|---|---:|---:|
| Oracle (sorgu bazında) | 90,17 | 91,64 |
| Dataset-Oracle (test kümesinde) | 71,30 | 73,74 |
| E07-A · D423 ham | 70,78 | 72,40 |
| E07-B · karışım | 70,74 | 71,78 |
| Dfull · derin, tam | 69,92 | 71,38 |
| E06-B (Mini-Intelligence v1) | 70,10 | 71,35 |
| Best Single (Qwen3-8B) | 66,72 | 68,01 |

LLMRouterBench makalesinin Table 13'ünde yayımlanan Dataset-Avg değerleri (E05 README Bulgu 9; bu repoda yeniden üretilmedi, bölmelerin ve aday kümesinin aynı olduğu doğrulanmadı; anlamlılık iddiası yok): RouterDC %61,33, GraphRouter %70,29, EmbedLLM %71,24, MODEL-SAT %71,88, Avengers %71,94.

## 6. C2/C3 yorum notlarının sayıları (hipotezler; burada test edilmedi)

| Kıyas | Δ Sample-Avg | Sağlam? | Δ Dataset-Avg | Δ girdisi değişen (> 423) | Δ tümleyen (≤ 423) |
|---|---:|---:|---:|---:|---:|
| C2 Ffull − F423 | −0,22 | hayır | −0,05 | −0,58 | −0,02 |
| C3 Dfull − D423 | −0,86 | hayır | −1,03 | −0,55 | −1,02 |

- Ortalama en iyi doğrulama BCE'si: D423 0,56146, Dfull 0,56472, F423 0,57265, Ffull 0,57365.
- Beş resmî bölmenin test kümelerindeki 9.512 farklı sorguda içeriği 423 tokendan uzun olanların payı %34,9, 510 tokendan uzun olanların (kodlayıcı girdisi 512 konumu aşar) payı %28,8. LiveCodeBench'te bu paylar %77,7 ve %58,3.

## 7. Aktarım: LiveCodeBench ve ARC

| Yöntem | LiveCodeBench | ARC |
|---|---:|---:|
| F423 ham | 38,29 | 93,43 |
| Ffull ham | 31,47 | 93,52 |
| D423 ham | 27,87 | 94,03 |
| Dfull ham | 39,91 | 94,20 |
| F423 eşikli | 45,21 | 93,43 |
| D423 eşikli | 27,87 | 94,03 |
| Dfull eşikli | 60,57 | 93,69 |
| E06-A ham | 38,58 | 93,94 |
| E06-B ham | 36,49 | 93,69 |
| Best Single | 67,68 | 93,77 |

LCB (1.055 sorgu; Best Single Qwen3-8B): en sık seçilen modeller

| Yönlendirici | Farklı model | En sık seçilenler (pay, o satırlarda doğruluk) |
|---|---:|---:|
| F423 ham | 8 | Qwen2.5-Coder-7B-Instruct %65,9 (doğruluk %28,5); GLM-Z1-9B-0414 %15,7 (doğruluk %62,0); Qwen3-8B %14,2 (doğruluk %62,7); Fin-R1 %1,5 (doğruluk %12,5) |
| D423 ham | 1 | Qwen2.5-Coder-7B-Instruct %100,0 (doğruluk %27,9) |
| Dfull ham | 5 | Qwen2.5-Coder-7B-Instruct %58,7 (doğruluk %28,3); GLM-Z1-9B-0414 %36,8 (doğruluk %56,4); Qwen3-8B %4,4 (doğruluk %56,5); NVIDIA-Nemotron-Nano-9B-v2 %0,1 (doğruluk %100,0) |
| Dfull eşikli | 3 | Qwen3-8B %81,2 (doğruluk %65,3); Qwen2.5-Coder-7B-Instruct %18,4 (doğruluk %38,7); GLM-Z1-9B-0414 %0,4 (doğruluk %100,0) |

ARC (1.172 sorgu; Best Single Qwen3-8B): en sık seçilen modeller

| Yönlendirici | Farklı model | En sık seçilenler (pay, o satırlarda doğruluk) |
|---|---:|---:|
| F423 ham | 9 | DeepSeek-R1-0528-Qwen3-8B %32,9 (doğruluk %96,1); MiniCPM4.1-8B %31,3 (doğruluk %93,5); GLM-Z1-9B-0414 %15,0 (doğruluk %90,3); NVIDIA-Nemotron-Nano-9B-v2 %14,1 (doğruluk %91,5) |
| D423 ham | 5 | DeepSeek-R1-0528-Qwen3-8B %92,5 (doğruluk %94,5); GLM-Z1-9B-0414 %4,0 (doğruluk %89,4); Qwen3-8B %2,4 (doğruluk %92,9); NVIDIA-Nemotron-Nano-9B-v2 %0,9 (doğruluk %72,7) |
| Dfull ham | 5 | DeepSeek-R1-0528-Qwen3-8B %93,3 (doğruluk %94,1); NVIDIA-Nemotron-Nano-9B-v2 %3,7 (doğruluk %95,3); Qwen3-8B %2,7 (doğruluk %96,9); GLM-Z1-9B-0414 %0,3 (doğruluk %100,0) |
| Dfull eşikli | 4 | DeepSeek-R1-0528-Qwen3-8B %64,6 (doğruluk %94,6); Qwen3-8B %32,9 (doğruluk %91,7); NVIDIA-Nemotron-Nano-9B-v2 %2,4 (doğruluk %96,4); MiniCPM4.1-8B %0,1 (doğruluk %100,0) |

Olasılık kalitesi (20 aday üzerinde ortalama):

| Küme | Kol | Brier | Log kaybı |
|---|---:|---:|---:|
| LCB | F423 | 0,2377 | 0,7090 |
| LCB | Ffull | 0,2337 | 0,6873 |
| LCB | D423 | 0,2454 | 0,7146 |
| LCB | Dfull | 0,2240 | 0,6650 |
| LCB | E06-B | 0,2414 | 0,7179 |
| ARC | F423 | 0,1895 | 0,5624 |
| ARC | Ffull | 0,1704 | 0,5188 |
| ARC | D423 | 0,1391 | 0,4453 |
| ARC | Dfull | 0,1378 | 0,4425 |
| ARC | E06-B | 0,1955 | 0,5753 |
| 5 resmî bölme (ort.) | F423 | 0,1982 | 0,5754 |
| 5 resmî bölme (ort.) | Ffull | 0,1982 | 0,5754 |
| 5 resmî bölme (ort.) | D423 | 0,1935 | 0,5644 |
| 5 resmî bölme (ort.) | Dfull | 0,1945 | 0,5660 |
| 5 resmî bölme (ort.) | E06-B | 0,1983 | 0,5754 |
| Sabit 0,5 tahmini | — | 0,2500 | 0,6931 |

LiveCodeBench'te eşik: F423 eşiği 0,05, tetiklendi 467, model değişti 317, düzeltti 90, bozdu 17; D423 eşiği 0,01, tetiklendi 0, model değişti 0, düzeltti 0, bozdu 0; Dfull eşiği 0,1, tetiklendi 857, model değişti 811, düzeltti 246, bozdu 28.
