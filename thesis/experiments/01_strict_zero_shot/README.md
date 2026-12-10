# E01 — Laya Strict Zero-Shot Routing

## Amaç

Fine-tune edilmemiş Laya modelinin, herhangi bir model capability bilgisi
verilmeden LLMRouterBench üzerinde LLM router olarak performansını ölçmek.

## Benchmark

- Benchmark: LLMRouterBench
- Setting: Performance
- Candidate models: 20
- Datasets: 15
- Unique queries: 11,481
- Query-model records: 229,620

## Laya koşulları

- Fine-tuning: Hayır
- Model capability profilleri: Hayır
- Dataset etiketi modele verildi: Hayır
- Benchmark performans bilgisi modele verildi: Hayır
- Input: Query + 20 model adı
- Fast Path: Açık
- Batch size: 8
- Context: 512
- GPU: NVIDIA GeForce RTX 4070 Laptop GPU

## Sonuç

| Method | Sample Avg |
|---|---:|
| Laya Strict Zero-Shot | 47.72% |
| Random Expected | 49.14% |
| Best Single | 67.35% |
| Dataset Oracle | 71.18% |
| Query Oracle | 90.42% |

Laya strict zero-shot sonucu Random Expected seviyesinin 1.42 yüzde puan
altında kalmıştır.

## Performans

- Throughput: 74.88 query/s
- Latency: 13.35 ms/query
- Peak VRAM: 2.42 GB
- Benchmark inference time: 153.32 s

## Sonradan yapılan analizler (21 Ekim 2026)

Bu bölüm deney çalıştıktan sonra eklendi. Yukarıdaki sonuçlar değişmedi.
Buradaki sayıların hepsi `analysis.py` ile yeniden üretilebilir ve
`results/post_hoc_analysis.json` dosyasında saklanıyor. Test bölmesi sonucu
E02'nin `evaluate.py` betiğinden gelir.

### 1. Model adları Laya'ya kesilerek ulaştı

Laya'da soru ve tüm seçenekler 192 tokenlık ortak bir alana (`head_max_len`)
sığmak zorunda. 20 model seçeneği toplam 288 token tutuyor. Laya bu durumda hata
vermeden her seçeneği eşit parçalara keser. Laya'nın kendi `build_sequence`
fonksiyonu ve tokenizer'ı ile yeniden oluşturulduğunda Laya'nın gördükleri:

| Seçenek | Laya'nın gördüğü |
|---|---|
| A: DeepHermes-3-Llama-3-8B-Preview | `A: DeepHermes-` |
| B: DeepSeek-R1-0528-Qwen3-8B | `B: DeepSeek-R` |
| C: DeepSeek-R1-Distill-Qwen-7B | `C: DeepSeek-R` |
| D: Fin-R1 | `D: Fin-R1` |
| E: GLM-Z1-9B-0414 | `E: GLM-Z1` |
| F: Intern-S1-mini | `F: Intern-S1-` |
| G: Llama-3.1-8B-Instruct | `G: Llama-3.` |
| H: Llama-3.1-8B-UltraMedical | `H: Llama-3.` |
| I: Llama-3.1-Nemotron-Nano-8B-v1 | `I: Llama-3.` |
| J: MiMo-7B-RL-0530 | `J: MiMo-7B` |
| K: MiniCPM4.1-8B | `K: MiniCPM4.` |
| L: NVIDIA-Nemotron-Nano-9B-v2 | `L: NVIDIA-N` |
| M: OpenThinker3-7B | `M: OpenThinker3-` |
| N: Qwen2.5-Coder-7B-Instruct | `N: Qwen2.5` |
| O: Qwen3-8B | `O: Qwen3-8` |
| P: cogito-v1-preview-llama-8B | `P: cogito-v` |
| Q: gemma-2-9b-it | `Q: gemma-2-` |
| R: glm-4-9b-chat | `R: glm-4-` |
| S: granite-3.3-8b-instruct | `S: granite-3.3` |
| T: internlm3-8b-instruct | `T: internlm3-8` |

- **B ve C** Laya için ayırt edilemez. **G, H ve I** de öyle.
- "UltraMedical" (tıp) ve "Coder" (kod) kelimeleri hiç görünmüyor.
- En çok seçilen model Llama-3.1-8B-Instruct (%37,9), yani G. Bu yoğunlaşma,
  üç Llama modelinin aynı göründüğü bu durumla ilişkili olabilir.

**Yorum:** E01, "yalnızca model adlarıyla routing"i değil, **kesilmiş model
adlarıyla** routing'i ölçmüştür. Sonuç bu koşul altında okunmalıdır.

### 2. Sorguların %46,3'ü kesildi

Soru ve seçeneklerden sonra sorguya 316 token kalıyor (`max_len` 512). Sorgu
metinlerinin medyanı 294 token. Laya sorguyu sondan kestiği için baş kısmı
görüyor. Bu oran dataset'e göre çok değişiyor:

- En yüksek: finqa %98,7, korbench %99,1, livecodebench %96,5, emorynlp %65,7, bbh %59,0
- En düşük: kandk %0, mathbench %0, mbpp %0,9, aime %1,7, math500 %3,0

### 3. Rastgele seçimin altında kalması anlamlı

Laya − Random Expected = **−1,42 puan**, %95 güven aralığı
**[−2,08; −0,75]** (eşleştirilmiş bootstrap, 2000 örnek). Aralık sıfırı
içermediği için fark tesadüf değil.

### 4. Güven skorları bilgi taşımıyor

Seçilen modelin doğruluğu ile korelasyon `laya_confidence` için 0,001,
`laya_answer_confidence` için 0,006. Laya checkpoint'i de yüklenirken
güven skorlarının kalibre olmadığı uyarısını veriyor.

### 5. Seçimler isimden tahmin edilmiş görünüyor

Seçim ile dataset arasındaki normalize karşılıklı bilgi (NMI) 0,218. Seçim
dataset'ten tamamen bağımsız değil, ama zayıf bir ilişki var. Örnekler:

- finqa → Fin-R1 (%60,8), isimden mantıklı bir tahmin
- meld (duygu tanıma) → yine Fin-R1 (%54,4)
- math500 → Llama-3.1-8B-Instruct (%76,8)
- humaneval → DeepSeek-R1-Distill-Qwen-7B (%68,9)

### 6. Sorgu zorluğu

- Sorguların %9,6'sını hiçbir model çözemiyor.
- %2,7'sini 20 modelin hepsi çözüyor.
- %12,0'ını yalnızca 1–3 model çözüyor. Query Oracle'ın bu kadar yüksek, ama
  pratikte ulaşılamaz olmasının sebebi bu.

### 7. Resmi test bölmesi sonucu

LLMRouterBench'in `split_by_dataset_then_prompt` bölmesinin test kısmında
(%30; seed'ler 42, 999, 2024, 2025, 3407) E01 sonucu **%47,76 ± 0,32**.
Random Expected aynı bölmelerde %49,10 ± 0,49.

## Dosyalar

- `run.py`: deneyin yeniden üretilebilir kodu (GPU)
- `analysis.py`: sonradan yapılan analizler (CPU)
- `results/summary.json`: kompakt sonuç özeti
- `results/post_hoc_analysis.json`: sonradan yapılan analizlerin çıktısı
- `artifacts/per_query.csv`: sorgu bazlı tüm seçimler ve skorlar. Prompt
  metinleri dosya boyutu nedeniyle çıkarıldı; gerekirse `dataset_id`, `split`
  ve `record_index` ile benchmark verisinden geri alınabilir.
- `Laya_Strict_ZeroShot_Routing_Ilk_Test_Raporu.md` / `.docx`: 27 Eylül 2026
  tarihli ilk rapor. "Sonradan yapılan analizler" bölümündeki bulguları
  içermez.

## Yeniden çalıştırma

```powershell
cd <LOCAL_WORKSPACE>\adaptive-llm-routing
..\LLMRouterBench\.venv\Scripts\python.exe -X utf8 thesis\experiments\01_strict_zero_shot\run.py
..\LLMRouterBench\.venv\Scripts\python.exe -X utf8 thesis\experiments\01_strict_zero_shot\analysis.py
```

`run.py` yaklaşık 6 dakika sürer ve `artifacts/per_query.csv` ile
`results/summary.json` dosyalarının üzerine yazar.

## Sonraki deney

E02 — Profile-Assisted Zero-Shot. Model adlarının kesilmesi nedeniyle soru
tasarımı değiştirildi. Ayrıntılar ve sonuçlar:
`../02_profile_assisted_zero_shot/README.md`.
