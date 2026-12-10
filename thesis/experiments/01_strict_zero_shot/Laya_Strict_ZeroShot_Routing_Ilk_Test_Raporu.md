# Laya Strict Zero-Shot Routing — İlk Test Ortamı ve Sonuçları

**Deney 1 — Fine-tune edilmemiş Laya ile LLMRouterBench üzerinde model yönlendirme**

**Tarih:** 27 Eylül 2026  
**Amaç:** Bir kullanıcı sorgusunu görerek 20 aday yapay zekâ modeli arasından en uygun modeli seçme görevinde, fine-tune edilmemiş Laya’nın doğrudan zero-shot performansını ölçmek.

## 1. Deney özeti

- Benchmark: **LLMRouterBench (performance setting)**
- Aday model sayısı: **20**
- Dataset sayısı: **15**
- Benzersiz sorgu sayısı: **11.481**
- Yüklenen model-sorgu kaydı: **229.620**
- Laya: **fine-tune edilmemiş / strict zero-shot**
- Fast Path: **aktif**
- Ana sonuç (Sample-Avg): **%47,72**
- Random Expected: **%49,14**
- Best Single: **%67,35** — Qwen3-8B
- Dataset Oracle: **%71,18**
- Query Oracle: **%90,42**

İlk deneyin temel bulgusu, **model isimleri dışında hiçbir yetenek bilgisi verilmeyen strict zero-shot Laya’nın routing başarısının rastgele seçim beklentisinin altında kalmasıdır**. Buna karşın inference hızı yüksektir.

## 2. Strict zero-shot koşulunun tanımı

Laya her sorguda yalnızca iki tür bilgi gördü:

1. Kullanıcının / benchmarkın gerçek sorgu metni.
2. `A`–`T` arasında kodlanmış **20 aday model adı**.

Laya’ya **verilmeyen** bilgiler: dataset etiketi, model başarı oranları, model profilleri, benchmark skorları, maliyetler, ground truth cevaplar ve hangi modelin o sorguda doğru cevap verdiği. Model bu benchmark için ayrıca fine-tune edilmedi.

Bu nedenle test, sonraki “profile-assisted zero-shot” ve “fine-tuned Laya” deneyleri için en katı başlangıç baseline’ıdır.

## 3. Test ortamı

| Bileşen | Değer |
|---|---|
| GPU | NVIDIA GeForce RTX 4070 Laptop GPU |
| PyTorch | 2.14.0+cu130 |
| CUDA | 13.0 |
| Laya çalışma modu | Fast Path |
| TileLang yürütme backend’i | Cython |
| Batch size | 8 |
| `max_len` | 512 |
| `head_max_len` | 192 |
| Aday model | 20 |
| Benzersiz sorgu | 11.481 |
| Dataset | 15 |
| Model-sorgu kaydı | 229.620 |

## 4. Değerlendirme yöntemi

Her sorguda Laya bir model seçti. Ardından seçilen modelin **LLMRouterBench içinde önceden kaydedilmiş gerçek skoru** kullanıldı. Laya cevap üretmedi; yalnızca routing kararı verdi.

Karşılaştırma için dört referans kullanıldı:

- **Random Expected:** Her sorguda modellerden birinin eşit olasılıkla seçilmesi durumundaki beklenen başarı.
- **Best Single:** Tüm sorguların tek bir modele yönlendirildiği durumda en iyi global model.
- **Dataset Oracle:** Dataset bilgisi biliniyormuş gibi her dataset için en iyi uzman modelin kullanılması.
- **Query Oracle:** Her sorguda gerçekte en iyi sonucu veren modelin önceden bilindiği teorik üst sınır.

> Not: Bu raporda “Random” için tek seferlik rastgele çekiliş sonucu değil, sorgu-model skor matrisinden hesaplanan **deterministik beklenen değer (%49,14)** kullanılmıştır.

## 5. Ana sonuçlar

| Yöntem | Sample-Avg | Laya’ya göre fark |
|---|---:|---:|
| **Laya strict zero-shot** | **%47,72** | — |
| Random Expected | %49,14 | +1,42 puan |
| Best Single (Qwen3-8B) | %67,35 | +19,62 puan |
| Dataset Oracle | %71,18 | +23,46 puan |
| Query Oracle | %90,42 | +42,70 puan |

Laya, Random Expected değerinin **1,42 puan altında**, Best Single yaklaşımının **19,62 puan altında** ve Query Oracle’ın **42,70 puan altında** kalmıştır.

## 6. Dataset bazlı Laya sonuçları

| Dataset | Laya başarı | Dataset için en iyi model |
|---|---:|---|
| aime | %15,00 | Intern-S1-mini |
| bbh | %65,00 | DeepSeek-R1-0528-Qwen3-8B |
| emorynlp | %30,56 | gemma-2-9b-it |
| finqa | %64,60 | Qwen3-8B |
| gpqa | %34,85 | DeepSeek-R1-0528-Qwen3-8B |
| humaneval | %50,00 | Fin-R1 |
| kandk | %28,86 | Intern-S1-mini |
| korbench | %29,12 | Intern-S1-mini |
| livecodebench | %23,03 | Qwen3-8B |
| math500 | %56,40 | GLM-Z1-9B-0414 |
| mathbench | %59,33 | GLM-Z1-9B-0414 |
| mbpp | %55,03 | Qwen2.5-Coder-7B-Instruct |
| medqa | %66,46 | DeepSeek-R1-0528-Qwen3-8B |
| meld | %48,30 | glm-4-9b-chat |
| mmlupro | %50,55 | DeepSeek-R1-0528-Qwen3-8B |

En yüksek Laya skorları MedQA, BBH ve FinQA’da görülürken; AIME, LiveCodeBench, K&K ve KORBench gibi alanlarda sonuç belirgin biçimde düşmüştür.

## 7. Model seçim davranışı

Laya 20 aday modelden **18 tanesini en az bir kez seçmiş**, **2 modeli hiç seçmemiştir**. Seçimler birkaç modelde yoğunlaşmıştır.

| Model | Seçilme sayısı | Oran |
|---|---:|---:|
| Llama-3.1-8B-Instruct | 4.356 | %37.94 |
| DeepSeek-R1-Distill-Qwen-7B | 2.109 | %18.37 |
| Fin-R1 | 1.593 | %13.88 |
| Intern-S1-mini | 950 | %8.27 |
| gemma-2-9b-it | 657 | %5.72 |
| DeepHermes-3-Llama-3-8B-Preview | 602 | %5.24 |
| glm-4-9b-chat | 334 | %2.91 |
| GLM-Z1-9B-0414 | 261 | %2.27 |
| Qwen2.5-Coder-7B-Instruct | 199 | %1.73 |
| internlm3-8b-instruct | 113 | %0.98 |
| cogito-v1-preview-llama-8B | 110 | %0.96 |
| Qwen3-8B | 77 | %0.67 |
| OpenThinker3-7B | 65 | %0.57 |
| DeepSeek-R1-0528-Qwen3-8B | 24 | %0.21 |
| granite-3.3-8b-instruct | 13 | %0.11 |
| Llama-3.1-8B-UltraMedical | 12 | %0.10 |
| Llama-3.1-Nemotron-Nano-8B-v1 | 5 | %0.04 |
| NVIDIA-Nemotron-Nano-9B-v2 | 1 | %0.01 |

İlk üç model toplam seçimlerin **%70,19**’sini oluşturmuştur, Buna karşılık benchmarkın global Best Single modeli olan **Qwen3-8B** yalnızca **77** kez (**%0.67**) seçilmiştir.

Bu dağılım, strict zero-shot durumda Laya’nın model isimlerini gerçek benchmark yetenekleriyle güvenilir şekilde eşleştiremediğini ve bazı seçeneklere aşırı yönelme gösterdiğini düşündürmektedir.

## 8. Hız ve kaynak kullanımı

| Metrik | Sonuç |
|---|---:|
| Fast Path warm-up | 171,44 sn |
| Gerçek benchmark süresi | 153,32 sn |
| Throughput | 74,88 sorgu/sn |
| Ortalama routing gecikmesi | 13,35 ms/sorgu |
| Peak VRAM | 2,42 GB |

Routing kalitesi düşük olmasına rağmen hız tarafı güçlüdür. Bu sonuç, Laya’nın uygun biçimde adapte edilmesi halinde düşük gecikmeli bir decision/router bileşeni olabileceğini test etmeyi anlamlı kılar.

## 9. Yorum ve sınırlılıklar

- **Bu test Laya’nın nihai routing kapasitesini ölçmez; strict zero-shot başlangıç noktasıdır.** Model benchmark için eğitilmemiştir.
- Aday modeller yalnızca adlarıyla verilmiştir. Model kartı açıklamaları veya uzmanlık profilleri kullanılmamıştır.
- 20 seçenekli choice görevi, karar alanını genişletmektedir ve bazı seçeneklerin hiç seçilmemesi seçim yanlılığı ihtimalini gösterir.
- Laya checkpoint’i confidence calibration uyarısı vermiştir; bu nedenle bu raporda confidence değerleri başarı metriği olarak yorumlanmamıştır.
- Benchmark değerlendirmesi, modelleri yeniden çalıştırmak yerine LLMRouterBench’in önceden toplanmış model-sorgu skorlarına dayanır.

## 10. Sonraki deneyler

Bu strict zero-shot sonucu sabit baseline olarak korunmalıdır. Sonraki aşamalar aynı benchmark ve mümkün olduğunca aynı protokol üzerinde uygulanmalıdır:

1. **Profile-assisted zero-shot Laya:** Model adlarına objektif, kısa model profilleri eklemek.
2. **Fine-tuned Laya:** LLMRouterBench eğitim verisinden query→model routing davranışı öğrenmek.
3. **Embedding / klasik ML router baseline’ları:** Laya sonucunu farklı yöntemlerle karşılaştırmak.
4. **Literatürdeki güçlü LLMRouterBench router’ları:** Aynı split ve metriklerle karşılaştırmak.
5. **Performance-cost setting:** Doğruluğa ek olarak maliyet tasarrufunu değerlendirmek.

## 11. Sonuç

İlk deneyde fine-tune edilmemiş ve hiçbir model yetenek profili verilmeyen Laya. 11.481 sorguda **%47.72 Sample-Avg** elde etmiş ve **%49.14 Random Expected** değerinin altında kalmıştır. Bu nedenle strict zero-shot Laya. mevcut haliyle model routing için yeterli değildir. Buna karşın Fast Path ile **13.35 ms/sorgu** seviyesindeki düşük gecikme. Laya’nın fine-tuning veya dışsal model profilleriyle desteklendiğinde hızlı bir router olarak araştırılmasını anlamlı kılmaktadır.

## 12. Deney artefaktları

- `laya_zeroshot_router_results.csv` — sorgu bazında Laya seçimi ve seçilen modelin gerçek benchmark skoru.
- `laya_zeroshot_router_summary.json` — özet metrikler, dataset sonuçları ve seçim dağılımları.
- Terminal logu — benchmarkın çalıştırma ortamı, Fast Path warm-up ve performans çıktıları.

### İlgili projeler

- LLMRouterBench: https://github.com/ynulihao/LLMRouterBench
- Laya: https://github.com/NandhaKishorM/laya
## 13. Ek not (21 Ekim 2026)

Bu rapor yazıldıktan sonra yapılan analizlerde, raporun yorumunu değiştiren bir
bulgu ortaya çıktı: Laya'da soru ve tüm seçenekler 192 tokenlık ortak bir alana
sığmak zorunda. 20 model seçeneği toplam 288 token tuttuğu için her seçenek
yaklaşık 7 tokena kesildi. Örneğin Llama-3.1-8B-Instruct, Llama-3.1-8B-UltraMedical
ve Llama-3.1-Nemotron-Nano-8B-v1 seçeneklerinin üçü de Laya'ya `Llama-3.` olarak
ulaştı. Ayrıca sorguların %46,3'ü kesildi.

Bu nedenle bu deneyin sonucu "yalnızca model adlarıyla" değil, **kesilmiş model
adlarıyla** routing başarısı olarak okunmalıdır. Rastgele seçimin altında kalma
farkı (−1,42 puan) istatistiksel olarak anlamlıdır: %95 güven aralığı
[−2,08; −0,75].

Artefakt adları da sonradan değişti: sorgu bazlı sonuçlar `artifacts/per_query.csv`,
özet `results/summary.json` dosyasındadır.

Ayrıntılar ve yeniden üretilebilir analiz: `README.md` → "Sonradan yapılan
analizler", `analysis.py`, `results/post_hoc_analysis.json`.
