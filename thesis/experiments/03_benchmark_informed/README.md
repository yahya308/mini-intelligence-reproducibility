# E03 — Benchmark-Informed Laya Routing

## Amaç

E02a'daki iki aşamalı yönlendiriciyi koruyup, "soru türü → model" kararını
model kartlarından değil, **benchmark'ın eğitim bölmesinden (%70) öğrenerek**
yönlendirme başarısının ne kadar arttığını ölçmek. Test bölmesi (%30) hiçbir
karar için kullanılmaz.

## E02'den farkı

| | E02a | E03 |
|---|---|---|
| 1. aşama: Laya'ya sorulan soru | Sorunun türü (8 seçenek, 3 sıra) | **Birebir aynı** |
| 2. aşama: tür → model | Model kartlarından kurulan profil tablosu | **Eğitim verisinden öğrenilen tablo** |
| Benchmark bilgisi | Kullanılmaz | Yalnızca eğitim bölmesi kullanılır |

Laya E03 için yeniden çalıştırıldı, çünkü yumuşak karar için üç sıranın da tür
olasılıkları gerekiyordu. Laya'nın verdiği cevaplar E02a ile **%100 aynı** çıktı:
3 sıranın hepsinde aynı türler, olasılık farkı 0. Bu yüzden E02a → E03 farkının
tamamı yeni karar katmanından gelir.

## Yöntem

### Birinci aşama: soru türü (E02a ile aynı)

Laya'ya sorunun türü sorulur: `math`, `code`, `medical`, `finance`, `science`,
`logic`, `emotion`, `general`. Seçenek sırasının etkisini dengelemek için soru 3
farklı sırayla sorulur ve sonuçların ortalaması alınır. Soru tanımı doğrudan
E02'nin `e02_design.py` dosyasından alınır.

### İkinci aşama: üç fikir

**Fikir 1 — Tabloyu Laya'nın kendi tahminlerinden öğren.**
Her tür için şu soruya cevap aranır: "Laya'nın bu türe koyduğu eğitim
sorularında hangi model en çok doğru cevap verdi?" Tablo dataset etiketiyle
değil, Laya'nın tahminiyle kurulur. Örneğin Laya bazı gpqa sorularına "logic"
diyorsa, tablo "Laya'nın logic dediği sorularda en iyi model" sorusunu öğrenir.
Böylece Laya'nın hataları tabloya yansır ve telafi edilir.

**Fikir 2 — Yumuşak karar.**
Tek bir türe kesin karar vermek yerine Laya'nın tür olasılıkları kullanılır.
Her model için beklenen doğruluk = Σ (türün olasılığı × modelin o türdeki
eğitim doğruluğu). Bu değeri en yüksek olan model seçilir. Örneğin %40 logic,
%34 science, %24 math dendiğinde üç türün tablosu bu ağırlıklarla birleşir.

**Fikir 3 — Güvenli geri dönüş.**
Bir tür için "uzman" model ancak gerçekten işe yarıyorsa kullanılır. Eğitim
bölmesi kendi içinde 5 parçaya bölünür. Her parçada tablo kalan 4 parçadan
öğrenilir ve ayrılan parçada uzman model ile en iyi tek model (Qwen3-8B)
karşılaştırılır. Uzman model toplamda daha fazla doğru cevap vermediyse ya da
türün eğitim sorgusu 30'dan azsa, o türde en iyi tek model kullanılır.

Diğer kurallar:
- Eşitlik durumunda en iyi tek model tercih edilir.
- Sabitler (30 örnek, 5 parça) deneyden önce belirlendi ve test sonucuna göre
  değiştirilmedi.
- **Ana sonuç deneyden önce "1+2+3" olarak belirlendi.** Diğer varyantlar her
  fikrin katkısını görmek için raporlanan ablasyonlardır.

## Protokol

| | |
|---|---|
| Benchmark | LLMRouterBench, performance setting |
| Aday model / dataset / sorgu | 20 / 15 / 11.481 |
| Bölme | Resmi `split_by_dataset_then_prompt`, %70 eğitim / %30 test, seed'ler 42, 999, 2024, 2025, 3407 |
| Test sorgusu (seed başına) | 3.448–3.450 |
| Laya ayarları | E01/E02 ile aynı: fast path, batch 8, `max_len` 512, `head_max_len` 192 |
| İstatistik | Her seed için eşleştirilmiş bootstrap (paired bootstrap), 2000 örnek |
| GPU | NVIDIA GeForce RTX 4070 Laptop GPU |

## Sonuçlar

### Ana tablo (test bölmesi, 5 seed ortalaması)

| Yöntem | Sample-Avg | Dataset-Avg |
|---|---:|---:|
| E01 · sadece model adları | %47,76 ± 0,32 | %44,70 |
| E02a · profil tablosu | %56,81 ± 0,40 | %58,08 |
| E03 · Fikir 1: öğrenilmiş tablo | %67,69 ± 0,77 | %68,47 |
| E03 · Fikir 1+2: + yumuşak karar | %67,46 ± 0,86 | %68,62 |
| E03 · Fikir 1+3: + güvenli geri dönüş | %67,46 ± 0,81 | %68,28 |
| **E03 · Fikir 1+2+3 (ana sonuç)** | **%67,40 ± 0,73** | **%68,51** |
| Best Single (Qwen3-8B) | %66,72 ± 0,87 | %68,01 |
| Random Expected | %49,10 ± 0,49 | %48,22 |
| Dataset Oracle | %71,30 ± 0,60 | %73,74 |
| Query Oracle | %90,17 ± 0,50 | %91,64 |
| (Analiz) Tür kusursuz bilinseydi + öğrenilmiş tablo | %67,94 ± 0,57 | %69,20 |
| (Analiz) Dataset kusursuz bilinseydi + öğrenilmiş tablo | %70,34 ± 0,57 | %71,79 |

Qwen3-8B her seed'de hem eğitimde hem testte en iyi tek model.

### E02'den E03'e: performans ne kadar arttı?

| | E02a | E03 (ana sonuç) | Fark |
|---|---:|---:|---:|
| Doğruluk (test) | %56,81 | %67,40 | **+10,58 puan** |
| Göreli artış | | | **%18,6** |
| Test seti başına doğru cevap (~3.450 soru) | ~1.960 | ~2.325 | **~365 soru daha** |

Fark 5 seed'in hepsinde anlamlı. Seed başına %95 güven aralıklarının en düşüğü
+8,54, en yükseği +12,90 puan.

### Eşleştirilmiş farklar (test, seed başına bootstrap)

| Karşılaştırma | Ortalama fark (puan) | GA > 0 olan seed | GA < 0 olan seed |
|---|---:|---:|---:|
| E03 (1+2+3) − E02a | +10,58 | 5/5 | 0/5 |
| E03 (1+2+3) − Best Single | +0,68 | 3/5 | 0/5 |
| E03 (1+2+3) − E01 | +19,64 | 5/5 | 0/5 |
| E03 (1+2+3) − Random | +18,30 | 5/5 | 0/5 |
| Fikir 1 − E02a | +10,88 | 5/5 | 0/5 |
| Fikir 1 − Best Single | +0,97 | 1/5 | 0/5 |
| E03 (1+2+3) − Fikir 1 | −0,29 | 0/5 | 0/5 |

## Bulgular

1. **Büyük sıçrama: E02a'dan +10,6 puan.** Laya'ya hiç dokunmadan, yalnızca
   tür → model kararını eğitim verisinden öğrenerek doğruluk %56,8'den %67,4'e
   çıktı.

2. **Kazancın tamamı Fikir 1'den geliyor.** Fikir 1 tek başına +10,9 puan
   kazandırıyor. Fikir 2 ve 3 ortalamayı artırmadı: fark −0,29 puan ve hiçbir
   seed'de anlamlı değil.

3. **İlk kez "her şeyi Qwen3-8B'ye gönder" kuralını geçen Laya yönlendiricisi.**
   - Ana sonuç Best Single'dan +0,68 puan yukarıda. Fark 3 seed'de anlamlı,
     hiçbir seed'de aleyhte değil.
   - Fikir 1 tek başına daha yüksek (+0,97), ama fark yalnızca 1 seed'de anlamlı.
     Daha çok sorguyu Qwen3-8B'den uzaklaştırdığı için sonuçları daha değişken.
   - Yani Fikir 3 ortalamayı artırmadı, ama kazancı **daha tutarlı** hale
     getirdi. Yine de iki durumda da fark küçük.

4. **Fikir 2 ve 3 neden fark yaratmadı?** Kararları değiştirdiler, ama başarıyı
   değiştirmediler:
   - Yumuşak karar test sorgularının %21,6'sında, geri dönüş %16,5'inde, ikisi
     birlikte %26,7'sinde sert karardan farklı model seçti.
   - Bu değişiklikler, bir türde aralarında yalnızca 2–4 puan fark olan modeller
     (uzman model ile Qwen3-8B) arasında gidip geliyor. Ortalamada birbirini
     götürüyor.
   - Laya tür tahmininde çoğunlukla emin: en yüksek olasılığın medyanı 0,84;
     sorguların %39'unda 0,9'un üstünde, yalnızca %14'ünde 0,5'in altında. Bu
     yüzden yumuşak kararın değerlendirebileceği belirsizlik az.
   - `general` (yaklaşık 27 sorgu) dışında her türde yüzlerce eğitim sorgusu
     var. Fikir 3'ün koruması gereken gürültülü tür az.

5. **Darboğaz artık Laya değil, türlerin kabalığı.**
   - Tür kusursuz bilinse bile skor %67,94. Yani Laya'nın tür hataları yalnızca
     yaklaşık 0,3–0,5 puana mal oluyor; Fikir 1 bu hataları büyük ölçüde telafi
     ediyor.
   - Dataset kusursuz bilinseydi skor %70,34 olurdu. Aradaki yaklaşık 2,4 puan,
     8 türün birden fazla dataset'i birleştirmesinden kaynaklanıyor.
   - Somut örnek **kod** türü: humaneval ve mbpp (kısa fonksiyonlar)
     Qwen2.5-Coder'da iyi, livecodebench (zor yarışma soruları) Qwen3-8B'de iyi.
     Tek bir "kod" türü bu ikisini ayıramıyor. Bu yüzden E02a'nın profil
     tablosu humaneval'de (%71,5 vs %58,4) ve mbpp'de (%65,1 vs %58,0) E03'ten
     daha iyi.
   - Bu bulgu E04 için önemli (aşağıya bakın).

6. **Öğrenilen tablo:**
   - Qwen3-8B varsayılan model; test sorgularının %71,6'sı ona gidiyor.
   - Tıp ve bilim her seed'de DeepSeek-R1-0528-Qwen3-8B'ye gidiyor.
   - Matematik çoğunlukla GLM-Z1-9B-0414'e, kod çoğunlukla GLM-Z1-9B-0414'e
     gidiyor.
   - Finans, mantık ve genel türlerinde Qwen3-8B'yi geçen bir uzman model yok;
     bu türler her seed'de Qwen3-8B'de kalıyor.

7. **Tekrarlanabilirlik:** Laya'nın çıktısı E02a ile birebir aynı. Aynı ayarlarla
   Laya deterministik çalışıyor.

### Öğrenilen tablo örneği (seed 42, sıra 0)

| Tür | Eğitim sorgusu | Uzman model | Uzman doğruluk | Qwen3-8B doğruluk | CV kazancı | Geri dönüş testi | Son karar |
|---|---:|---|---:|---:|---:|---|---|
| math | 1.151 | NVIDIA-Nemotron-Nano-9B-v2 | %76,37 | %74,20 | +2,17 | geçti | NVIDIA-Nemotron-Nano-9B-v2 |
| code | 1.001 | GLM-Z1-9B-0414 | %66,13 | %63,74 | +2,40 | geçti | GLM-Z1-9B-0414 |
| medical | 842 | DeepSeek-R1-0528-Qwen3-8B | %80,05 | %77,91 | +2,14 | geçti | DeepSeek-R1-0528-Qwen3-8B |
| finance | 870 | Qwen3-8B | %74,37 | %74,37 | 0,00 | geçmedi | Qwen3-8B |
| science | 305 | DeepSeek-R1-0528-Qwen3-8B | %83,28 | %79,02 | +4,26 | geçti | DeepSeek-R1-0528-Qwen3-8B |
| logic | 2.526 | Qwen3-8B | %68,73 | %68,73 | 0,00 | geçmedi | Qwen3-8B |
| emotion | 1.309 | glm-4-9b-chat | %50,27 | %49,96 | −2,52 | geçmedi | Qwen3-8B |
| general | 27 | GLM-Z1-9B-0414 | %81,48 | %77,78 | −7,41 | geçmedi | Qwen3-8B |

Örneğin `emotion` türünde glm-4-9b-chat eğitimde Qwen3-8B'den biraz iyi
görünüyor (+0,3 puan), ama çapraz doğrulamada daha kötü çıkıyor (−2,5 puan).
Bu yüzden geri dönüş Qwen3-8B'yi seçiyor.

### Tablonun kararlılığı (5 seed × 3 sıra = 15 öğrenme)

| Tür | En sık son karar | Oran | Uzmanın testi geçtiği oran |
|---|---|---:|---:|
| math | GLM-Z1-9B-0414 (8), NVIDIA-Nemotron-Nano-9B-v2 (4), Qwen3-8B (3) | %53 | %80 |
| code | GLM-Z1-9B-0414 (11), Qwen3-8B (4) | %73 | %73 |
| medical | DeepSeek-R1-0528-Qwen3-8B | %100 | %100 |
| finance | Qwen3-8B | %100 | %0 |
| science | DeepSeek-R1-0528-Qwen3-8B | %100 | %100 |
| logic | Qwen3-8B | %100 | %0 |
| emotion | Qwen3-8B (11), glm-4-9b-chat (4) | %73 | %27 |
| general | Qwen3-8B | %100 | %0 |

### E03 (ana sonuç) test sorgularını nereye gönderdi

| Model | Oran |
|---|---:|
| Qwen3-8B | %71,60 |
| DeepSeek-R1-0528-Qwen3-8B | %13,30 |
| GLM-Z1-9B-0414 | %10,10 |
| glm-4-9b-chat | %2,81 |
| NVIDIA-Nemotron-Nano-9B-v2 | %2,19 |

### Dataset bazlı (test, 5 seed ortalaması)

| Dataset | E02a | E03 | Best Single | Dataset Oracle |
|---|---:|---:|---:|---:|
| aime | 47,17 | 70,74 | 73,33 | 82,22 |
| bbh | 70,45 | 84,03 | 83,83 | 89,07 |
| emorynlp | 36,46 | 39,17 | 39,58 | 41,40 |
| finqa | 68,71 | 74,51 | 74,51 | 74,51 |
| gpqa | 44,54 | 55,11 | 54,00 | 59,33 |
| humaneval | 71,48 | 58,40 | 58,40 | 77,60 |
| kandk | 44,91 | 75,36 | 75,36 | 79,62 |
| korbench | 41,81 | 55,06 | 54,28 | 58,54 |
| livecodebench | 39,29 | 66,12 | 67,57 | 67,76 |
| math500 | 86,90 | 94,36 | 93,47 | 95,87 |
| mathbench | 80,43 | 94,67 | 92,89 | 97,33 |
| mbpp | 65,14 | 58,04 | 53,92 | 75,49 |
| medqa | 70,29 | 79,84 | 77,80 | 79,90 |
| meld | 48,91 | 53,46 | 53,51 | 56,11 |
| mmlupro | 54,75 | 68,80 | 67,73 | 71,33 |

- **E03 Best Single'dan iyi:** mbpp (+4,1), medqa (+2,0), mathbench (+1,8),
  gpqa (+1,1), mmlupro (+1,1), math500 (+0,9), korbench (+0,8).
- **E03 Best Single'dan kötü:** aime (−2,6), livecodebench (−1,5).

## Hız ve kaynak kullanımı

| | E03 |
|---|---:|
| Laya, ms / sorgu (sıra başına) | 13,22–13,89 |
| Peak VRAM | 2,46–2,50 GB |
| Isınma (1.000 sorgu) | 15,4 sn |
| Sorgu için kalan token / kesilen sorgu oranı | 423 / %34,9 (E02a ile aynı) |
| Karar katmanı | Tablo okuma; süresi ihmal edilebilir |

Gerçek kullanımda tek bir seçenek sırası yeterlidir. Yönlendirme maliyeti tek
bir Laya çağrısı (yaklaşık 13 ms) artı bir tablo okumasıdır.

## Sınırlılıklar

- **Best Single'a karşı fark küçük.** Ana sonuçta +0,68 puan, 5 seed'in
  3'ünde anlamlı.
- **Kategoriler E02a'dan devralındı.** Tür kategorileri benchmark'taki alanlar
  bilinerek seçilmişti (E02'deki tasarım sızıntısı riski geçerli).
- **Skorlar 3 sıranın ortalamasıdır.** Gerçek kullanımda tek sıra kullanılır;
  sıralar arasındaki fark küçük.
- **Analiz satırları dataset etiketini kullanır.** Yalnızca tavanı göstermek
  içindir, yöntemin parçası değildir.
- **`run_info.json`'daki `dirty: true`:** `run.py`, git durumunu kendi yazdığı
  `artifacts/e03_laya_types.csv` dosyasını kaydettikten sonra okuyor. Kod
  çalıştırmadan hemen önce temiz olarak `2de3095` commit'indeydi. E04'te git
  durumu çalıştırmanın başında alınacak.
- **`evaluate.py` çıkarımdan sonra genişletildi.** Karar değişim oranları ve
  "Fikir 1 − Best Single" karşılaştırması eklendi. Bunlar ek analizdir; ana
  sonucu ve diğer sayıları değiştirmez.

## Dosyalar

- `e03_design.py`: üç fikir, karar katmanı ve sabitler. Laya sorusu E02'den alınır.
- `run.py`: Laya çıkarımı (GPU); 3 sıranın türleri ve 8 tür olasılığı
- `evaluate.py`: eğitimde öğrenme, testte puanlama, ablasyonlar, analizler (CPU)
- `artifacts/e03_laya_types.csv`: her sorgu için 3 sıradaki tür tahmini ve olasılıklar
- `artifacts/per_query_scores.csv`: her seed'in test sorguları için yöntem skorları
- `results/summary.json`: tüm metrikler, seed bazında sonuçlar, bootstrap, tanı bilgileri
- `results/learned_tables.json`: 15 öğrenmenin (5 seed × 3 sıra) tabloları ve geri dönüş kararları
- `results/tables.md`: `evaluate.py`'nin ürettiği tablolar
- `results/run_info.json`: ortam, token bütçesi, kesilme oranları, süreler
- `logs/run.log`: çıkarım logu

Ortak kod: `thesis/shared/benchmark.py` (veri, resmi bölme),
`thesis/shared/laya_runner.py` (Laya çalıştırma),
`thesis/shared/metrics.py` (puanlama).

## Yeniden çalıştırma

```powershell
cd <LOCAL_WORKSPACE>\adaptive-llm-routing
..\LLMRouterBench\.venv\Scripts\python.exe -X utf8 thesis\experiments\03_benchmark_informed\run.py
..\LLMRouterBench\.venv\Scripts\python.exe -X utf8 thesis\experiments\03_benchmark_informed\evaluate.py
```

`run.py` yaklaşık 9 dakika sürer ve `artifacts/e03_laya_types.csv` ile
`results/run_info.json` dosyalarının üzerine yazar. `evaluate.py` GPU
gerektirmez ve birkaç dakika sürer.

## Sonraki deney: E04

E04, 7 Kasım 2026'da kullanıcının isteğiyle **Fikir 4 ve 5** için ayrıldı.

- **Fikir 4 — Sorgu kesilmesini azaltmak:** Laya'nın türü daha doğru
  tanımasını sağlayabilir. Ama E03, tür hatalarının yalnızca yaklaşık 0,3–0,5
  puana mal olduğunu gösterdi. Bu yüzden tek başına kazancı sınırlı olabilir.
- **Fikir 5 — Zorluk sorusu:** Doğrudan türlerin kabalığını hedefliyor (yaklaşık
  2,4 puanlık açık). "Kolay kod → Qwen2.5-Coder, zor kod → Qwen3-8B" gibi
  ayrımları öğrenebilir. Daha umut verici görünüyor.
