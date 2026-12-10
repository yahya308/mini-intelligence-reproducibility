# E02 — Laya Profile-Assisted Zero-Shot Routing

## Amaç

Fine-tune edilmemiş Laya'ya, benchmark bilgisi vermeden, yalnızca resmi model
kartlarından çıkarılmış **model profilleri** verildiğinde yönlendirme başarısının
E01'e (yalnızca model adları) göre ne kadar değiştiğini ölçmek.

## Neden plan değişti?

İlk plan, E01'deki 20 seçenekli soruya her modelin profilini eklemekti. Bu
tasarım çalışmaz:
- Laya'da tüm seçenekler 192 tokenlık ortak bir alana (`head_max_len`) sığmak
  zorunda. 20 profil toplam 626 token tutuyor.
- Laya bu durumda hata vermeden her seçeneği yaklaşık 7 tokena keser. Laya'nın
  gördüğü girdi E01'dekiyle aynı olurdu ve profiller hiç görünmezdi.

Bu yüzden E02 iki varyantla yapıldı. İkisinde de soru metinleri bütçeye
kesilmeden sığıyor. `run.py`, herhangi bir seçenek ya da talimat kesilecekse
deneyi başlatmadan durur.

### E02a — İki aşamalı: soru türü → profil tablosu

1. Laya'ya sorunun **türü** sorulur. 8 kısa seçenek var: `math`, `code`,
   `medical`, `finance`, `science`, `logic`, `emotion`, `general`. Bunlar
   dataset adları değil, genel görev türleri.
2. Tür, **yalnızca profillerdeki `capability_tags` alanından** kurulan bir
   tabloyla modele eşlenir:
   - Bir modelin bir tür için uygunluğu = türle eşleşen etiket sayısı / modelin
     toplam etiket sayısı. Böylece uzman modeller öne çıkar.
   - En yüksek uygunluğa sahip modellerin hepsi aday kalır. Keyfi bir
     eşitlik bozma yapılmaz; skor, adaylar arasından eşit olasılıkla seçimin
     beklenen değeridir.
3. Seçenek sırasının etkisini görmek için soru **3 farklı seçenek sırasıyla**
   soruldu. Ana skor üç sıranın ortalamasıdır.

Profil tablosu:

| Tür | Aday modeller |
|---|---|
| math | DeepSeek-R1-0528-Qwen3-8B, DeepSeek-R1-Distill-Qwen-7B, Fin-R1, GLM-Z1-9B-0414, OpenThinker3-7B |
| code | Qwen2.5-Coder-7B-Instruct |
| medical | Llama-3.1-8B-UltraMedical |
| finance | Fin-R1 |
| science | Intern-S1-mini |
| logic | DeepSeek-R1-0528-Qwen3-8B, DeepSeek-R1-Distill-Qwen-7B, Fin-R1, GLM-Z1-9B-0414, OpenThinker3-7B, Qwen3-8B |
| emotion | Llama-3.1-8B-Instruct, gemma-2-9b-it |
| general | internlm3-8b-instruct |

### E02b — Model başına evet/hayır

Her model için ayrı bir evet/hayır sorusu sorulur: *"Model: <ad>. Profile:
<resmi profil> Is this model well suited to answer the user's query
correctly?"* "Evet" olasılığı en yüksek olan model seçilir.

## Protokol

| | |
|---|---|
| Benchmark | LLMRouterBench, performance setting |
| Aday model / dataset / sorgu | 20 / 15 / 11.481 |
| Laya'ya verilen | Sorgu metni (`prompt`) + soru. Dataset adı yok, benchmark skoru yok |
| Laya ayarları | E01 ile aynı: fast path, batch 8, `max_len` 512, `head_max_len` 192 |
| Değerlendirme | (1) Tüm sorgular. (2) Resmi `split_by_dataset_then_prompt` bölmesinin test kısmı (%30); seed'ler 42, 999, 2024, 2025, 3407 |
| Güven aralığı | Tüm sorgularda eşleştirilmiş bootstrap (paired bootstrap), 2000 örnek |
| GPU | NVIDIA GeForce RTX 4070 Laptop GPU |

E02 zero-shot olduğu için eğitim verisi kullanılmaz; test bölmesi yalnızca E03
ve literatürle karşılaştırılabilirlik için raporlanır. E01, `per_query.csv`
üzerinden aynı test bölmelerinde yeniden puanlandı.

## Sonuçlar

| Yöntem | Tüm sorgular | Test (5 seed) | Test Dataset-Avg |
|---|---:|---:|---:|
| E01 Strict Zero-Shot (yalnızca ad) | %47,72 | %47,76 ± 0,32 | %44,70 |
| **E02a Tür → profil tablosu** | **%57,14** | **%56,81 ± 0,40** | **%58,08** |
| E02b Model başına evet/hayır | %50,30 | %50,03 ± 0,19 | %52,30 |
| Random Expected | %49,14 | %49,10 ± 0,49 | %48,22 |
| Best Single (Qwen3-8B) | %67,35 | %66,72 ± 0,87 | %68,01 |
| Dataset Oracle | %71,18 | %71,30 ± 0,60 | %73,74 |
| Query Oracle | %90,42 | %90,17 ± 0,50 | %91,64 |
| (Analiz) E02a, tür kusursuz bilinseydi | %57,08 | %56,96 ± 0,47 | %58,52 |

Eşleştirilmiş farklar (tüm sorgular, yüzde puan, %95 güven aralığı):

| Karşılaştırma | Fark | %95 GA |
|---|---:|---:|
| E02a − Random | +8,00 | [+7,54; +8,45] |
| E02a − E01 | +9,42 | [+8,59; +10,24] |
| E02a − Best Single | −10,21 | [−10,95; −9,48] |
| E02b − Random | +1,16 | [+0,39; +1,93] |
| E02b − E01 | +2,58 | [+1,60; +3,57] |
| E02b − Best Single | −17,05 | [−17,95; −16,07] |

## Bulgular

1. **Profil bilgisi, doğru soru tasarımıyla anlamlı bir kazanç sağlıyor.**
   E02a, E01'den 9,4 puan ve rastgele seçimden 8,0 puan yukarıda. İki fark da
   istatistiksel olarak anlamlı.

2. **Ama "her şeyi Qwen3-8B'ye gönder" kuralının 10,2 puan gerisinde.** Model
   kartlarıyla yapılan yönlendirme, tek bir güçlü modeli her yerde kullanmaktan
   daha kötü.

3. **Laya soru türünü büyük ölçüde doğru tanıyor.** Tahmin edilen tür, dataset'in
   beklenen türüyle %74,5–75,8 oranında örtüşüyor:
   - Tek türlü dataset'lerde çok yüksek: aime %97 math, math500 %96 math, finqa
     %98 finance, meld %99 emotion, kandk %100 logic, bbh %95 logic, medqa %90
     medical.
   - Karışık dataset'lerde dağınık: gpqa, livecodebench, korbench, mmlupro.

4. **Darboğaz Laya değil, profil tablosu.** Tür kusursuz bilinseydi bile skor
   %57,08 olurdu, yani E02a ile (%57,14) aynı. Sebep şu: profiller uzman
   modelleri öne çıkarıyor, oysa bu benchmark'ın en güçlü modeli Qwen3-8B bir
   genel model. 8 etiketi olduğu için profil tablosunda yalnızca `logic`
   adayları arasında yer alıyor. Örnekler:
   - **Kod:** Qwen2.5-Coder'a gitmek humaneval'de (%72,8 vs Best Single %62,2)
     ve mbpp'de (%65,7 vs %54,7) kazandırıyor, ama livecodebench'te kaybettiriyor
     (%39,3 vs %67,7).
   - **Matematik:** Matematik adaylarına gitmek aime'de (%45,1 vs %76,7) ve
     mathbench'te (%80,6 vs %95,3) kaybettiriyor.

5. **E02b neredeyse rastgele seviyede** (rastgeleye göre yalnızca +1,2 puan).
   - Laya hemen her model için "evet" diyor: model başına ortalama P(evet)
     0,53–0,63 gibi dar bir aralıkta. Sorguların yalnızca %6,6'sında hiçbir
     model 0,5'i geçmiyor.
   - 20 ayrı evet/hayır sorusunun olasılıkları birbiriyle karşılaştırılabilir
     değil. Laya checkpoint'i de yükleme sırasında güven skorlarının kalibre
     olmadığını uyarıyor.
   - Seçimler anlamsız biçimde yığılıyor: internlm3-8b-instruct %21,6 ile en
     çok seçilen model; humaneval'de %79, livecodebench'te %68 oranında
     seçiliyor.
   - Profil uzunluğu ile seçilme oranı arasında orta düzeyde pozitif bir
     ilişki var (Spearman 0,39). Uzun profillerin avantajlı olduğundan
     şüphelenmek için yeterli.

6. **Seçenek sırasının etkisi küçük.** E02a'nın üç sırası %56,88–57,44
   arasında.

## Hız ve kaynak kullanımı

| | E01 | E02a (sıra başına) | E02b (20 soru) |
|---|---:|---:|---:|
| ms / sorgu | 13,35 | 11,85–11,97 | 236,9 |
| Peak VRAM | 2,42 GB | 2,46–2,50 GB | 2,50 GB |
| Sorgu için kalan token | 316 | 423 | 406 |
| Kesilen sorgu oranı | %46,3 | %34,9 | %36,4 |

E02b, E02a'dan 20 kat daha pahalı ve daha kötü sonuç veriyor.

**Teknik not:** Laya bir sorgunun bütün sorularını aynı forward'a koyar. 20
soru tek seferde verildiğinde forward başına 160 satır oluşuyor; fast path bu
yeni boyut için CPU'da TileLang çekirdeği derlemeye başlıyor ve bu RAM'i
şişiriyor. `run.py` bu yüzden her geçişe tek soru verir: forward başına E01'deki
gibi 8 satır olur ve E01'de derlenmiş çekirdekler kullanılır.

## Sınırlılıklar

- **Tür kategorileri:** Kategoriler genel görev türleri, ama benchmark'taki
  alanlar bilinerek seçildi. Bu, hafif bir tasarım sızıntısı riski taşır.
- **Profil → model kuralı:** Özgüllük kuralı tek bir tercih; farklı bir kural
  farklı bir tablo üretir. "Tür kusursuz bilinseydi" analizi, sonucu asıl
  tablonun belirlediğini gösteriyor.
- **E02a skoru beklenen değerdir:** Aday modeller arasından eşit olasılıkla
  seçim varsayılır.
- **Referansların tanımı:** Best Single ve Dataset Oracle, değerlendirilen
  kümenin içinde seçilir (E01 ile aynı tanım).
- **Isınma turu:** Rastgele 1.000 sorguyla yapıldı; E01'de tüm kümeyle
  yapılmıştı.
- **`run_info.json`'daki `dirty: true`:** Yalnızca çalışma sırasında yazılan
  `logs/run.log` dosyasından kaynaklanıyor. Kod `fd9ffdf` commit'inde.

## Dosyalar

- `e02_design.py`: Laya soruları, tür listesi ve profil → model kuralı
- `run.py`: Laya çıkarımı (GPU); bütçe kontrolü dahil
- `evaluate.py`: puanlama (CPU); tablolar ve özet
- `config/model_profiles.json`, `config/PROFILE_SOURCES.md`: profiller ve kaynakları
- `artifacts/e02a_per_query.csv`: her sorgu için 3 sıradaki tür tahmini ve sıra 0'ın tür olasılıkları
- `artifacts/e02b_per_query.csv`: her sorgu için 20 modelin P(evet) değeri ve seçilen model
- `artifacts/per_query_scores.csv`: her sorgu için E01, E02a (sıra bazında dahil) ve E02b skorları
- `results/summary.json`: tüm metrikler, seed bazında sonuçlar, bootstrap ve tanı bilgileri
- `results/tables.md`: `evaluate.py`'nin ürettiği tablolar
- `results/run_info.json`: ortam, token bütçeleri, kesilme oranları, süreler
- `logs/run.log`: çıkarım logu

## Yeniden çalıştırma

```powershell
cd <LOCAL_WORKSPACE>\adaptive-llm-routing
..\LLMRouterBench\.venv\Scripts\python.exe -X utf8 thesis\experiments\02_profile_assisted_zero_shot\run.py
..\LLMRouterBench\.venv\Scripts\python.exe -X utf8 thesis\experiments\02_profile_assisted_zero_shot\evaluate.py
```

`run.py` yaklaşık 55 dakika sürer (E02b ~45 dk) ve `artifacts/` ile
`results/run_info.json` dosyalarının üzerine yazar. `evaluate.py` GPU
gerektirmez ve birkaç dakika sürer.

## Sonraki deney

E03 — Benchmark-Informed: E02a'daki iki aşamalı yapı korunur, ama tür → model
tablosu profillerden değil, yalnızca eğitim bölmesinden (%70) öğrenilir.
Sonuçlar: `../03_benchmark_informed/README.md` (test %67,40, E02a'dan +10,58
puan).
