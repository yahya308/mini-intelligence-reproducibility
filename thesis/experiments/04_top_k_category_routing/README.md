# E04 — Laya puanlarıyla çok kategorili yönlendirme

## Amaç

Laya'nın en yüksek puan verdiği tek kategoriye göre model seçimini, en yüksek
puanlı üç ve beş kategoriyi birlikte kullanan iki yöntemle karşılaştırmak.
Üç yöntem aynı Laya çıktılarını ve aynı eğitim/test bölmelerini kullanır.
Her yöntem, seçtiği kategori sayısını hem başarı tablosunu öğrenirken hem de
test sorgularını yönlendirirken uygular.

## E03'ten devralınan protokol

- LLMRouterBench'in performans ayarı 15 veri kümesinden 11.481 sorgu ve 20
  aday LLM içerir. Değerlendirme, aday modellerin benchmark'taki kayıtlı
  cevap puanlarını kullanır. E04 sırasında aday LLM'lerden yeni cevap üretilmez.
  [Veri kümeleri ve aday modeller](../../config/llmrouterbench_performance.yaml)
- Resmî `split_by_dataset_then_prompt` bölmesi, 42, 999, 2024, 2025 ve 3407
  rastgele tohumlarıyla çalışır. Her bölmede eğitimde 8.031–8.033 (%70),
  testte 3.448–3.450 (%30) sorgu bulunur. Tablo yalnızca eğitim sorgularının
  cevap puanlarını kullanır. Test puanları, model seçimi tamamlandıktan
  sonra değerlendirmeye girer.
- Laya aynı sorguyu sekiz seçenekle, üç farklı seçenek sırası kullanarak
  puanlar. Kategoriler `math`, `code`, `medical`, `finance`, `science`,
  `logic`, `emotion` ve `general`. E04, E03'te kaydedilen tüm kategori
  puanlarını yeniden kullanır. Bu puanlar mevcut Laya kontrol noktasının
  dondurulmuş çıktılarıdır.
  [E03 yöntemi](../03_benchmark_informed/README.md) ·
  [Kaydedilen Laya puanları](../03_benchmark_informed/artifacts/e03_laya_types.csv)

## Yöntem

| Yöntem | Kullanılan kategori sayısı |
|---|---:|
| E04-A | 1 |
| E04-B | 3 |
| E04-C | 5 |

### Kategori ağırlıkları

Her eğitim ve test sorgusu için Laya'nın en yüksek puan verdiği `k`
kategori alınır. Kaydedilen puanlar dört ondalık basamağa yuvarlanmıştır.
En yüksek puan eşitse Laya'nın kaydedilen kategori seçimi önceliklidir.
Diğer eşitlikler ilgili soru sırasındaki seçenek dizilimine göre çözülür.
Seçilen kategorilerdeki pozitif puanlar kendi toplamlarına bölünür.
Diğer kategoriler sıfır ağırlık alır. Tüm puanlar sıfırsa, Laya'nın
kaydedilen kategorisi %100 ağırlık alır.

Sorgu $i$ için seçilen kategoriler kümesi $C_k(i)$ ve Laya puanı $p_{i,c}$
olsun. Pozitif toplamlı bir sorguda $c \in C_k(i)$ için ağırlık şöyledir.

$$
w_{i,c} = \frac{p_{i,c}}{\sum_{j \in C_k(i)} p_{i,j}}
$$

### Eğitim ve model seçimi

Her yöntem, rastgele bölme ve seçenek sırası için ayrı bir 8 kategori ×
20 model tablosu öğrenilir. Eğitim sorguları kümesi $T$ ve model $m$'nin
sorgu $i$ için kayıtlı cevap puanı $s_{i,m}$ olsun. Kategori $c$ için
pozitif eğitim desteği olduğunda kategori-model ortalaması şöyledir.

$$
A_{c,m} = \frac{\sum_{i \in T} w_{i,c}\,s_{i,m}}{\sum_{i \in T} w_{i,c}}
$$

Örneğin bir eğitim sorgusu kodlamaya %85 ve matematiğe %15 bağlıysa,
20 modelin cevap puanları ilgili iki kategori ortalamasına sırasıyla
0,85 ve 0,15 ağırlıkla girer. Bir kategorinin toplam ağırlığı tam olarak
sıfırsa o satırda her modelin tüm eğitim sorgularındaki ortalaması
kullanılır. Pozitif destek küçük olsa da ağırlıklı ortalama korunur.

Testte her yöntem kendi eğitim tablosunu kullanır. Bir test sorgusunda
model $m$'nin uygunluk puanı $\sum_{c \in C_k(i)} w_{i,c} A_{c,m}$ olur.
En yüksek uygunluk puanını alan model seçilir. E03'teki gibi eşitlikte
genel eğitim ortalaması en yüksek model önceliklidir.

Örneğin kodlama %85 ve matematik %15 ağırlık alırsa, ilgili eğitim
ortalamaları 90 ve 10 olan modelin uygunluğu 78 olur. Ortalamaları 80 ve 82
olan modelin uygunluğu 80,3 olur ve ikinci model seçilir.

E04-A'nın model seçimleri her bölmede ve seçenek sırasında E03'ün tek
kategori kullanan Fikir 1 varyantıyla ve arşivdeki E04-A ile birebir
eşleşti. E03 ana sonucu (1+2+3), sekiz kategoriyi ağırlıklandırır ve eğitim
içi çapraz doğrulamaya dayalı geri dönüş uygular. İki E03 varyantı aynı
bölmelerde hesaplandı ve sorgu başına puanları kayıtlı E03 çıktılarıyla
doğrulandı.

Önceki E04 çalıştırmasında eğitim sorguları tek kategoriye atanıyor,
3 ve 5 kategori ağırlıkları yalnızca testte kullanılıyordu. Bu çalıştırmanın
kodu, sonuçları ve raporu özgün halleriyle arşivde duruyor. Arşiv raporundaki
E03 ve yapılandırma bağlantıları eski klasör konumuna göre yazılmıştır.
Bu kaynaklara yukarıdaki protokol bağlantılarından ulaşılabilir.
[Önceki E04](archive/hard_training/README.md)

## Değerlendirme

Her test sorgusunun puanı, üç seçenek sırasının seçtiği modellerin kayıtlı
cevap puanlarının ortalamasıdır. **Sample-Avg** her bölmede sorgulara eşit
ağırlık verir. **Dataset-Avg** önce veri kümesi içindeki ortalamayı alır,
ardından 15 veri kümesine eşit ağırlık verir. Sonuçlar beş bölmenin
ortalaması olarak raporlanır. Her bölme için eşleştirilmiş bootstrap
karşılaştırmaları aynı test sorgularının puan farklarını kullanır.
Dataset-Avg güven aralıkları, veri kümelerinin eşit ağırlığını korumak
için sorguları her veri kümesinin içinde yeniden örnekler.
Model dağılımı, her test sorgusu ve seçenek sırasındaki model seçimini
sayar. Aynı sorgu birden çok bölmenin test kümesinde yer alabilir.

## Sonuçlar

| Yöntem | Sample-Avg ± std. sapma | Dataset-Avg | E03 ana sonuca fark (puan) | E03 Fikir 1'e fark (puan) |
|---|---:|---:|---:|---:|
| E03 ana sonuç (1+2+3) | %67,40 ± 0,73 | %68,51 | — | −0,29 |
| E03 Fikir 1 | %67,69 ± 0,77 | %68,47 | +0,29 | — |
| **E04-A · ilk 1** | **%67,69 ± 0,77** | **%68,47** | +0,29 | 0,00 |
| E04-B · ilk 3 | %67,22 ± 0,96 | %68,37 | −0,18 | −0,47 |
| E04-C · ilk 5 | %67,18 ± 0,94 | %68,36 | −0,21 | −0,51 |

E04-A iki ölçütte de en yüksek ortalamayı aldı. E03 sütunları Sample-Avg
farkını verir. Dataset-Avg'de E03 ana sonucuna göre A, B ve C'nin farkı
sırasıyla −0,05, −0,14 ve −0,15 puan oldu. E03 Fikir 1'e göre farklar
0,00, −0,09 ve −0,10 puandı. Farklar yuvarlanmamış ortalamalardan hesaplandı.

| Yöntem | İlk çalıştırmaya göre Sample-Avg farkı (puan) | İlk çalıştırmaya göre Dataset-Avg farkı (puan) |
|---|---:|---:|
| E04-A | 0,00 | 0,00 |
| E04-B | −0,24 | −0,18 |
| E04-C | −0,26 | −0,23 |

Her bölmede 2.000 eşleştirilmiş bootstrap örneklemiyle %95 güven aralıkları
hesaplandı. Aşağıdaki karşılaştırmalarda güven aralığının tamamı sıfırın
altında kaldı.

| Karşılaştırma | Sample-Avg tohumları | Dataset-Avg tohumları |
|---|---:|---:|
| E04-B − E03 ana sonuç | 999 | 999 |
| E04-C − E03 ana sonuç | 999 | 999 |
| E04-B − E03 Fikir 1 | 999 | — |
| E04-C − E03 Fikir 1 | 999 | — |
| E04-B − ilk çalıştırmadaki E04-B | 999 | 999 |
| E04-C − ilk çalıştırmadaki E04-C | 999, 2024 | 999 |

E04-A ile E03 ana sonucu dahil tablonun dışında kalan tüm güven aralıkları
sıfırı içerdi.
[Bölme bazında sonuçlar ve karşılaştırmalar](results/tables.md)

### Seçilen modeller

Her yöntemde bölmelerdeki 17.247 test kaydı × 3 seçenek sırası üzerinden toplam
51.741 model seçimi sayıldı. Tablo en az bir kez seçilen yedi modeli
gösterir.

| Model | E04-A | E04-B | E04-C |
|---|---:|---:|---:|
| Qwen3-8B | %45,92 | %73,82 | %77,09 |
| GLM-Z1-9B-0414 | %19,01 | %6,71 | %6,07 |
| glm-4-9b-chat | %15,34 | %5,60 | %4,17 |
| DeepSeek-R1-0528-Qwen3-8B | %13,83 | %13,10 | %12,06 |
| NVIDIA-Nemotron-Nano-9B-v2 | %4,81 | %0,00 | %0,00 |
| gemma-2-9b-it | %1,09 | %0,00 | %0,00 |
| cogito-v1-preview-llama-8B | %0,00 | %0,77 | %0,61 |

İlk çalıştırmaya göre Qwen3-8B'nin seçim payı E04-B'de %63,29'dan %73,82'ye,
E04-C'de %64,70'ten %77,09'a yükseldi.

### Eğitim desteği

Beş bölme ve üç seçenek sırası boyunca en düşük kategori desteği
E04-A'da 14, E04-B'de 111,65, E04-C'de 176,25 ağırlık birimiydi. Laya
önbelleğinde tüm puanları sıfır olan sorgu bulunmadı. Bütün öğrenilen
kategori satırları pozitif desteğe sahipti.

## Sınırlılıklar

- Laya'nın puanları çoktan seçmeli bir görevden gelir. Yöntem bu dağılımı
  göreli kategori ağırlığı olarak kullanır. Kategori ağırlıklarının
  kalibrasyonu bu deneyin kapsamı dışındadır.
- E03'te Laya'ya verilen sorguların %34,9'u token bütçesi nedeniyle kesildi.
  E04 aynı puanları kullandığı için bu kısıtı devralır.
  [E03 çalışma bilgisi](../03_benchmark_informed/results/run_info.json)
- Bu çalışma çevrimdışı değerlendirme yapar. Yönlendirme kalitesi benchmark
  puanlarına dayanır. Gecikme ölçümleri E03'ün Laya çıkarımı için mevcuttur.

## Dosyalar

- [Değerlendirme betiği](evaluate.py)
- [Kategori sıralama ve ağırlıklandırma kodu](routing.py)
- [Metrikler ve karşılaştırmalar](results/summary.json)
- [Sonuç tabloları](results/tables.md)
- [Yöntem bazında öğrenilen tablolar, pozitif katkı sayısı ve toplam ağırlık](results/learned_tables.csv)
- [Sorgu ve seçenek sırası başına model seçimleri ve test puanları](artifacts/test_routes.csv)
- [Çalışma ortamı ve girdi dosyalarının SHA-256 özetleri](results/run_info.json)
- [Çalışma günlüğü](logs/run.log)

## Yeniden çalıştırma

Proje kökünden aşağıdaki komutu çalıştırın. Yerel LLMRouterBench veri
dosyaları ve kayıtlı E03 Laya puanları gerekir. Çalışma bilgisinde sürüm,
başlangıçtaki Git durumu ile betiklerin ve girdi dosyalarının SHA-256
özetleri yer alır.

```powershell
..\LLMRouterBench\.venv\Scripts\python.exe -X utf8 -B thesis\experiments\04_top_k_category_routing\evaluate.py
```
