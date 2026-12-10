# E04 — Laya puanlarıyla çok kategorili yönlendirme

## Amaç

Laya'nın en yüksek puan verdiği tek kategoriye göre model seçimini, en yüksek
puanlı üç ve beş kategoriyi birlikte kullanan iki yöntemle karşılaştırmak.
Üç yöntem aynı Laya çıktılarını, aynı eğitim tablolarını ve aynı test
sorgularını kullanır.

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

Her bölme ve seçenek sırası için eğitim sorguları Laya'nın en yüksek puan
verdiği kategoriye atanır. Her kategorideki eğitim sorgularının kayıtlı
cevap puanları model başına ortalanır. Böylece üç yöntemin de kullandığı
8 kategori × 20 model tablosu elde edilir. Eğitimde örneği bulunmayan bir
kategorinin satırına modellerin genel eğitim ortalamaları yazılır.

| Yöntem | Kullanılan kategori sayısı |
|---|---:|
| E04-A | 1 |
| E04-B | 3 |
| E04-C | 5 |

Bir test sorgusu için Laya'nın en yüksek puan verdiği `k` kategori alınır.
Kaydedilen puanlar dört ondalık basamağa yuvarlanmıştır. En yüksek puan
eşitse Laya'nın kaydedilen kategori seçimi önceliklidir. Diğer eşitlikler
ilgili soru sırasındaki seçenek dizilimine göre çözülür.
Seçilen kategoriler kümesi $C_k$, Laya'nın kategori puanı $p_c$ ve eğitim
tablosundaki model ortalaması $A_{c,m}$ olsun. Ağırlıkları toplamları %100
olacak biçimde ölçekleyip her modelin uygunluk puanını hesaplarız.

$$
w_c = \frac{p_c}{\sum_{j \in C_k} p_j}, \qquad
\operatorname{uygunluk}(m) = \sum_{c \in C_k} w_c A_{c,m}
$$

En yüksek uygunluk puanını alan model seçilir. E03'teki gibi eşitlikte
genel eğitim ortalaması en yüksek model önceliklidir.

Örneğin kodlama %85 ve matematik %15 ağırlık alırsa, ilgili eğitim
ortalamaları 90 ve 10 olan modelin uygunluğu 78 olur. Ortalamaları 80 ve 82
olan modelin uygunluğu 80,3 olur ve ikinci model seçilir.

E04-A, E03'ün tek kategori kullanan Fikir 1 varyantını yeniden üretir.
Yayımlanmış E03 ana sonucu (1+2+3), sekiz kategoriyi ağırlıklandırır ve eğitim
içi çapraz doğrulamaya dayalı geri dönüş uygular. E04 üç yöntemde aynı
tabloyu kullanarak yalnızca kategori sayısının etkisini ölçer. Her iki E03
varyantı aynı bölmelerde hesaplandı ve sorgu başına puanları kayıtlı E03
çıktılarıyla doğrulandı.

## Değerlendirme

Her test sorgusunun puanı, üç seçenek sırasının seçtiği modellerin kayıtlı
cevap puanlarının ortalamasıdır. **Sample-Avg** her bölmede sorgulara eşit
ağırlık verir. **Dataset-Avg** önce veri kümesi içindeki ortalamayı alır,
ardından 15 veri kümesine eşit ağırlık verir. Sonuçlar beş bölmenin
ortalaması olarak raporlanır. Model dağılımı, her test sorgusu ve seçenek
sırasındaki model seçimini sayar. Aynı sorgu birden çok bölmenin test
kümesinde yer alabilir.

## Sonuçlar

| Yöntem | Sample-Avg ± std. sapma | Dataset-Avg | E03 ana sonuca fark (puan) | E03 Fikir 1'e fark (puan) |
|---|---:|---:|---:|---:|
| E03 ana sonuç (1+2+3) | %67,40 ± 0,73 | %68,51 | — | −0,29 |
| E03 Fikir 1 | %67,69 ± 0,77 | %68,47 | +0,29 | — |
| **E04-A · ilk 1** | **%67,69 ± 0,77** | %68,47 | +0,29 | 0,00 |
| E04-B · ilk 3 | %67,46 ± 0,90 | %68,55 | +0,06 | −0,23 |
| E04-C · ilk 5 | %67,45 ± 0,83 | **%68,59** | +0,05 | −0,24 |

E04-A sorgu ağırlıklı ortalamada ilk sırada yer aldı ve beş bölmenin
dördünde en yüksek skoru aldı. 2025 tohumlu bölmede E04-B ve E04-C aynı
skorla E04-A'yı geçti. E04-C, veri kümelerine eşit ağırlık verildiğinde
E04-A'yı 0,12 puan geçti. Farklar yuvarlanmamış ortalamalardan hesaplandı.

Her bölmede 2.000 eşleştirilmiş bootstrap örneklemiyle %95 güven aralıkları
hesaplandı. E04-B ve E04-C'nin E04-A'ya göre farklarının ve üç E04
yönteminin E03 ana sonucuna göre farklarının güven aralıkları beş
bölmenin tamamında sıfırı içerdi. Aynı durum E04-C ile E04-B arasındaki
0,01 puanlık fark için de geçerliydi.
[Bölme bazında sonuçlar ve karşılaştırmalar](results/tables.md)

### Seçilen modeller

Her yöntemde bölmelerdeki 17.247 test kaydı × 3 seçenek sırası üzerinden toplam
51.741 model seçimi sayıldı. Tablo en az bir kez seçilen yedi modeli
gösterir.

| Model | E04-A | E04-B | E04-C |
|---|---:|---:|---:|
| Qwen3-8B | %45,92 | %63,29 | %64,70 |
| GLM-Z1-9B-0414 | %19,01 | %9,11 | %9,21 |
| glm-4-9b-chat | %15,34 | %9,23 | %8,78 |
| DeepSeek-R1-0528-Qwen3-8B | %13,83 | %14,32 | %13,74 |
| NVIDIA-Nemotron-Nano-9B-v2 | %4,81 | %3,74 | %3,21 |
| gemma-2-9b-it | %1,09 | %0,12 | %0,15 |
| cogito-v1-preview-llama-8B | %0,00 | %0,20 | %0,20 |

Üç ve beş kategori ağırlıklandırıldığında Qwen3-8B'nin seçim payı sırasıyla
17,37 ve 18,78 yüzde puan arttı.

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
- [Eğitimden öğrenilen kategori × model tabloları](results/learned_tables.csv)
- [Sorgu ve seçenek sırası başına model seçimleri ve test puanları](artifacts/test_routes.csv)
- [Çalışma ortamı ve girdi dosyalarının SHA-256 özetleri](results/run_info.json)
- [Çalışma günlüğü](logs/run.log)

## Yeniden çalıştırma

Proje kökünden aşağıdaki komutu çalıştırın. Yerel LLMRouterBench veri
dosyaları ve kayıtlı E03 Laya puanları gerekir. Bu çalıştırma yerel
değerlendirme ortamında yaklaşık 75 saniye sürdü. Çalışma bilgisinde
başlangıçtaki Git durumu ve kullanılan betiklerin SHA-256 özetleri yer alır.

```powershell
..\LLMRouterBench\.venv\Scripts\python.exe -X utf8 -B thesis\experiments\04_top_k_category_routing\evaluate.py
```
