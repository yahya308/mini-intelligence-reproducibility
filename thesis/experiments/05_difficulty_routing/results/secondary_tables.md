# E05 ikincil analizler

## kNN karışımları · beş resmî bölmenin ortalaması

Karışımlar baş+son görünümünü kullanır: kNN'nin model başarı tahmini ile Laya tablosunun tahmini `w · kNN + (1 − w) · tablo` olarak birleştirilir. Kategori karışımı kategori tablosunu, kategori × zorluk karışımı 30 sözde gözlemle kategoriye çekilmiş kategori × zorluk tablosunu kullanır (30'dan az eğitim örneği olan hücrede kategori ortalaması). `w` her bölmenin eğitim sorgularında beş katlı doğrulamayla seçilir. Karışımlar ve kNN eşitlikte eğitimdeki ortalama başarısı yüksek modeli seçer; A–D tablo kolları eğitimdeki Best Single'ı, o da yoksa en küçük model sırasını seçer.

| Yöntem | Sample-Avg ± SS (puan) | Dataset-Avg ± SS (puan) |
|---|---:|---:|
| kNN · baş+son | 69.03% ± 0.42 | 70.33% ± 0.75 |
| Karışım · kNN + kategori | 69.69% ± 0.51 | 70.46% ± 0.79 |
| Karışım · kNN + kategori × zorluk | 69.73% ± 0.41 | 70.48% ± 0.86 |
| A · baş, kategori | 67.69% ± 0.77 | 68.47% ± 0.88 |
| C · baş+son, kategori | 67.65% ± 0.74 | 68.17% ± 0.86 |
| Best Single (eğitim) | 66.72% ± 0.87 | 68.01% ± 1.08 |

Resmî bölmelerde A'nın seçimleri E04-A'nın kayıtlı seçimleriyle, kNN'nin seçimleri tek başına kNN taban çizgisinin kayıtlı seçimleriyle birebir aynıdır (doğrulandı).

## Temel karşılaştırmalar

Sample-Avg farkları her bölmede 2.000 eşleştirilmiş sorgu örneklemiyle test edilir. GA > 0 ve GA < 0 sütunları %95 aralığı sıfırı dışarıda bırakan bölmeleri gösterir. Dataset-Avg farkı yalnız ortalama olarak verilir.

| Kıyas | Δ Sample-Avg (puan) | Δ Dataset-Avg (puan) | GA > 0 | GA < 0 |
|---|---:|---:|---:|---:|
| Karışım · kNN + kategori × zorluk − Karışım · kNN + kategori | +0.04 | +0.02 | — | — |
| Karışım · kNN + kategori − kNN · baş+son | +0.65 | +0.12 | 2025, 3407 | — |
| Karışım · kNN + kategori × zorluk − kNN · baş+son | +0.70 | +0.14 | 2025, 3407 | — |
| Karışım · kNN + kategori − A · baş, kategori | +2.00 | +1.99 | 42, 999, 2024, 2025 | — |
| Karışım · kNN + kategori × zorluk − A · baş, kategori | +2.04 | +2.01 | 42, 999, 2024, 2025 | — |
| kNN · baş+son − A · baş, kategori | +1.34 | +1.87 | 999, 2024, 2025 | — |

## Seçilen kNN ağırlıkları

Eğitim içi doğrulamada her ağırlığın havuzlanmış ortalama sorgu başarısı da verilir. Eşitlikte daha yüksek kNN ağırlığı seçilir.

| Seed | w · kategori | w · kategori × zorluk | Doğrulama · kategori | Doğrulama · kategori × zorluk |
|---|---:|---:|---:|---:|
| 42 | 0.75 | 0.5 | 1: 69.879% · 0.75: 70.352% · 0.5: 70.120% · 0.25: 69.605% · 0: 68.065% | 1: 69.879% · 0.75: 70.319% · 0.5: 70.423% · 0.25: 70.045% · 0: 68.929% |
| 999 | 0.75 | 0.5 | 1: 69.755% · 0.75: 70.166% · 0.5: 69.842% · 0.25: 69.107% · 0: 68.534% | 1: 69.755% · 0.75: 70.178% · 0.5: 70.186% · 0.25: 69.900% · 0: 69.348% |
| 2024 | 0.75 | 0.5 | 1: 69.207% · 0.75: 69.348% · 0.5: 69.240% · 0.25: 68.945% · 0: 68.265% | 1: 69.207% · 0.75: 69.502% · 0.5: 69.518% · 0.25: 69.319% · 0: 68.555% |
| 2025 | 0.75 | 0.75 | 1: 70.024% · 0.75: 70.310% · 0.5: 70.090% · 0.25: 69.654% · 0: 68.264% | 1: 70.024% · 0.75: 70.372% · 0.5: 70.327% · 0.25: 70.065% · 0: 68.986% |
| 3407 | 0.75 | 0.5 | 1: 68.924% · 0.75: 69.555% · 0.5: 69.489% · 0.25: 68.949% · 0: 67.700% | 1: 68.924% · 0.75: 69.509% · 0.5: 69.879% · 0.25: 69.717% · 0: 68.381% |

## Veri kümesi dışı kontrol · LiveCodeBench

Model seçimleri diğer 14 veri kümesinin 10426 sorgusundan öğrenilir ve LiveCodeBench'in 1055 sorgusuna uygulanır. Eğitim içi doğrulamanın kat tohumu 42'dir. Eğitim verisi resmî bölmelerden farklı olduğu için buradaki A, E04-A'nın kendisi değil, aynı kuralın bu eğitim kümesindeki karşılığıdır. Tek veri kümesi olduğundan Dataset-Avg Sample-Avg'ye eşittir.

| Yöntem | Sample-Avg | Δ A (puan) [%95 GA] | Δ kNN (puan) [%95 GA] |
|---|---:|---:|---:|
| kNN · baş+son | 31.28% | -18.74 [-21.58, -15.86] | +0.00 [+0.00, +0.00] |
| Karışım · kNN + kategori | 32.45% | -17.57 [-20.22, -14.82] | +1.17 [-0.38, +2.75] |
| Karışım · kNN + kategori × zorluk | 38.42% | -11.60 [-13.65, -9.48] | +7.14 [+4.80, +9.51] |
| A · baş, kategori | 50.02% | +0.00 [+0.00, +0.00] | +18.74 [+15.86, +21.58] |
| B · baş, kategori × zorluk | 50.02% | +0.00 [+0.00, +0.00] | +18.74 [+15.86, +21.58] |
| C · baş+son, kategori | 37.03% | -12.99 [-15.04, -10.87] | +5.75 [+3.00, +8.50] |
| D · baş+son, kategori × zorluk | 37.03% | -12.99 [-15.04, -10.87] | +5.75 [+3.00, +8.50] |
| Best Single (eğitim) | 67.68% | +17.66 [+15.20, +19.94] | +36.40 [+33.18, +39.53] |

### Kategori ortalamasına verilen ağırlık

| Görünüm | Seçilen | category_only | 300 | 100 | 30 | 0 |
|---|---:|---:|---:|---:|---:|---:|
| Baş (423) | category_only | 69.221% | 69.017% | 69.212% | 69.116% | 69.100% |
| Baş+son (211+212) | category_only | 69.455% | 69.445% | 69.423% | 69.423% | 69.403% |

### Seçilen kNN ağırlıkları

| Karışım | w | Doğrulama |
|---|---:|---:|
| Karışım · kNN + kategori | 0.75 | 1: 69.653% · 0.75: 70.331% · 0.5: 70.177% · 0.25: 70.324% · 0: 69.455% |
| Karışım · kNN + kategori × zorluk | 0.25 | 1: 69.653% · 0.75: 70.267% · 0.5: 70.254% · 0.25: 70.363% · 0: 69.423% |

### Karşılaştırmalar

| Kıyas | Δ Sample-Avg (puan) [%95 GA] |
|---|---:|
| Karışım · kNN + kategori × zorluk − Karışım · kNN + kategori | +5.97 [+3.92, +7.90] |
| Karışım · kNN + kategori − kNN · baş+son | +1.17 [-0.38, +2.75] |
| Karışım · kNN + kategori × zorluk − kNN · baş+son | +7.14 [+4.80, +9.51] |
| Karışım · kNN + kategori − A · baş, kategori | -17.57 [-20.22, -14.82] |
| Karışım · kNN + kategori × zorluk − A · baş, kategori | -11.60 [-13.65, -9.48] |
| kNN · baş+son − A · baş, kategori | -18.74 [-21.58, -15.86] |
| B · baş, kategori × zorluk − A · baş, kategori | +0.00 [+0.00, +0.00] |
| D · baş+son, kategori × zorluk − A · baş, kategori | -12.99 [-15.04, -10.87] |
| D · baş+son, kategori × zorluk − C · baş+son, kategori | +0.00 [+0.00, +0.00] |
| C · baş+son, kategori − A · baş, kategori | -12.99 [-15.04, -10.87] |

Bootstrap: 2000 örneklem, tohum 0.
