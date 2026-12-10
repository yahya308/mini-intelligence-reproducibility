# E07 çalışma günlüğü

Zamanlar UTC+3'tür.

## 19–20 Kasım 2026 · Fizibilite pilotu (keşif amaçlı, commit'lenmedi)

1. Kullanıcı E06'dan sonra iki şey istedi: E06-B'nin tek rank-8 matrisi yerine gerçek, derin bir fine-tuning ve
   423 tokendan uzun girdi. Önce bunların bu donanımda (RTX 4070 Laptop, 8 GB VRAM, 16 GB RAM) mümkün olup
   olmadığı ölçüldü. Betikler repo dışında, `%TEMP%\e07_pilot\` klasöründe, commit'lenmemiş kodla çalıştı
   (19 Kasım 22:20–23:49). Betikler `pilot/`, ölçümler `results/pilot/` klasörüne kopyalandı.
2. Ölçülenler:
   - Uzunluklar: 11.481 bench sorgusunun %34,9'u 423 tokendan uzun; en uzun sorgu 2.600 token; ARC'de en uzun 235.
   - Kodlayıcı: 512 sınırı yok (`agent.model.encoder` doğrudan); 8.200 token çalıştı; flash-attention çekirdeği yok,
     mem-efficient SDPA çalışıyor; tam ve 423 görünümünün CLS kosinüsü en uzun 64 sorguda ortalama 0,966.
   - Bellek ve hız: LoRA r16 (28 katman), fp32 temel, dinamik GC, ≤ 2.048 tokenlık mikro-batch: 423 görünümünde
     31 sorgu/sn eğitim, 66 sorgu/sn değerlendirme; tam görünümde 18 ve 36; en yüksek bellek ≈ 4,8 GiB.
   - Reddedilenler: tam fine-tuning (fp32 ana ağırlık + AdamW) 8 GB'a sığmadı; bf16 saklanan temel ağırlıklar
     CLS'yi E06'nın bütün etkisi kadar değiştirdi; saf bf16 tam fine-tuning güncellemelerin çoğunu kaybetti.
   - Deterministik mod geri yayılımda çalıştı.

## 20 Kasım 2026 · Protokol kararları

3. 2 × 2 tasarım belirlendi: {dondurulmuş, derin} × {423, tam görünüm}; kollar F423, Ffull, D423, Dfull. F423,
   E06-A'nın yeniden çalıştırılmasıdır ve bit düzeyinde aynı olması beklenir. Derin kol: 28 katmanda rank 16 LoRA;
   lr, seed 42'nin iç doğrulamasında üç değer arasından seçilir (aşama 0, test satırlarına dokunmadan).
   Önceden belirlenen kıyaslar C1–C5, "en az 3/5 bölmede aynı yönde" karar kuralı ve yayın adayı kuralı
   README'de.
4. Kapsam eklendi (koordinatör, aynı gün): kullanıcı tam fine-tuning'i de (bulut GPU'sunda) denemek istiyor. LoRA
   tarifi değişmeden kod iki varyantı destekleyecek (`--deep lora|full`), `--amp bf16|fp16` seçeneği, bir 2 × 2'de
   GPU ve hassasiyet karışımının reddi, `data/` olmadan çalışmak için girdi dosyası (`export_inputs.py`),
   `requirements-cloud.txt`, `CLOUD.md`. Donanım ve derin kol kararı README'de açık bir kutu olarak bırakıldı.

## 20 Kasım 2026 · Uygulama

5. `main` (`1645ded`) üzerinden `experiment/e07-deep-finetune-long-context` dalı açıldı.
6. E06 modülleri değiştirilmeden içe aktarıldı (`data`, `encoder`, `model`, `train`, `evaluate`, `provenance`).
   İki ad sorunu bulundu ve çözüldü:
   - `external/LLMRouterBench` içinde `evaluation` adlı bir paket var ve `sys.path`'te E07'den önce geliyor;
     değerlendirme modülü bu yüzden `scoring.py` adını aldı.
   - E06 `extract.py` içe aktarılınca E05 klasörünü `sys.path`'in başına koyuyor; sonraki `import evaluate`
     E05'in dosyasını yüklerdi. `FP32MLP` sınıfı bu yüzden `frozen_arms.py`'ye aynen kopyalandı.
7. Aynılık ön kontrolü (geçici betik, repo dışında): E06'nın kendi kodu, E06'nın çıkarım batch'lerinden yedisinde
   (en kısa, orta ve en uzun) E06'nın önbelleğiyle bit düzeyinde aynı özellikleri verdi; hem düz modda hem
   `CUBLAS_WORKSPACE_CONFIG=:4096:8` + deterministik modda. Bu yüzden `frozen` aşaması çıkarımı ve başlık
   eğitimini deterministik ayarlarla tek süreçte yapar.
8. Laya'nın `model.safetensors` dosyasındaki tensörlerin fp16 olduğu görüldü (laya.load fp32'ye çevirir). Tam
   fine-tuning'de her çalıştırma ağırlıkları bu dosyadan aynı biçimde geri yükler; GPU testi bunun bit düzeyinde
   laya.load'un verdiği ağırlıklarla aynı olduğunu denetler.
9. Testler yazıldı ve geliştirme sırasında çalıştırıldı (hepsi geçti): GPU'da gerçek kodlayıcıyla B = 0 aynılığı,
   checkpoint gidiş-dönüşü, ağırlık geri yükleme, GC açık/kapalı ve mikro-batch birikimi; CPU'da batch'leme,
   erken durdurma, görünümler (12.653 kaydın token özeti E06'yla aynı), aşama 0'ın test satırı izolasyonu,
   değerlendirme yardımcıları, girdi dosyası ve E06 çıktılarıyla değerlendirme bütünleşmesi (E06'nın yayımlanan
   ortalamaları tam olarak çıktı). E06'nın kendi 5 + 5 testi de yeniden geçti.
10. Geliştirme duman testleri (repo dışında, commit'lenmemiş kodla; resmî loglar commit'ten sonra alınacak):
    - LoRA, bf16: dört kol, küçük aşama 0 ve değerlendirme 73 sn'de bitti. E06'nın dört çıkarım batch'i E07
      koduyla bit düzeyinde aynı çıktı. Seçilen lr'nin aşama 0 çalıştırması D423-42 olarak yeniden kullanıldı
      (doğrulama logit farkı 0).
    - Tam fine-tuning, bf16, kısa sorgular (≤ 256 token), 512 tokenlık mikro-batch, GC hep açık: 6,76 GiB bellek
      sınırıyla ilk AdamW adımında bellek hatası (PyTorch'un ayırdığı 6,14 GiB). Sınır kaldırılınca
      (`--vram-cap none`) tamamlandı: en yüksek ayrılan bellek 6,66 GiB; yeniden eğitilen D423-42 aşama 0'ın
      doğrulama BCE'sini tam olarak tekrarladı (deterministik).
    - LoRA, fp16 (GradScaler): tamamlandı, atlanan adım yok.
