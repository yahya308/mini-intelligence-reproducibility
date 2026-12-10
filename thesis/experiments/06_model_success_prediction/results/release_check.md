# E06 — Yayımlanan Mini Intelligence v1.0.0 paketinin doğrulanması

Paket `https://github.com/yahya308/Mini-Intelligence.git` deposunun temiz bir klonundan, kurulmadan (`PYTHONPATH` ile) yüklendi: `v1.0.0`, commit `33f02fed4abd8230202f135c534d6ea498f25677`, değişiklik yok. `adapter.safetensors` SHA-256 `6273d4787e7c3c96ef9f7ae4a736300efe44e7677bede8322f5cf42b389e5e1b`, `router_config.json` SHA-256 `62045364a31c685ad4b0552d67d500c243e16457a8cf38fc4e8f41dd958b6156`. Paket yükleme sırasında Laya sürümünü ve iki sağlama toplamını kendisi de denetler.

Referans, deneyin kaydettiği `artifacts/e06_probabilities.npz` dosyasındaki `arcc` bölmesi, B kolu olasılıklarıdır (1172 ARC-Challenge sorgusu, 20 aday). Doğruluk, 20 adayın kayıtlı ikili sonuçlarıyla hesaplandı. Prompt metni hiçbir çıktıya yazılmadı.

## Kimlik kontrolleri

| Kontrol | Sonuç |
|---|---|
| `record_keys_match_extraction` | geçti |
| `headtail_token_ids_match_extraction` | geçti |
| `distinct_inputs_match_extraction` | geçti |
| `truncated_queries_match_extraction` | geçti |
| `extraction_batch_size_matches` | geçti |
| `adapter_sha256_matches_published_value` | geçti |
| `training_checkpoint_sha256_matches` | geçti |
| `released_tensors_equal_checkpoint` | geçti |
| `checkpoint_final_norm_equals_base_encoder` | geçti |
| `candidate_order_matches` | geçti |
| `fallback_rule_matches` | geçti |
| `selected_epoch_matches` | geçti |
| `split_and_arm_match` | geçti |
| `base_model_matches` | geçti |

## Kayıtlı deney olasılıklarıyla karşılaştırma

a: CUDA, `extract.py` batch düzeni (12.653 kaydın farklı baş+son girdileri uzunluğa göre sıralı, 8'lik batch; yalnızca ARC girdisi içeren batch'ler). d: CUDA, paketin `predict_batch` fonksiyonu yalnızca ARC promptlarıyla (batch 8). b: CUDA, `predict` ile tek tek (batch 1). e: CUDA, her prompt 8 özdeş satırlık tek bir batch'te (batch 8, dolgu yok). c: CPU float32, `predict` ile tek tek, anahtar sırasındaki ilk 1172 prompt.

| Mod | Sorgu | maks. \|Δp\| | ort. \|Δp\| | Ham seçim aynı | Eşikli seçim aynı | Ham doğruluk | Eşikli doğruluk | Referans ham / eşikli (aynı sorgular) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| a | 1172 | 3.6e-07 | 4.5e-08 | 1172/1172 | 1172/1172 | 93.69% | 93.52% | 93.69% / 93.52% |
| d | 1172 | 0.031 | 0.00012 | 1172/1172 | 1171/1172 | 93.69% | 93.60% | 93.69% / 93.52% |
| b | 1172 | 0.075 | 0.0049 | 1138/1172 | 1127/1172 | 93.69% | 93.69% | 93.69% / 93.52% |
| e | 1172 | 0.031 | 0.00017 | 1172/1172 | 1171/1172 | 93.69% | 93.52% | 93.69% / 93.52% |
| c | 1172 | 0.1 | 0.0047 | 1134/1172 | 1126/1172 | 93.77% | 93.77% | 93.69% / 93.52% |

Referans (kayıtlı olasılıklar): ham 93.69%, eşikli 93.52%, eşik 236 sorguda tetiklendi; en iyi tek model Qwen3-8B 93.77%. Mod a, 251 batch çalıştırdı; 0.0002 toleransıyla referansı yeniden üretti. Aynı süreçteki ikinci çalıştırma (a_repeat) bit düzeyinde aynı çıktı verdi.

## Modlar arası karşılaştırma

| Kıyas | Sorgu | maks. \|Δp\| | ort. \|Δp\| | maks. \|Δp\| > 0.01 olan prompt | Ham seçim aynı | Eşikli seçim aynı |
|---|---:|---:|---:|---:|---:|---:|
| b-a | 1172 | 0.075 | 0.0049 | 560 | 1138/1172 | 1127/1172 |
| d-a | 1172 | 0.031 | 0.00012 | 10 | 1172/1172 | 1171/1172 |
| d-b | 1172 | 0.075 | 0.0049 | 558 | 1138/1172 | 1128/1172 |
| e-b | 1172 | 0.075 | 0.0049 | 556 | 1138/1172 | 1128/1172 |
| e-a | 1172 | 0.031 | 0.00017 | 18 | 1172/1172 | 1171/1172 |
| c-a | 1172 | 0.1 | 0.0047 | 475 | 1134/1172 | 1126/1172 |
| c-b | 1172 | 0.065 | 0.0047 | 486 | 1130/1172 | 1129/1172 |

## README'deki sınırlılık cümleleriyle karşılaştırma

README'deki sayılar, 269 ARC promptluk bir alt kümede elle yapılmış önceki bir kontrolden gelir. Bu betik tüm ARC kümesini kullanır.

| README ifadesi | Bu betik |
|---|---|
| “Batch 1 versus batch 8 changed the raw choice on 4 of 269 ARC-Challenge prompts.” | b ile a arasında 34/1172 ham, 45/1172 eşikli seçim değişti. Dolgusuz batch 8 (e) ile batch 1 (b) arasında 34 ham seçim farklı, maks. \|Δp\| 0.075 |
| “CPU float32 agreed with the GPU reference on 47 of 48 prompts checked.” | c ile referans: ham seçim 1134/1172, eşikli seçim 1126/1172 aynı |
| “Batch size and precision can change the probabilities by up to about 0.05” | b, c, d ve e modlarında referansa göre en büyük \|Δp\| 0.1 |
| “ARC-Challenge: raw 93.69%, gated 93.52%” | a: ham 93.69%, eşikli 93.52% |

Süreler, ortam sürümleri ve uyuşmayan sorguların `record_index` listeleri `release_check.json` dosyasındadır; sorgu başına olasılıklar `artifacts/release_check_probabilities.npz` dosyasındadır.
