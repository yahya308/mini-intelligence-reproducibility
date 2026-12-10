# Accuracy on held-out datasets

LiveCodeBench: the router is refitted and validated on the other 14 datasets; all 1,055 LiveCodeBench records are the test set. ARC-Challenge: fitted and validated on the 15 benchmark datasets; 1,172 test records.

| Router | LiveCodeBench (%) | correct / n | ARC-Challenge (%) | correct / n |
|---|---:|---:|---:|---:|
| Best Single (Qwen3-8B) | 67.68 | 714 / 1055 | 93.77 | 1099 / 1172 |
| TF-IDF kNN (E05) | 39.43 | 416 / 1055 | 93.69 | 1098 / 1172 |
| F423 (frozen, 423) | 38.29 | 404 / 1055 | 93.43 | 1095 / 1172 |
| Ffull (frozen, full) | 31.47 | 332 / 1055 | 93.52 | 1096 / 1172 |
| E07-A (full FT, 423) | 27.87 | 294 / 1055 | 94.03 | 1102 / 1172 |
| Dfull (full FT, full) | 39.91 | 421 / 1055 | 94.20 | 1104 / 1172 |
| Dfull + Best-Single fallback | 60.57 | 639 / 1055 | 93.69 | 1098 / 1172 |
| E07-B (kNN blend) | 33.18 | 350 / 1055 | 94.11 | 1103 / 1172 |
| Avengers, re-run (fair arm) | 22.46 | 237 / 1055 | 93.52 | 1096 / 1172 |
| gte-kNN (control) | 25.02 | 264 / 1055 | 93.43 | 1095 / 1172 |
| gte + success head (control) | 41.90 | 442 / 1055 | 93.69 | 1098 / 1172 |
| EmbedLLM, GraphRouter | not run |  | not run |  |
