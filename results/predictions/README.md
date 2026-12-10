# Per-query predictions

The recorded per-query outputs are kept at their original locations so that the original experiment code can read
them. None contains prompt text. Keys: `dataset_id`, `split` (benchmark split name), `record_index`; `split_id` is the
official split seed (`42`, `999`, `2024`, `2025`, `3407`) or a transfer run (`livecodebench`, `arcc`).

| File | Rows | Content |
|---|---:|---|
| `thesis/experiments/07_deep_finetune_long_context/artifacts/routes.csv.gz` | 19,474 | E07 arms F423, Ffull, D423 (= E07-A), Dfull: raw and fallback routes, 0/1 score, fallback flag; Best Single; content length; input-differs flag |
| `thesis/experiments/07_deep_finetune_long_context/artifacts/comparison_scores.csv.gz` | 19,474 | 0/1 scores of all E07 arms and of the references (Best Single, E05 kNN and hybrid, E06-A/B) |
| `thesis/experiments/07_deep_finetune_long_context/artifacts/probs_<arm>.npz` | 19,474 × 20 | predicted success probabilities of F423, Ffull, D423, Dfull and E07-B (float32) with keys |
| `thesis/experiments/07_deep_finetune_long_context/artifacts/e07b_routes.csv.gz` | 19,474 | E07-B routes and scores, blend weight, kNN variants, Oracle and Dataset Oracle scores |
| `thesis/experiments/08_baseline_routers/artifacts/routes_e08.csv.gz` | 19,474 | E08 fair arm, controls and replication arm (peak/last, noise-free) routes and scores, E07-A, Best Single |
| `thesis/experiments/06_model_success_prediction/artifacts/e06_routes.csv.gz`, `e06_probabilities.npz` | 19,474 | E06-A/B routes, scores, probabilities |
| `thesis/experiments/05_difficulty_routing/artifacts/test_routes.csv.gz`, `knn_scores.csv.gz`, `hybrid_scores.csv.gz`, `transfer_scores.csv.gz` | — | E05 arms (three option orders), kNN and hybrid routers, LiveCodeBench hold-out |
| `thesis/experiments/0[1-4]_*/artifacts/` | — | E01–E04 Laya predictions and routes |
| `thesis/experiments/01_strict_zero_shot/artifacts/per_query.csv.gz` | 11,481 | the 20 candidates' recorded 0/1 outcomes and E01's choice for every benchmark record |
