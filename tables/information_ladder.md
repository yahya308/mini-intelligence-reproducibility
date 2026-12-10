# Staged experiment E01-E07 (five official splits)

Mean and population SD (%); recomputed from each stage's per-query records.

| Stage | Sample-Avg | SD | Dataset-Avg | SD | Per-query source |
|---|---:|---:|---:|---:|---:|
| E01 | 47.76 | 0.32 | 44.70 | 0.29 | thesis/experiments/03_benchmark_informed/artifacts/per_query_scores.csv :: e01_strict_zero_shot |
| E02a | 56.81 | 0.40 | 58.08 | 0.69 | thesis/experiments/03_benchmark_informed/artifacts/per_query_scores.csv :: e02a_recorded |
| E03 | 67.40 | 0.73 | 68.51 | 0.88 | thesis/experiments/03_benchmark_informed/artifacts/per_query_scores.csv :: e03_123_soft_gated |
| E05-D | 68.25 | 0.81 | 69.24 | 1.01 | thesis/experiments/05_difficulty_routing/artifacts/test_routes.csv.gz :: D (mean of 3 option orders) |
| kNN | 69.31 | 0.51 | 70.57 | 0.99 | E07 comparison_scores :: knn_prefix (E05 TF-IDF kNN, head view) |
| E06-A | 70.08 | 0.91 | 71.27 | 0.88 | thesis/experiments/06_model_success_prediction/artifacts/e06_routes.csv.gz :: A_raw |
| E07-A | 70.78 | 0.58 | 72.40 | 1.06 | thesis/experiments/07_deep_finetune_long_context/artifacts/comparison_scores.csv.gz :: D423_raw |
