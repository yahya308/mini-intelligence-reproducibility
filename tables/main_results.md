# Main results on the five official splits

Accuracy in %, mean and population SD over the five official splits (seeds 42, 999, 2024, 2025, 3407). Recomputed from per-query records by `src/mirepro/tables.py`. Published values are unpaired.

| Group | Router | Dataset-Avg | SD | Sample-Avg | SD | Gain@B (%) | Gap@O (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Reference points | Random (expected value) | 48.22 |  | 49.10 | 0.49 | -27.75 | 47.71 |
| Reference points | Best Single (Qwen3-8B) | 68.01 | 1.08 | 66.72 | 0.87 | 0.00 | 26.12 |
| Published reference scores (Li et al., unpaired) | RouterDC (peak on test set) | 61.33 |  |  |  |  |  |
| Published reference scores (Li et al., unpaired) | GraphRouter (peak on test set) | 70.29 |  |  |  |  |  |
| Published reference scores (Li et al., unpaired) | EmbedLLM (peak on test set) | 71.24 |  |  |  |  |  |
| Published reference scores (Li et al., unpaired) | MODEL-SAT (peak on test set) | 71.88 |  |  |  |  |  |
| Published reference scores (Li et al., unpaired) | Avengers | 71.94 |  |  |  |  |  |
| E08 fair arm and controls | Avengers | 71.74 | 1.69 | 70.35 | 1.08 | 6.32 | 22.19 |
| E08 fair arm and controls | EmbedLLM | 71.85 | 0.61 | 70.69 | 0.47 | 6.49 | 22.05 |
| E08 fair arm and controls | GraphRouter (receives task description) | 69.70 | 0.95 | 67.95 | 0.85 | 2.78 | 24.38 |
| E08 fair arm and controls | gte-kNN (control) | 71.82 | 0.86 | 70.67 | 0.81 | 6.54 | 22.06 |
| E08 fair arm and controls | gte + success head (control) | 70.83 | 0.92 | 69.32 | 0.68 | 4.80 | 23.22 |
| Our routers | TF-IDF kNN, k=32 (E05) | 70.57 | 0.99 | 69.31 | 0.51 | 4.44 | 23.44 |
| Our routers | Frozen encoder (E06-A, laptop GPU) | 71.27 | 0.88 | 70.08 | 0.91 | 5.67 | 22.69 |
| Our routers | LoRA r=8 (E06-B, laptop GPU) | 71.35 | 1.11 | 70.10 | 0.92 | 5.59 | 22.60 |
| Our routers | Frozen, 423 tokens (F423) | 71.29 | 1.09 | 70.02 | 0.98 | 5.58 | 22.68 |
| Our routers | Frozen, full input (Ffull) | 71.24 | 1.06 | 69.80 | 0.71 | 5.42 | 22.76 |
| Our routers | Fine-tuned, full (Dfull) | 71.38 | 0.51 | 69.92 | 0.45 | 5.51 | 22.65 |
| Our routers | Fine-tuned, 423 (E07-A) | 72.40 | 1.06 | 70.78 | 0.58 | 7.27 | 21.50 |
| Our routers | kNN blend (E07-B) | 71.78 | 1.44 | 70.74 | 0.95 | 6.41 | 22.15 |
| Oracle references | Dataset Oracle (LLMRouterBench definition) | 73.10 |  |  |  | 8.30 | 20.71 |
| Oracle references | Oracle (per query) | 91.64 | 0.85 | 90.17 | 0.50 | 40.25 | 0.00 |
