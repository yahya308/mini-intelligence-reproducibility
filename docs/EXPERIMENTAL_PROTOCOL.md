# Experimental protocol

English summary of the protocol as it was executed. The binding texts are the original (Turkish) protocol documents
committed before the corresponding evaluations; they are reproduced in [`preregistration/`](../preregistration/)
with commit hashes and timestamps. Where this summary and the original texts differ, the original texts apply.

## 1. Benchmark, candidates and data

- **Benchmark**: LLMRouterBench, performance-oriented setting. Code: `external/LLMRouterBench` (Git submodule, commit
  `c77cb0506949d8f959e97967d2fefca0e8ff1b05`). Data: Hugging Face `NPULH/LLMRouterBench` revision `b95870f9`,
  `bench-release.tar.gz`, SHA-256 `b79f8cde…c8f1` (MIT). Loader configuration:
  [`thesis/config/llmrouterbench_performance.yaml`](../thesis/config/llmrouterbench_performance.yaml).
- **15 datasets** (five categories): mathematics (AIME, MATH-500, MathBench), code (MBPP, HumanEval, LiveCodeBench),
  logic (KOR-Bench, Knights and Knaves, BBH), knowledge (MMLU-Pro, GPQA, FinQA, MedQA), dialogue emotion (EmoryNLP,
  MELD). **11,481 query records**, **11,467 distinct prompts** when deduplicated within each dataset (the benchmark
  paper reports 11,480 records; MMLU-Pro has 1,001 records for 1,000 prompts in this copy).
- **20 candidates** (head-output order = Python sorted order): DeepHermes-3-Llama-3-8B-Preview,
  DeepSeek-R1-0528-Qwen3-8B, DeepSeek-R1-Distill-Qwen-7B, Fin-R1, GLM-Z1-9B-0414, Intern-S1-mini,
  Llama-3.1-8B-Instruct, Llama-3.1-8B-UltraMedical, Llama-3.1-Nemotron-Nano-8B-v1, MiMo-7B-RL-0530, MiniCPM4.1-8B,
  NVIDIA-Nemotron-Nano-9B-v2, OpenThinker3-7B, Qwen2.5-Coder-7B-Instruct, Qwen3-8B, cogito-v1-preview-llama-8B,
  gemma-2-9b-it, glm-4-9b-chat, granite-3.3-8b-instruct, internlm3-8b-instruct.
- **Outcome** y_m(x) ∈ {0, 1}: the benchmark's cached correctness (accuracy, or pass@1 for code). A query is kept
  only if all 20 candidates have a record for it; a record without a numeric score counts as 0
  ([`thesis/shared/benchmark.py`](../thesis/shared/benchmark.py)).
- **Transfer dataset outside the pool**: ARC-Challenge (`arcc`, 1,172 records with outcomes of all 20 candidates),
  chosen after confirming that the outcome files exist, without looking at them.

## 2. Splits and partitions

- **Official splits**: `split_by_dataset_then_prompt` of the benchmark code, 70% of each dataset's distinct prompts
  to training and 30% to test, seeds **42, 999, 2024, 2025, 3407** (3,448–3,450 test records per split).
- **Inner partition (E06 onwards)**: each split's training part is divided by prompt into ~85% fitting and ~15%
  validation with the split's seed (seed 42: 6,825 fitting and 1,206 validation records).
- **LiveCodeBench transfer**: all 1,055 LiveCodeBench records form the test set; fitting/validation use the other 14
  datasets (inner seed 42).
- **ARC-Challenge transfer**: fitting/validation on all 15 datasets; test on the 1,172 ARC-Challenge records.
- The split, partition and input view of every run are hashed in its run record (`fit_index_sha256`,
  `valid_index_sha256`, `test_index_sha256`, `view_sha256`); `scripts/data/verify_benchmark.py` rebuilds them.

## 3. Routers

| ID | Input | Model | Selection |
|---|---|---|---|
| E01 | query + 20 names as options A–T | Laya option scoring (zero-shot) | — |
| E02a / E02b | query; task type → profile table / per-model yes-no | Laya | — |
| E03 | Laya task-type probabilities | category table learned on training split, soft weighting, Best-Single fallback | 5-fold CV inside training |
| E04 | top-1/3/5 categories | category table | — |
| E05 A–D | first 423 tokens or first 211 + last 212 | category (× difficulty) table | shrinkage by 5-fold CV in training |
| E05 kNN | first 423 tokens, TF-IDF (1–2 grams, min_df 2, sublinear tf) | k = 32 cosine neighbours, similarity-weighted correctness | fixed |
| E06-A / E06-B | 423-token head+tail view | frozen Laya encoder + success head / + rank-8 LoRA on the last MLP output projection | epoch by validation BCE |
| E07 F423, Ffull, D423, Dfull | 423-token view or full input | frozen or fully fine-tuned encoder + success head | epoch by validation BCE; encoder lr on seed-42 validation |
| **E07-A** | = D423 | | release-candidate rule: lowest five-split mean validation BCE |
| E07-B | E07-A + TF-IDF kNN | p = w·p_A + (1−w)·p_kNN | w on inner validation |
| E08 fair arm | gte-Qwen2-7B-instruct embedding (+ task description for GraphRouter) | Avengers, EmbedLLM, GraphRouter, gte-kNN, gte + head | inner validation only, grids searched on seed 42 |
| E08 replication | same embeddings | benchmark code and settings | as published (test-set peak for EmbedLLM and GraphRouter) |

Routing rule of the success-head routers: argmax of the 20 predicted probabilities ("raw"). Secondary rule ("gate"):
the fitting partition's best single model unless the predicted margin over it reaches a threshold chosen on inner
validation from {0, 0.01, 0.025, 0.05, 0.10, 0.20, ∞}.

## 4. Evaluation

- **Sample-Avg** (accuracy over test records) and **Dataset-Avg** (mean of 15 per-dataset accuracies), mean and
  population SD over the five splits; **Gain@B**, **Gap@O** with the benchmark's formulas.
- References: **Random** (expected accuracy of a uniform choice), **Best Single** (highest training-split accuracy;
  Qwen3-8B in every split), **Dataset Oracle** (one model per dataset chosen in hindsight; benchmark definition: best
  five-split mean, 73.10%; chosen within each split, 73.74%), **per-query Oracle** (91.64%).
- **Paired bootstrap** per split (2,000 resamples, seed 0; Dataset-Avg resampled within datasets), 95% percentile
  intervals. **Robust** = interval excludes zero in the same direction in ≥ 3 of 5 splits.
- **Primary metrics**: Sample-Avg for E05, E06, E07, E07-B; Dataset-Avg for E08.
- **Preregistered contrasts**: E05 D−A; E06 B−A; E07 C1 (D423−F423), C2 (Ffull−F423), C3 (Dfull−D423), C4 (Dfull−E06-B),
  C5 (Dfull−F423); E07-B − E07-A; secondary S1 (E07-A − E06-B), S2 (E07-A − TF-IDF kNN), S3 (E07-A − Best Single);
  E08: E07-A − each fair-arm router and control; replication verdict (|Δ| ≤ 1.0 reproduced, ≤ 2.0 partly).
- **Post-hoc analyses** (labelled, not preregistered): E07 `posthoc_analysis.py` (input-identical subset of C3, F423 vs
  E06-A hardware comparison, per-dataset breakdown, route mix on transfer), E01 aggregation populations, E03
  dataset-label reference router, calibration summaries.

## 5. Deviations and amendments

Listed with their records in [`preregistration/deviations/DEVIATIONS.md`](../preregistration/deviations/DEVIATIONS.md)
and [`preregistration/README.md`](../preregistration/README.md).

## 6. Hardware

E01–E06: NVIDIA RTX 4070 Laptop GPU (8 GB). E07: Modal cloud, NVIDIA L40S (48 GB), bf16 autocast with fp32 master
weights, one GPU per stage (3.64 summed GPU-hours; 9.08 USD including set-up). E08: CPU for Avengers and controls;
Modal NVIDIA L4 for EmbedLLM and GraphRouter; gte embeddings computed once on Modal GPUs (18.08 USD in total).
