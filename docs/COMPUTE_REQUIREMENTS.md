# Compute requirements

## As used in the study

| Stage | Hardware | Time / cost (recorded) | Record |
|---|---|---|---|
| E01–E05 | NVIDIA RTX 4070 Laptop GPU (8 GB), Windows 11 | minutes to about an hour per stage | `thesis/experiments/01_strict_zero_shot/results/summary.json` (`benchmark_seconds`), E02–E05 `results/run_info.json` |
| E06 | same laptop GPU | feature extraction and 14 runs within one session | `thesis/experiments/06_model_success_prediction/results/posthoc_summary.json` (`timing`) |
| E07 | Modal cloud, NVIDIA L40S 48 GB, one GPU per stage, bf16 autocast | 3.64 summed stage GPU-hours; 9.08 USD including set-up and smoke tests | `thesis/experiments/07_deep_finetune_long_context/results/run_info_{frozen,lr,deep423,deepfull}.json`; `provenance/cloud_cost_summary.json` |
| E07-B, evaluations, post hoc | CPU | minutes | `run_info_eval.json`, `run_info_e07b.json` |
| E08 embeddings (gte-Qwen2-7B-instruct; 12,676 texts: 12,639 distinct prompts and 37 model/task descriptions) | Modal GPUs | part of 18.08 USD | `thesis/experiments/08_baseline_routers/results/embedding_manifest_primary.json` |
| E08 EmbedLLM, GraphRouter | Modal NVIDIA L4 | part of 18.08 USD (cap 24 USD) | `thesis/experiments/08_baseline_routers/results/modal_benchmark.json`, `logs/` |
| E08 Avengers, controls | laptop CPU | minutes | `thesis/experiments/08_baseline_routers/results/run_info_*_avengers.json` |

Full fine-tuning of the 394.8M-parameter encoder did not fit an 8 GB GPU (pilot,
`thesis/experiments/07_deep_finetune_long_context/results/pilot/`); a GPU with about 40 GB is advisable for the deep
arms with the recorded settings (logical batch 16, inputs up to about 2,600 tokens for the full view, gradient
checkpointing above 2,048 tokens).

## Needed for each reproduction level

| Level | Minimum | Network | Disk | Time (authors' measurement) |
|---|---|---|---|---|
| 1 | any 64-bit CPU, 2 GB RAM, Python ≥ 3.10 | clone only (~25 MB) | ~60 MB | verification ≈ 1 min; full Level 1 script ≈ 2–3 min (laptop CPU) |
| 2 | CPU, 4 GB RAM (GPU optional) | 1.6 GB model download | 2 GB | ARC check: 259 s on a laptop CPU, 12 s on a laptop GPU (fp32) |
| 3 (data) | CPU, 8 GB RAM | 1.28 GB download | ~8 GB | data check ≈ 30 s after extraction |
| 3 (training) | NVIDIA GPU, bf16-capable, ~40 GB VRAM for the deep arms; 8 GB is enough for E01–E06 | Laya and gte models (≈ 1.6 GB and ≈ 30 GB) | ~50 GB | E07 ≈ 3.6 GPU-hours on L40S; E08 ≈ a few GPU-hours on L4 plus the embedding pass |

The Level 1 package has no compiled dependency beyond numpy, pandas and matplotlib and never needs a GPU.
