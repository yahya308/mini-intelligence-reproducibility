# Model availability

Machine-readable version: [`configs/models/released_checkpoints.yaml`](../configs/models/released_checkpoints.yaml).

## Public

| Model | Experiment and run | Location | Revision / checksum | License |
|---|---|---|---|---|
| **Mini Intelligence v2.0.0** | **E07-A (= D423), ARC-Challenge transfer run `arcc`**: fully fine-tuned encoder + success head, fitted and validated on the 15 benchmark datasets | weights: [huggingface.co/Yahya308/Mini-Intelligence](https://huggingface.co/Yahya308/Mini-Intelligence); package: [github.com/yahya308/Mini-Intelligence v2.0.0](https://github.com/yahya308/Mini-Intelligence/releases/tag/v2.0.0) | Hub commit `89aab85dd0a906c2c42399237786451fffc2afdb` (tag `v2.0.0`); `model.safetensors` SHA-256 `7e29152f…5b41e`, `head.safetensors` `cf24e4e6…95155`; package commit `457e610` pins this revision and checks the hashes | Apache-2.0 |
| Mini Intelligence v1.0.0 | E06-B, ARC-Challenge transfer run (LoRA r=8 + head over Laya) | [GitHub release v1.0.0](https://github.com/yahya308/Mini-Intelligence/releases/tag/v1.0.0) | release assets | Apache-2.0 |
| Laya (starting checkpoint) | encoder of all Laya-based routers | [huggingface.co/convaiinnovations/laya](https://huggingface.co/convaiinnovations/laya) | `e333cb7c823cd1787276228260f56d02fbf5180b` (E06–E07, Mini Intelligence); E01–E05 used `7b928d8`, whose model files are byte-identical | Apache-2.0 |
| gte-Qwen2-7B-instruct (frozen baseline backbone) | E08 embeddings | [huggingface.co/Alibaba-NLP/gte-Qwen2-7B-instruct](https://huggingface.co/Alibaba-NLP/gte-Qwen2-7B-instruct/tree/a8d08b36ada9cacfe34c4d6f80957772a025daf2) | `a8d08b36ada9cacfe34c4d6f80957772a025daf2` | Apache-2.0 |

**What the public E07-A checkpoint is and is not.** It is the E07-A model trained for the ARC-Challenge transfer
condition. The five official-split results in the main table come from five *other*, separately fitted E07-A models,
and the LiveCodeBench transfer result from a sixth. Running the public checkpoint on official-split test queries does
not reproduce the main-table routes (its training data include those queries). The Level 2 check therefore uses the
ARC-Challenge test set, for which this checkpoint's recorded routes and probabilities exist:
`scripts/inference/reproduce_arc_transfer.py` (authors' result: 94.03%, 1,168/1,172 identical routes).

## Not public

| Model | Reason | Record |
|---|---|---|
| E07-A, official split 42 | kept by the authors (fp32, 1.58 GB) after a bit-identical re-run; not uploaded | `thesis/experiments/07_deep_finetune_long_context/logs/run_nvidia-l40s_ck42/D423_42_record_with_checkpoint.json` (SHA-256) |
| E07-A, splits 999, 2024, 2025, 3407 and LiveCodeBench | not saved: the preregistered storage rule kept full fine-tuning checkpoints only for the ARC run | test probabilities published (`probs_D423.npz`); run records with training history |
| Dfull, F423, Ffull | Dfull-arcc deleted with the cloud volumes (5 Dec 2026); frozen heads not exported from the cloud | `thesis/experiments/07_deep_finetune_long_context/results/checkpoint_manifest.json` (SHA-256 of all checkpoints) |
| E06-A/E06-B per-split heads and adapters (14 files, 8.5 MB) | committed in the private repository; not published here (pickle format) | SHA-256 in [`provenance/excluded_files.csv`](../provenance/excluded_files.csv); available from the corresponding author on request |
| E08 baseline models; gte embeddings | embeddings are derived from prompt text (~181 MB); baseline models are cheap to retrain given the embeddings | `thesis/experiments/08_baseline_routers/results/embedding_manifest_primary.json` |

Consequences: the main-table results can be verified from their recorded outputs (Level 1) and the training can be
re-run (Level 3), but the official-split models cannot be downloaded. A publication of the split-42 checkpoint would
allow a Level 2 check on an official split; this is listed as a possible follow-up in
[`REPRODUCIBILITY_AUDIT.md`](REPRODUCIBILITY_AUDIT.md).
