# Data

The benchmark is downloaded, not stored here. After `python scripts/data/prepare_benchmark.py --download`:

```text
data/
├── llmrouterbench/bench/<dataset>/<split>/<model>/*.json   ← extracted from bench-release.tar.gz (6.6 GB; Git-ignored)
├── downloads/                                               ← temporary archive (deleted unless --keep-archive)
└── manifests/
    └── llmrouterbench_files_used.csv                        ← SHA-256 of the 320 files the experiments read
```

| Item | Value |
|---|---|
| Source | https://huggingface.co/datasets/NPULH/LLMRouterBench (MIT) |
| Revision | `b95870f9e60c589e82f7972c91ffa8de9ca89f85` |
| Archive | `bench-release.tar.gz`, 1,283,503,080 bytes, SHA-256 `b79f8cde1a6f029c2efa663a3a3b6f7748defb22341fe59f328cebef6648c8f1` |
| Datasets read | aime, bbh, emorynlp, finqa, gpqa, humaneval, kandk, korbench, livecodebench, math500, mathbench, mbpp, medqa, meld, mmlupro, arcc |
| Candidates read | the 20 models listed in `thesis/config/llmrouterbench_performance.yaml` |
| Loader | `external/LLMRouterBench/baselines/data_loader.py` (submodule commit `c77cb05`), configured by `thesis/config/llmrouterbench_performance.yaml` |

The manifest contains file names, sizes and hashes only. Derived, prompt-free records produced by the study are under
`thesis/experiments/*/artifacts/`; see [`../docs/DATA_AVAILABILITY.md`](../docs/DATA_AVAILABILITY.md).
