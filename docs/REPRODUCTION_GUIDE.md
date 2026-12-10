# Reproduction guide

Three independent levels. Passing one level does not imply that another level has been verified; the status of each
level, as tested by the authors for this release, is stated at the end of each section and in
[`REPRODUCIBILITY_AUDIT.md`](REPRODUCIBILITY_AUDIT.md).

All commands are run from the repository root. On Windows use `python` from an activated virtual environment;
the commands are identical. Scripts that run the original experiment code must be started with `python -X utf8`
(the original code refuses to run without UTF-8 mode).

---

## Level 1 — Results verification (CPU, no download, no model)

```bash
python -m venv .venv && source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python scripts/reproduce_level1.py                         # all of the following in one command
```

| Step | Command | Output | Expected |
|---|---|---|---|
| verify | `python scripts/verify_results.py` | `results/verification/verification_report.md` | integrity 3 pass; consistency 29 pass; manuscript 179 pass, 0 fail, 4 skipped |
| statistics | `python scripts/run_statistics.py` | `results/contrasts/` | 837 stored intervals "match"; contrast table as in the manuscript |
| tables | `python scripts/generate_tables.py` | `tables/` | identical to the committed files |
| figures | `python scripts/generate_figures.py` | `figures/` | plotted values in `figures/*_data.csv` identical to the committed files |
| results | `python scripts/export_results.py` | `results/aggregate/`, `results/per_split/`, `results/per_dataset/`, `results/transfer/` | identical to the committed files |
| tests | `python -m pytest -q` | — | all pass (one test is skipped unless the Level 3 environment is installed) |

What is recomputed and from which files:

- **Per-query records** (no prompt text): `thesis/experiments/07_deep_finetune_long_context/artifacts/routes.csv.gz`,
  `comparison_scores.csv.gz`, `e07b_routes.csv.gz`, `probs_<arm>.npz`; `thesis/experiments/08_baseline_routers/artifacts/routes_e08.csv.gz`;
  `thesis/experiments/06_model_success_prediction/artifacts/e06_routes.csv.gz`, `e06_probabilities.npz`;
  E05 `test_routes.csv.gz`, `knn_scores.csv.gz`, `hybrid_scores.csv.gz`; E03 `per_query_scores.csv`;
  the 20 candidates' outcome matrix in `thesis/experiments/01_strict_zero_shot/artifacts/per_query.csv.gz`.
- **Run records**: `thesis/experiments/07_deep_finetune_long_context/results/runs/<arm>/<run>.json` (parameters,
  thresholds, configuration), `run_info_<stage>.json` (timing).
- **Stored summaries** are used as the comparison target, and as a source only where the per-query inputs are not
  published (the baselines' internal prompt-level replication metric; E03 analysis routers; E01 truncation counts).
  Each manuscript number is labelled with its evidence class in the verification report.

Manuscript reference values: [`configs/paper_reference_values.yaml`](../configs/paper_reference_values.yaml)
(exported from the manuscript's LaTeX source of 2026-12-10; if the manuscript changes, re-export it, never edit it by
hand to make a check pass).

Online Resource 2 can be compared cell by cell:
`python scripts/analysis/compare_online_resource_2.py --zip path/to/ESM_2.zip`.

**Status (authors, 2026-12-10, Windows 11, Python 3.12):** all steps pass; also run by GitHub Actions on Ubuntu.

---

## Level 2 — Inference with the released checkpoint

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu     # or the CUDA build for your GPU
pip install -r requirements.txt -r requirements-inference.txt
python scripts/inference/route_queries.py "What is the derivative of x^3 sin x?" --top 5
```

The first call downloads 1.6 GB from `Yahya308/Mini-Intelligence` at revision
`89aab85dd0a906c2c42399237786451fffc2afdb`; the package checks every file's SHA-256. Use `--model-dir PATH` for a
local copy. The router is the **E07-A model of the ARC-Challenge transfer run**; its routes for other queries are
those of that model, not of the official-split models reported in the main table.

### Reproducing the recorded ARC-Challenge routing

Needs the benchmark (Level 3, steps 1–3 below) because the test prompts are not redistributed.

```bash
python -X utf8 scripts/inference/reproduce_arc_transfer.py --device cpu     # or --device cuda
```

The script rebuilds the study's input file (checked against its SHA-256), runs the released router in fp32 on the
1,172 ARC-Challenge test prompts in the recorded order, compares the 20 probabilities and the routes with
`thesis/experiments/07_deep_finetune_long_context/artifacts/probs_D423.npz`, and recomputes accuracy from the
recorded outcomes. Output: `outputs/level2_arc_transfer.json` (no prompt text).

Expected: accuracy 94.03% (1,102/1,172) and ≥ 99% identical routes. The recorded run used bf16 autocast on an
NVIDIA L40S; an fp32 run of the exported weights differs slightly, so near-tied queries can switch.

**Status (authors):** passed on GPU (fp32, 2026-12-10): accuracy 94.03%, 1,168/1,172 routes identical, max |Δp|
0.042; the 4 switched routes had recorded top-two gaps of 2e-5 to 6e-4. Passed on a laptop CPU as well (fp32,
259 s, identical result).

---

## Level 3 — Full experimental reproduction

### 1. Benchmark code (Git submodule)

```bash
GIT_LFS_SKIP_SMUDGE=1 git submodule update --init external/LLMRouterBench
```

Commit `c77cb05` of https://github.com/ynulihao/LLMRouterBench. `GIT_LFS_SKIP_SMUDGE=1` skips the repository's
Git-LFS data files, which the experiments do not read. The MIT license file was added upstream after this commit
(commit `811df08`); see [`THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md).

### 2. Benchmark data

```bash
python scripts/data/prepare_benchmark.py --download          # or: --archive path/to/bench-release.tar.gz
```

Downloads `bench-release.tar.gz` (1,283,503,080 bytes) from Hugging Face `NPULH/LLMRouterBench` at revision
`b95870f9e60c589e82f7972c91ffa8de9ca89f85`, refuses any file whose SHA-256 is not
`b79f8cde1a6f029c2efa663a3a3b6f7748defb22341fe59f328cebef6648c8f1`, extracts it to `data/llmrouterbench/bench/`
(6.6 GB) and checks the 320 files the experiments read against
[`data/manifests/llmrouterbench_files_used.csv`](../data/manifests/llmrouterbench_files_used.csv).

### 3. Original file names and environment

```bash
python scripts/setup/restore_compressed.py                   # 10 large text artifacts stored as .gz here
pip install torch==2.14.0 --index-url https://download.pytorch.org/whl/cu130   # match your driver
pip install -r requirements-training.txt
python scripts/setup/check_environment.py
```

E01–E05 were run with the earlier Laya package 0.3.20 ([`thesis/environment/requirements-lock.txt`](../thesis/environment/requirements-lock.txt));
E06–E07 with Laya 0.4.37 (GitHub `d1282e79`, model revision `e333cb7`, whose model files are byte-identical to the
earlier revision); E08 with its own environment ([`thesis/experiments/08_baseline_routers/results/env_e08_pip_freeze.txt`](../thesis/experiments/08_baseline_routers/results/env_e08_pip_freeze.txt);
adds `torch-geometric`). Keeping them in separate virtual environments avoids version conflicts.

### 4. Rebuild and check the study's inputs

```bash
python -X utf8 scripts/data/verify_benchmark.py
```

Runs the original exporter (`thesis/experiments/07_deep_finetune_long_context/export_inputs.py`), which loads the
benchmark with the benchmark's loader, applies the official splits, E06's inner partitions and the transfer
partitions, and checks them against E06's recorded hashes. The exported JSON must have SHA-256
`724f578edb64b3b9d61447b287595ba7584b4b916ea8dd624b867c6c1e7f34e0`. The script then reproduces the four manuscript
numbers that need the prompts (622 / 116 LiveCodeBench rows in the seed-42 fitting / validation partitions; 343–390
seed-42 validation rows in the other test sets), the record and distinct-prompt counts, and checks the published
outcome matrix. **Status (authors, 2026-12-10): passed; the rebuilt file was byte-identical (also its xz file).**

### 5. Run the experiments

```bash
python scripts/training/run_experiment.py --list                   # all steps of E01-E08
python scripts/training/run_experiment.py e07 deep423 --dry-run     # pre-flight checks only
python scripts/training/run_experiment.py e07 deep423               # runs the original command
```

Each step runs the authors' original script with the original arguments (from `configs/experiments/*.yaml`). The
original pipelines write their outputs into `thesis/experiments/<experiment>/results|artifacts|logs` and **refuse to
run on a Git tree with tracked changes**; after a run, `git diff --stat thesis/` shows exactly which records changed.

| Experiment | Steps (in order) | Hardware used originally |
|---|---|---|
| E01–E04 | `e01-run`, `e01-analysis`, `e02-run`, `e02-evaluate`, `e03-run`, `e03-evaluate`, `e04-evaluate` | 8 GB laptop GPU |
| E05 | `run`, `knn`, `evaluate`, `evaluate-secondary` (LiveCodeBench hold-out), `posthoc` | 8 GB laptop GPU |
| E06 | `extract`, `train` (7 runs incl. transfer), `compare-e05-arc`, `evaluate`, `posthoc` | 8 GB laptop GPU |
| E07 | `inputs`, `frozen`, `lr`, `deep423`, `deepfull`, `eval`, `posthoc` | NVIDIA L40S 48 GB (cloud) |
| E07-B | `blend` (needs E07's per-run validation probabilities in `.cache/runs/`) | CPU |
| E08 | `texts`, `costs`, embeddings (cloud script), `embed-import`, `replicate-*`, `fair-*`, `controls`, `eval` | CPU + NVIDIA L4 (cloud) |

Transfer experiments are part of these steps: every success-head experiment trains seven runs (five official splits,
`livecodebench`, `arcc`) and the evaluation steps report both transfer sets.

Cloud runs (E07 deep arms; E08 embeddings, EmbedLLM, GraphRouter) used Modal; the launchers are included
(`thesis/experiments/07_deep_finetune_long_context/cloud/`, `thesis/experiments/08_baseline_routers/modal_launch.py`)
together with the original instructions (`CLOUD.md`, E08 README). They need your own Modal account and incur cost;
the wrapper never starts them.

**What to expect.** The E07 deep arms ran with deterministic algorithms but bf16 autocast on one GPU type; another GPU
type or precision can change near-tied routes (in the post-hoc comparison of F423 on L40S with E06-A on the laptop
GPU, 18.1% of raw routes differed while the mean Sample-Avg changed by −0.06 points, not robustly). Re-runs should
therefore be compared at the level of aggregate metrics and paired intervals, not route by route.

**Status (authors):** the E07 evaluation step (`e07 eval`, CPU) was re-run from a fresh clone and regenerated every
value of `results/summary.json` and `results/tables.md` exactly (details in
[`REPRODUCIBILITY_AUDIT.md`](REPRODUCIBILITY_AUDIT.md), §4b). **No training step was re-executed for this release**
(no new GPU experiments, no cloud spending).
The training code is the code that produced the published records (commit hashes in each run record). The
pre-flight checks of every step were executed.

### 6. Verify your re-run

After re-running an evaluation step, `python scripts/verify_results.py` recomputes every manuscript number from the
new records and reports differences; `git diff thesis/` shows the changed records.

---

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `UTF-8 modu kapali` / "Run with UTF-8 mode" | start Python with `-X utf8` (the original code requires it) |
| `FileNotFoundError: ...e03_laya_types.csv` | run `python scripts/setup/restore_compressed.py` |
| `Refusing to run stage ...: the Git tree has tracked changes` | commit or stash your edits; the provenance rule is intentional |
| submodule checkout fails with a Git-LFS error | use `GIT_LFS_SKIP_SMUDGE=1` |
| bf16 rejected on an older GPU | the deep arms use bf16 only on GPUs with compute capability ≥ 8.0; `--amp fp16` exists but is not the recorded setting |
