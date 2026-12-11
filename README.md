# Compact Query Routing for Language Model Selection — Reproducibility Package

Official reproducibility package for **"Compact Query Routing for Language Model Selection: Controlled Evaluation
and Transfer on LLMRouterBench"** by Yahya Baltacı, Emirhan Akgüneş, Berat Demirbaş and Hikmet Canlı.

This repository lets a reviewer or an independent researcher trace every number reported in the manuscript to the
recorded experiment outputs, re-compute those numbers on a CPU, re-run the released router, and re-run the
experiments themselves where the necessary hardware and data are available. It also documents, without
embellishment, what cannot be reproduced from public material and why.

> **Status of the paper.** The manuscript has been prepared for submission to *Applied Intelligence* (Springer).
> It has not been accepted or published, and it has no DOI. Please cite it as an unpublished manuscript
> (see [Citation](#19-citation)).

---

## Contents

- [V2 exploratory analyses and CPU verification](docs/APPLIED_INTELLIGENCE_V2.md)

1. [Project overview](#1-project-overview)
2. [Associated research paper](#2-associated-research-paper)
3. [Authors and affiliation](#3-authors-and-affiliation)
4. [Scientific contributions](#4-scientific-contributions)
5. [Main experimental results](#5-main-experimental-results)
6. [Model architecture overview](#6-model-architecture-overview)
7. [Repository structure](#7-repository-structure)
8. [Quick start](#8-quick-start)
9. [Results verification without GPU (Level 1)](#9-results-verification-without-gpu-level-1)
10. [Inference reproduction (Level 2)](#10-inference-reproduction-level-2)
11. [Full experimental reproduction (Level 3)](#11-full-experimental-reproduction-level-3)
12. [Dataset availability](#12-dataset-availability)
13. [Model availability](#13-model-availability)
14. [Baseline reproduction](#14-baseline-reproduction)
15. [Statistical methodology](#15-statistical-methodology)
16. [Preregistration](#16-preregistration)
17. [Computational requirements](#17-computational-requirements)
18. [Known limitations](#18-known-limitations)
19. [Citation](#19-citation)
20. [License](#20-license)
21. [Contact](#21-contact)

---

## 1. Project overview

A *router* reads a user query and selects one of several candidate large language models (LLMs) before any answer is
generated. This study evaluates a compact, task-adapted router on the performance-oriented setting of
[LLMRouterBench](https://github.com/ynulihao/LLMRouterBench): 20 open candidate models of about 7–9B parameters,
15 datasets (11,481 query records), five official 70/30 splits (seeds 42, 999, 2024, 2025, 3407). All candidate
answers are cached by the benchmark, so evaluating a router requires no new generation.

The study progressed through staged experiments **E01–E08**:

| Stage | What it tests | Role in the paper |
|---|---|---|
| E01–E04 | Zero-shot and category-table prompting of the Laya option-scoring head | exploratory staged results |
| E05 | Difficulty question, head+tail input view, TF-IDF kNN baseline, LiveCodeBench hold-out | preregistered |
| E06-A / E06-B | Success-prediction head on the frozen Laya encoder / with rank-8 LoRA | preregistered |
| E07 (2×2) | {frozen, fully fine-tuned encoder} × {423-token, full input} | preregistered |
| **E07-A** | Fully fine-tuned ModernBERT-large encoder + 20-output success head, 423-token view (= D423) | **primary router** |
| E07-B | E07-A blended with TF-IDF kNN | preregistered (after E07, before blending) |
| E08 | Re-run of Avengers, EmbedLLM, GraphRouter (replication + matched "fair" arm) and two gte controls | preregistered |

This repository is a **new, separate repository** created in December 2026, after all experiments had finished. The
experiments were run in the authors' private development repository; the files needed for reproduction were copied
from it file by file (no Git history), with local machine paths and cloud-account identifiers masked. Every copied
file is listed with its original Git blob id and SHA-256 in [`provenance/snapshot_manifest.csv`](provenance/snapshot_manifest.csv).

## 2. Associated research paper

*Compact Query Routing for Language Model Selection: Controlled Evaluation and Transfer on LLMRouterBench.*
Manuscript prepared for *Applied Intelligence* (Springer), 2026. Unpublished; no DOI.

Supplementary materials of the manuscript (Online Resource 1: settings, dataset-level results, paired intervals;
Online Resource 2: aggregate CSV data) are distributed with the manuscript. Their consistency with this repository
is checked by [`scripts/analysis/compare_online_resource_2.py`](scripts/analysis/compare_online_resource_2.py)
(499/499 cells agree; see [`docs/REPRODUCIBILITY_AUDIT.md`](docs/REPRODUCIBILITY_AUDIT.md)).

## 3. Authors and affiliation

- **Yahya Baltacı**<sup>1</sup> (corresponding author)
- Emirhan Akgüneş<sup>1</sup>
- Berat Demirbaş<sup>1</sup>
- Hikmet Canlı<sup>2</sup>

<sup>1</sup> Department of Computer Engineering, İstanbul Gedik University, İstanbul, Türkiye.

<sup>2</sup> Department of Software Engineering, Faculty of Engineering, İstanbul Gedik University, İstanbul, Türkiye.

## Exploratory CPU analyses for the revised manuscript

The V2 companion package verifies the text-only TF-IDF and linear SVM classifier with dataset lookup,
dataset-level specialisation, paired equivalence and non-inferiority sensitivity intervals, probability calibration,
both fallback rules and the LiveCodeBench protocol comparison. The new checks use stored predictions, outcomes
and probability arrays, including the validation probabilities. On the five official test splits, the CPU lookup
reaches 71.59% Dataset-Avg and 70.34% Sample-Avg.

Run `python scripts/analysis/applied_intelligence_v2/verify_cached.py` with the pinned CPU dependencies.
The original experiments below describe v1.0.0. The V2 additions are post-hoc and exploratory.
See [instructions](docs/APPLIED_INTELLIGENCE_V2.md), [recorded outputs](results/applied_intelligence_v2/)
and [prompt-free input provenance](data/applied_intelligence_v2/README.md).

## 4. Scientific contributions

1. **Compact and task-adapted routing.** E07-A uses a 394,781,696-parameter ModernBERT-large encoder (taken from the
   Laya checkpoint) with a 135,828-parameter success head (394,917,524 trainable parameters). Its encoder has
   **94.4% fewer parameters** than the 7,069,121,024-parameter frozen gte-Qwen2-7B-instruct embedding backbone used by
   the re-run baselines (a 17.91× ratio), and it reaches the highest observed Dataset-Avg among the matched routers
   and controls. Parameter count describes the size of the encoder only: **latency, memory, energy and throughput
   were not measured** and no advantage in them is claimed.
2. **Controlled evaluation and baseline replication.** Three published routers were re-run with the benchmark's own
   code; their published scores were reproduced within the preregistered tolerance of 1.0 point. All routers were then
   compared on identical fitting, validation and test partitions with validation-only selection and paired bootstrap
   intervals. Staged and matched ablations separate the roles of input truncation, full fine-tuning, single-matrix
   LoRA and nearest-neighbour blending.
3. **Routing reliability under distribution shift.** When LiveCodeBench is held out of fitting and validation, E07-A
   sends all 1,055 queries to one code model and reaches 27.87%, far below the single best model (67.68%); its
   validation-selected fallback never fires. Avengers and the nearest-neighbour control also fall below the single
   best model. ARC-Challenge transfer shows no difference from the single best model.

## 5. Main experimental results

Five official splits; mean ± population standard deviation; accuracy in %. All values below are recomputed from the
recorded per-query outputs by [`scripts/verify_results.py`](scripts/verify_results.py) (see
[`tables/main_results.md`](tables/main_results.md)).

| Router | Dataset-Avg | Sample-Avg |
|---|---:|---:|
| **E07-A** (fine-tuned ModernBERT-large, 423 tokens) | **72.40 ± 1.06** | **70.78 ± 0.58** |
| Best Single (Qwen3-8B) | 68.01 ± 1.08 | 66.72 ± 0.87 |
| *Difference E07-A − Best Single* | *+4.39 (5/5 splits)* | *+4.06 (5/5 splits)* |

Matched comparison (E08 fair arm: same partitions, validation-only selection), Dataset-Avg, preregistered primary
metric of E08:

| Router | Dataset-Avg | E07-A − router (pp) | splits with 95% CI > 0 | preregistered verdict |
|---|---:|---:|:---:|---|
| E07-A | 72.40 | — | — | — |
| EmbedLLM | 71.85 | +0.55 | 0 / 5 | **not robust** (no difference shown) |
| gte-kNN (control) | 71.82 | +0.59 | 1 / 5 | not robust |
| Avengers | 71.74 | +0.66 | 1 / 5 | **not robust** (no difference shown) |
| gte + success head (control) | 70.83 | +1.57 | 2 / 5 | not robust (robust on Sample-Avg, 3/5) |
| GraphRouter | 69.70 | +2.70 | 4 / 5 | robust: E07-A higher |

The numerical advantages of E07-A over **Avengers and EmbedLLM do not meet the preregistered robustness criterion**
(95% paired interval excluding zero in the same direction in at least 3 of the 5 splits); no equivalence test was
performed. The re-run published values (replication arm) were Avengers 72.05 (published 71.94), EmbedLLM 71.83
(71.24) and GraphRouter 70.90 (70.29) — all within 1.0 point.

Held-out LiveCodeBench (1,055 queries; fitting and validation on the other 14 datasets):

| Router | Accuracy |
|---|---:|
| Best Single (Qwen3-8B) | 67.68 |
| Dfull + Best-Single fallback | 60.57 |
| E07-A | 27.87 (all 1,055 queries routed to Qwen2.5-Coder-7B-Instruct) |
| gte-kNN (control) | 25.02 |
| Avengers (re-run, fair arm) | 22.46 |

Full tables: [`tables/`](tables/); figures: [`figures/`](figures/); every manuscript number with its source:
[`docs/EXPERIMENT_MAPPING.md`](docs/EXPERIMENT_MAPPING.md).

## 6. Model architecture overview

```text
query text
  └─ tokenizer (Laya / ModernBERT) ─ 423 content tokens: all, or first 211 + last 212 when longer
       └─ [CLS] tokens [SEP] ─ ModernBERT-large encoder, 28 layers (394,781,696 parameters; fully fine-tuned in E07-A)
            └─ CLS vector (1,024 dims, after the final norm)
                 └─ success head: LayerNorm → Linear 1024→128 → GELU → Dropout 0.1 → Linear 128→20  (135,828 parameters)
                      └─ 20 sigmoid outputs = estimated probability that each candidate answers correctly
                           └─ route: argmax  (optional: Best-Single fallback if the predicted margin < validated threshold)
```

Training: mean binary cross-entropy over the 20 candidates, AdamW (encoder 5e-5, head 1e-3, weight decay 0.01),
batch 16, at most 5 epochs with patience 2, epoch chosen by inner-validation loss, bf16 autocast with fp32 master
weights, one NVIDIA L40S GPU per stage. Full settings: [`configs/experiments/e07.yaml`](configs/experiments/e07.yaml).

## 7. Repository structure

```text
mini-intelligence-reproducibility/
├── README.md, LICENSE (Apache-2.0), LICENSE-CC-BY-4.0.txt, NOTICE, CITATION.cff, CHANGELOG.md, SECURITY.md,
│   THIRD_PARTY_NOTICES.md
├── requirements.txt              Level 1 (CPU) dependencies
├── requirements-inference.txt    Level 2 dependencies (released router)
├── requirements-training.txt     Level 3 dependencies (original experiment environment)
├── pyproject.toml                installs the CPU verification package `mirepro` (src/)
├── src/mirepro/                  NEW code: verification, statistics, tables, figures (numpy/pandas only)
├── scripts/                      NEW command-line entry points (Levels 1-3, data, inference, analysis)
├── thesis/                       ORIGINAL experiment tree (code, configs, run records, per-query outputs, logs),
│   ├── shared/, config/, tools/, environment/, notes/, EXPERIMENTS.md
│   └── experiments/01_…/ … 08_baseline_routers/      paths preserved so the original scripts run unchanged
├── external/LLMRouterBench       Git submodule: benchmark code, pinned to commit c77cb05
├── configs/                      experiment, model and manuscript-reference configurations
├── data/                         data README and checksum manifests (the benchmark itself is downloaded)
├── preregistration/              protocol and amendment texts exported from the private Git history
├── provenance/                   snapshot manifest, excluded files, redaction rules, cloud-cost summary
├── results/                      regenerated machine-readable results (CSV) and the verification report
├── tables/  figures/             regenerated tables (Markdown/CSV) and figures (PDF/PNG + plotted data)
├── docs/                         protocol, reproduction guide, mappings, availability, audit
├── tests/                        unit and consistency tests (pytest)
└── tools/                        the scripts that built the snapshot and the preregistration export
```

`thesis/` keeps the name and layout of the original experiment tree (the work was carried out as the authors'
undergraduate graduation project) so that the original code finds its own files. Its README and work-log files are
written in Turkish; English summaries are in [`docs/`](docs/).

## 8. Quick start

```bash
git clone https://github.com/yahya308/mini-intelligence-reproducibility.git
cd mini-intelligence-reproducibility
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python scripts/reproduce_level1.py                       # verify + statistics + tables + figures + results (CPU, a few minutes)
```

## 9. Results verification without GPU (Level 1)

| Command | What it does |
|---|---|
| `python scripts/verify_results.py` | integrity of all 567 snapshot files and 16 preregistration exports; 29 internal-consistency checks; recomputes **every number printed in the manuscript** (183 keys) and compares it with the printed value |
| `python scripts/run_statistics.py` | re-runs the paired bootstrap of **every stored interval** (837 intervals of E05–E08) and compares with the stored values |
| `python scripts/generate_tables.py` | regenerates [`tables/`](tables/) |
| `python scripts/generate_figures.py` | regenerates [`figures/`](figures/) |
| `python scripts/export_results.py` | regenerates [`results/`](results/) (per split, per dataset, aggregates, transfer) |
| `python -m pytest -q` | unit and consistency tests |

Outcome of the authors' run (also executed by GitHub Actions on every push): 179 of 183 manuscript numbers are
reproduced exactly from the records on CPU; the remaining 4 (LiveCodeBench rows in the seed-42 inner partitions and
the overlap of the seed-42 validation set with other test sets) need the benchmark prompts and are reproduced by the
Level 3 data check below. All 837 stored bootstrap intervals are reproduced (maximum absolute difference below 1e-16 for
E05–E07-B and 1.4e-8 for E08, whose evaluation stored float32 sums). Report:
[`results/verification/verification_report.md`](results/verification/verification_report.md).

## 10. Inference reproduction (Level 2)

The publicly released checkpoint is **Mini Intelligence v2.0.0**, which is the E07-A model of the
**ARC-Challenge transfer run** (fitted and validated on the 15 benchmark datasets). It is *not* the model of any of
the five official splits and *not* the LiveCodeBench transfer model; those were fitted separately and are not public
(see [`docs/MODEL_AVAILABILITY.md`](docs/MODEL_AVAILABILITY.md)).

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu      # or a CUDA build
pip install -r requirements-inference.txt
python scripts/inference/route_queries.py "Write a Python function that merges two sorted lists."
```

To reproduce the recorded ARC-Challenge routing of this checkpoint (needs the benchmark, Level 3 data step):

```bash
python -X utf8 scripts/inference/reproduce_arc_transfer.py --device cpu
```

Authors' runs (fp32 on a laptop GPU and on a laptop CPU, local copy of the Hugging Face files verified by SHA-256):
accuracy **94.03%** (1,102/1,172, as reported), 1,168/1,172 routes identical to the recorded bf16 run on both devices;
the 4 differing routes had recorded top-two probability gaps of 2e-5 to 6e-4.

## 11. Full experimental reproduction (Level 3)

```bash
GIT_LFS_SKIP_SMUDGE=1 git submodule update --init external/LLMRouterBench   # benchmark code, commit c77cb05
python scripts/data/prepare_benchmark.py --download     # pinned archive (1.28 GB), SHA-256 checked, 320 files checked
python scripts/setup/restore_compressed.py              # restore the original file names the experiment code reads
pip install -r requirements-training.txt                # after installing the matching CUDA build of PyTorch
python -X utf8 scripts/data/verify_benchmark.py         # rebuilds the study's input file; must match SHA-256 724f578e…
python scripts/training/run_experiment.py --list        # every original pipeline step, with pre-flight checks
python scripts/training/run_experiment.py e07 deep423   # e.g. E07-A training (needs a ~40 GB GPU)
```

The data check was executed by the authors from this repository: the rebuilt input file is byte-identical to the
one used in the study, which confirms the benchmark copy, the official splits, the inner partitions and the transfer
partitions. The original E07 evaluation (`python scripts/training/run_experiment.py e07 eval`, CPU) was also re-run
from a fresh clone and regenerated every value of the committed E07 summary exactly. **No training was re-run for this release** (no new GPU experiments); the training commands are the
original ones and are documented, not re-validated. Step-by-step instructions, expected outputs and the
non-determinism to expect are in [`docs/REPRODUCTION_GUIDE.md`](docs/REPRODUCTION_GUIDE.md).

## 12. Dataset availability

The benchmark is **not redistributed** here. It is obtained from its authors' release (MIT License):
Hugging Face dataset `NPULH/LLMRouterBench`, revision `b95870f9e60c589e82f7972c91ffa8de9ca89f85`, file
`bench-release.tar.gz` (SHA-256 `b79f8cde1a6f029c2efa663a3a3b6f7748defb22341fe59f328cebef6648c8f1`, identical to
the copy used in the study). This repository publishes only data generated by the study and derived, prompt-free
records: routing decisions, predicted probabilities, per-query 0/1 correctness of selected candidates, the 20
candidates' 0/1 outcome matrix keyed by record index (derived from the MIT-licensed benchmark release), and aggregate
results. No prompt text, no model response and no embedding is published. Details and the redistribution assessment:
[`docs/DATA_AVAILABILITY.md`](docs/DATA_AVAILABILITY.md) and [`data/README.md`](data/README.md).

## 13. Model availability

| Artefact | Where | Status |
|---|---|---|
| E07-A, ARC-Challenge transfer run (Mini Intelligence v2.0.0) | [Hugging Face](https://huggingface.co/Yahya308/Mini-Intelligence) @ `89aab85d` · [code v2.0.0](https://github.com/yahya308/Mini-Intelligence/releases/tag/v2.0.0) | public, Apache-2.0 |
| E06-B, ARC-Challenge transfer run (Mini Intelligence v1.0.0) | [GitHub release v1.0.0](https://github.com/yahya308/Mini-Intelligence/releases/tag/v1.0.0) | public, Apache-2.0 |
| Starting checkpoint: Laya (ModernBERT-large encoder) | [convaiinnovations/laya](https://huggingface.co/convaiinnovations/laya) @ `e333cb7` | public, Apache-2.0 |
| E07-A models of the five official splits and of the LiveCodeBench run | — | **not public** (split 42 kept by the authors; others not saved); their test probabilities are published |
| E06 per-split checkpoints, E08 baseline models, gte embeddings | — | not public (see [`docs/MODEL_AVAILABILITY.md`](docs/MODEL_AVAILABILITY.md)) |

## 14. Baseline reproduction

Re-run in this study (E08), through the benchmark's own code in `external/LLMRouterBench` with frozen
gte-Qwen2-7B-instruct embeddings (revision `a8d08b3`): **Avengers, EmbedLLM, GraphRouter** (replication arm and fair
arm) and the controls **gte-kNN** and **gte + success head**. Reference points computed from the cached outcomes:
**Random** (expected value), **Best Single**, **Dataset Oracle** and **per-query Oracle**. Our own baselines:
**TF-IDF kNN** (E05). **RouterDC and MODEL-SAT were not re-run** (estimated cost 150–300 USD and 1,000–2,500 USD);
the manuscript cites only their published values, marked as unpaired. Commands:
`python scripts/baselines/run_baselines.py --list`. The gte embeddings are not published (derived from prompt text)
and must be recomputed (about 30 GB model, one GPU); see [`docs/REPRODUCTION_GUIDE.md`](docs/REPRODUCTION_GUIDE.md).

## 15. Statistical methodology

- **Dataset-Avg**: unweighted mean of the 15 per-dataset accuracies (the benchmark's AvgAcc); **Sample-Avg**: accuracy
  over all test records. Both averaged over the five splits with the **population** standard deviation.
- **Gain@B** and **Gap@O**: mean over datasets of (router − Best Single)/Best Single and (Oracle − router)/Oracle.
- **Paired bootstrap**: per split, 2,000 resamples of test records with seed 0 (Dataset-Avg: within each dataset);
  95% percentile interval of the paired difference.
- **Preregistered robustness criterion**: a difference is *robust* if its interval excludes zero in the same direction
  in at least 3 of the 5 official splits. The splits overlap; the criterion describes consistency across dependent
  estimates and is neither a combined hypothesis test nor a multiple-comparison correction.
- Primary metric: Sample-Avg for E05–E07-B, Dataset-Avg for E08. Post-hoc analyses are labelled as such.

Details: [`docs/EXPERIMENTAL_PROTOCOL.md`](docs/EXPERIMENTAL_PROTOCOL.md); implementation:
[`src/mirepro/bootstrap.py`](src/mirepro/bootstrap.py) (port of the original, verified bit-for-bit).

## 16. Preregistration

For E05, E06, E07, E07-B and E08, the arms, primary comparisons, decision rule and selection protocol were committed to
the authors' **internal, private Git history** before the corresponding test evaluations; later changes were added as
dated amendments. [`preregistration/`](preregistration/) contains those texts exactly as they were committed (only
local paths masked), the commit hashes, timestamps and SHA-256 of the originals, and a separate English account of the
three deviations. This is an internal preregistration: the records were not deposited with a public registry, Git
timestamps are not certified by a third party, and this public repository was created after the experiments.

## 17. Computational requirements

| Level | Hardware | Time | Data |
|---|---|---|---|
| 1 — verification | any CPU, 2 GB RAM | 3–6 min | included (23 MB) |
| 2 — inference | CPU (or GPU), 4 GB RAM | ARC check: 4–5 min on a laptop CPU, ~15 s on a laptop GPU | 1.6 GB model download; benchmark for the ARC check |
| 3 — training | NVIDIA GPU with ≥ 40 GB for full fine-tuning (the study used L40S 48 GB) | E07 ≈ 3.6 GPU-hours on L40S | 1.28 GB archive, 6.6 GB extracted |

Original cloud cost: E07 9.08 USD, E08 18.08 USD (Modal; [`provenance/cloud_cost_summary.json`](provenance/cloud_cost_summary.json)).
More detail: [`docs/COMPUTE_REQUIREMENTS.md`](docs/COMPUTE_REQUIREMENTS.md).

## 18. Known limitations

- One benchmark, a fixed pool of 20 candidates, mostly English queries; adding a candidate requires retraining.
- Efficiency is compared by encoder parameter count only; latency, memory and energy were not measured.
- One run per split: training-seed variance cannot be separated from split variation; the official splits overlap.
- Each transfer condition covers one dataset; the reused learning rate was selected on seed 42 with LiveCodeBench in
  its fitting data.
- The advantage over Avengers and EmbedLLM is not robust under the preregistered criterion.
- Only the ARC-Challenge E07-A checkpoint is public; official-split checkpoints are not.
- Training was not re-executed for this release; GPU non-determinism (bf16, different hardware) can change routes on
  near-tied queries.

Full list: [`docs/KNOWN_LIMITATIONS.md`](docs/KNOWN_LIMITATIONS.md).

## 19. Citation

The paper is unpublished. Until a DOI exists, please cite the manuscript and this repository
(machine-readable metadata: [`CITATION.cff`](CITATION.cff)):

```bibtex
@unpublished{baltaci2026compactrouting,
  title  = {Compact Query Routing for Language Model Selection: Controlled Evaluation and Transfer on LLMRouterBench},
  author = {Baltac{\i}, Yahya and Akg{\"u}ne{\c{s}}, Emirhan and Demirba{\c{s}}, Berat and Canl{\i}, Hikmet},
  note   = {Manuscript prepared for Applied Intelligence; not yet published},
  year   = {2026}
}

@software{baltaci2026reproducibility,
  title   = {Reproducibility package for "Compact Query Routing for Language Model Selection"},
  author  = {Baltac{\i}, Yahya and Akg{\"u}ne{\c{s}}, Emirhan and Demirba{\c{s}}, Berat},
  year    = {2026},
  version = {1.0.0},
  url     = {https://github.com/yahya308/mini-intelligence-reproducibility}
}
```

Please also cite LLMRouterBench (Li et al., 2026) and the methods and models you use.

## 20. License

- **Code** (`src/`, `scripts/`, `tools/`, `tests/` and the program files under `thesis/`): Apache License 2.0
  ([`LICENSE`](LICENSE)).
- **Documentation, configurations and data generated by the study** (records, routes, probabilities, results, tables,
  figures, preregistration exports): Creative Commons Attribution 4.0 International
  ([`LICENSE-CC-BY-4.0.txt`](LICENSE-CC-BY-4.0.txt)).
- Scope and copyright: [`NOTICE`](NOTICE). Third-party material keeps its own license
  ([`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)): the LLMRouterBench code (MIT, Git submodule, not vendored), the benchmark data and its underlying datasets
(obtained from their distributors, not redistributed here), Laya and ModernBERT (Apache-2.0), gte-Qwen2-7B-instruct
(Apache-2.0). A public repository does not grant rights beyond these licenses.

## 21. Contact

Corresponding author: **Yahya Baltacı**, Department of Computer Engineering, İstanbul Gedik University,
yahyabltc2@gmail.com. Questions about this package: please open a
[GitHub issue](https://github.com/yahya308/mini-intelligence-reproducibility/issues). Security issues:
[`SECURITY.md`](SECURITY.md).

### Use of AI assistants

As stated in the manuscript, Claude (Anthropic) assisted with experiment and analysis code, table and figure scripts
and manuscript drafting, and OpenAI Codex assisted with manuscript revision and checks. This reproducibility package
was assembled with AI assistance and checked by running every command it documents. The authors are responsible for
its content.
