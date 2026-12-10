# Reproducibility audit

Audit of this repository against the manuscript "Compact Query Routing for Language Model Selection: Controlled
Evaluation and Transfer on LLMRouterBench" (Applied Intelligence submission draft of 2026-12-10) and against the
authors' private experiment repository (commit `6cc212a588c0f55cb19f88a275236bb4bb855744`, 5 Dec 2026).
Performed on 10–11 December 2026. Every result below was obtained by running the commands named; nothing is
reported as tested that was not run.

## 1. Summary

| Level | Status | Evidence |
|---|---|---|
| 1 — results verification (CPU) | **Passed** | 183/183 manuscript numbers reproduced (179 on CPU from the repository, 4 with the benchmark data); 837/837 stored bootstrap intervals re-derived; 29/29 consistency checks; Online Resource 2 499/499 cells; Online Resource 1 tables 174/174 cells checked |
| 2 — inference with the released checkpoint | **Passed** (ARC-Challenge transfer model only) | 94.03% reproduced; 1,168/1,172 routes identical on GPU fp32 (4 near-ties); CPU run in §4 |
| 3 — data preparation | **Passed** | rebuilt input file byte-identical to the study's (SHA-256 `724f578e…`) from the pinned archive; 320/320 benchmark files match |
| 3 — original evaluation code | **Passed** (E07) | `run.py --stage eval` re-run from a fresh clone with the pinned benchmark: every number in the regenerated `summary.json` and `tables.md` identical to the committed records (§4b) |
| 3 — training and baselines | **Not re-executed** | commands, configurations and pre-flight checks provided and tested; no model trained, no GPU or cloud job run (constraint of this release) |

## 2. Verification of the reported results

### 2.1 Key results requested for verification

All values recomputed from the per-query records by `scripts/verify_results.py` (report:
[`results/verification/verification_report.md`](../results/verification/verification_report.md)).

| Quantity | Manuscript | Recomputed | Source of the recomputation |
|---|---:|---:|---|
| E07-A Dataset-Avg | 72.40% | 72.40 (72.4031) | E07 `comparison_scores.csv.gz`, five splits |
| E07-A Sample-Avg | 70.78% | 70.78 (70.7776) | same |
| Best Single Dataset-Avg | 68.01% | 68.01 (68.0125) | same |
| Dataset-Avg improvement | +4.39 pp | +4.39 (5/5 splits with CI > 0) | paired bootstrap re-run |
| Sample-Avg improvement | +4.06 pp | +4.06 (5/5) | paired bootstrap re-run |
| ModernBERT-large encoder parameters | 394,781,696 | 394,781,696 | `thesis/experiments/07_deep_finetune_long_context/results/runs/D423/42.json` |
| Success head parameters | 135,828 | 135,828 | same |
| Total parameters | 394,917,524 | 394,917,524 | same |
| gte encoder parameters | 7,069,121,024 | 7,069,121,024 | 7,612,620,288 checkpoint parameters (Hub API, revision `a8d08b3`) − 151,646 × 3,584 lm_head (present in the checkpoint index, untied) |
| Encoder parameter reduction | 94.4% | 94.4 (94.4154) | ratio of the two counts |
| Parameter count ratio | 17.91× | 17.91 (17.9064) | same |
| Avengers / EmbedLLM / GraphRouter (fair) | 71.74 / 71.85 / 69.70 | 71.74 / 71.85 / 69.70 | E08 `routes_e08.csv.gz` |
| gte-kNN / gte + head | 71.82 / 70.83 | 71.82 / 70.83 | same |
| LiveCodeBench: Best Single / E07-A / Avengers / gte-kNN / Dfull + fallback | 67.68 / 27.87 / 22.46 / 25.02 / 60.57 | identical (714, 294, 237, 264, 639 of 1,055 correct) | E07 `routes.csv.gz`, E08 `routes_e08.csv.gz` |

### 2.2 All manuscript numbers

`configs/paper_reference_values.yaml` lists the 183 numbers printed in the manuscript (LaTeX `\res{}` keys, exported
from its source with the provenance comment its authors' generator wrote next to each). Results:

| Evidence class | Count | Meaning |
|---|---:|---|
| per-query | 140 | recomputed from routes, scores, probabilities or the outcome matrix |
| run-record | 13 | read from per-run JSON written by the experiment code (parameters, thresholds, timing, chosen weights) |
| summary | 21 | read from a stored summary because the per-query input is not published (baselines' internal prompt-level metric, E03 analysis routers, E01 truncation counts, ARC Brier scores, bootstrap settings, aggregated cloud cost, Table-11 check counts) |
| constant | 5 | protocol constants or external facts (published values, ln 2, gte parameter count) |
| needs benchmark data | 4 | LiveCodeBench rows in the seed-42 inner partitions (622 / 116) and the overlap range 343–390: reproduced by `scripts/data/verify_benchmark.py` |

**Result: 179 pass, 0 fail, 4 skipped at Level 1; the 4 skipped values pass at Level 3.** No discrepancy between the
manuscript and the records was found.

### 2.3 Statistics

`scripts/run_statistics.py` re-ran the paired bootstrap for every stored interval: E05 40, E06 168, E07 336,
E07-B 196, E08 97 (837 in total, official and transfer splits). All match; maximum absolute difference below
1e-16 (E05–E07-B) and 1.4e-8 (E08, whose evaluation accumulated float32 scores; the stored E08 split metrics equal a
float32 recomputation). The preregistered contrast table of the manuscript is reproduced exactly
([`tables/preregistered_contrasts.md`](../tables/preregistered_contrasts.md)). E05 uses its own index resampler; the
port in `src/mirepro/statistics.py` reproduces it exactly as well.

### 2.4 Tables, figures and Online Resources

| Element | Check | Result |
|---|---|---|
| Main comparison table | every cell regenerated (`tables/main_results.md`) | identical to the manuscript |
| Transfer table | `tables/transfer.md` | identical |
| E08 replication table | `tables/e08_replication.md` | identical |
| Staged-experiment figure | plotted values (`figures/fig_information_ladder_data.csv`) vs the manuscript's figure data | identical |
| Per-dataset figure | `figures/fig_per_dataset_gain_data.csv` vs the manuscript's figure data | identical values; the manuscript data print `-0.00` for two zeros (MATH-500 and, in Online Resource 2, EmoryNLP) |
| Online Resource 1 | per-dataset table (120 cells), transfer intervals (54 cells), E08 fair table | all agree |
| Online Resource 2 | `scripts/analysis/compare_online_resource_2.py` | 499/499 cells agree; two negative zeros |

## 3. Observations for the manuscript (none changes a reported number)

Communicated to the manuscript revision in [`HANDOFF_TO_MANUSCRIPT.md`](HANDOFF_TO_MANUSCRIPT.md).

1. **Availability statements are outdated.** The draft's "Code and model availability" paragraph describes the
   repository as planned (`[REPRODUCIBILITY_REPOSITORY_URL]` placeholder) and the "Data availability" paragraph says
   run-level outputs are held in the private repository; the Limitations paragraph says that independent reproduction
   "requires access to the training and experiment code". With this repository these sentences should be updated
   (proposed text: [`PAPER_AVAILABILITY_STATEMENT.md`](PAPER_AVAILABILITY_STATEMENT.md)).
2. **Persistent identifier.** The Springer Nature code policy states that a GitHub link alone is not sufficient and
   recommends a repository that assigns a permanent identifier (e.g. Zenodo). A Zenodo DOI for the release requires
   the authors' Zenodo account (see §7).
3. **Grid-boundary sentence.** The draft says that "two fair-arm selections lie on grid boundaries" (Avengers k = 128
   and gte-kNN k = 64, both the largest grid values). EmbedLLM's fair-arm selection (d = 3,584, lr = 1e-3) is also the
   largest value of each dimension of its 2 × 2 grid, which has no interior point. Suggested precision: "two
   neighbourhood-size selections (Avengers, gte-kNN) lie at the upper end of their grids; EmbedLLM's 2 × 2 grid has no
   interior point".
4. **Negative zeros** in Online Resource 2 (`dataset_and_transfer.csv`: MATH-500 `-0.00`, EmoryNLP `-0.00`) and in the
   per-dataset figure data are formatting only.
5. **LLMRouterBench license.** The benchmark code commit used (`c77cb05`) has no LICENSE file; upstream added the MIT
   license in commit `811df08` (2 Nov 2026) and the Hugging Face data release carries the MIT license since revision
   `b95870f`. The draft cites the distribution URL; citing the license is optional.

## 4. Level 2 details

| Run | Device / precision | Time for 1,172 queries | Accuracy | Routes identical | max abs Δp |
|---|---|---|---:|---:|---:|
| authors, 2026-12-10 | NVIDIA RTX 4070 Laptop, fp32 | 12 s | 94.03% | 1,168 / 1,172 | 0.042 |
| authors, 2026-12-11 | laptop CPU (Windows 11), fp32 | 259 s | 94.03% | 1,168 / 1,172 (same 4 rows) | 0.042 |

The released files were used from a local copy whose SHA-256 the Mini Intelligence package verified against its
bundled hashes, which equal the Hugging Face LFS object ids at revision `89aab85d` (`model.safetensors`
`7e29152f…`, `head.safetensors` `cf24e4e6…`); the 1.6 GB download itself was not repeated. The 4 switched routes had
recorded top-two probability gaps of 2.3e-5 to 6.2e-4 (bf16 recording vs fp32 re-run).

## 4b. Level 3: original E07 evaluation re-run from a fresh clone

On 2026-12-11 the repository was cloned into an empty folder, the LLMRouterBench code (commit `c77cb05`) and the
pinned benchmark were added, `scripts/setup/restore_compressed.py` was run, and the original E07 evaluation was
started through the wrapper (`python scripts/training/run_experiment.py e07 eval`, CPU, Level 3 environment). It reads
the published probabilities (`artifacts/probs_<arm>.npz`), the run records, E05/E06 records and the benchmark
outcomes, and rewrites the E07 summaries. Result (`git status` / comparison after the run):

| File | Result |
|---|---|
| `results/summary.json` (21,000+ values: all metrics, intervals, contrasts, calibration, per-dataset results) | **all values identical**; 3 differences, all in the `input_sha256` provenance block (below) |
| `results/tables.md`, `results/checkpoint_manifest.json` | identical (apart from line endings) |
| `artifacts/routes.csv.gz`, `artifacts/comparison_scores.csv.gz` | unchanged |
| `results/run_info_eval.json` | provenance only: timestamps, commit, interpreter path, input hashes |

The three differing input hashes are explained: two files (`05_difficulty_routing/artifacts/knn_scores.csv`,
`06_model_success_prediction/artifacts/arc_e05_hybrid.csv`) were hashed in the original run as Windows working copies
with CRLF line endings — hashing the published files with CRLF line endings gives exactly the stored values; the third
(`06_model_success_prediction/results/training_info.json`) is one of the files whose local paths were masked for
publication (its original blob with CRLF line endings gives the stored hash).

## 5. Reproducibility coverage matrix

Legend: ✓ yes · ✗ no · ◐ partly · — not applicable. "Tested" means executed by the authors for this release.

| Experiment / component | Original source code | Configuration | Dataset revision | Recorded outputs | Checkpoint | CPU verification completed | Inference reproduction tested | Full training reproduction tested | Redistribution permitted | Known limitations |
|---|---|---|---|---|---|---|---|---|---|---|
| E01 strict zero-shot | ✓ | ✓ | ✓ | ✓ per query | — (Laya, public) | ✓ | — | ✗ | ✓ | exploratory; old Laya package |
| E02 profile-assisted | ✓ | ✓ | ✓ | ✓ | — | ✓ | — | ✗ | ✓ | exploratory |
| E03 benchmark-informed | ✓ | ✓ | ✓ | ✓ | — | ✓ (analysis routers: summary) | — | ✗ | ✓ | exploratory |
| E04 top-k category | ✓ | ✓ | ✓ | ✓ | — | ✓ (not cited numerically in the paper) | — | ✗ | ✓ | exploratory |
| E05 difficulty + TF-IDF kNN | ✓ | ✓ | ✓ | ✓ | — (TF-IDF refit on CPU) | ✓ (40/40 intervals) | — | ✗ | ✓ | difficulty answers order-sensitive |
| E06-A frozen / E06-B LoRA | ✓ | ✓ | ✓ | ✓ routes + probabilities | ◐ (ARC run of E06-B public as v1.0.0; 14 per-split files on request) | ✓ (168/168 intervals) | ✗ | ✗ | ✓ | laptop GPU; first job run before code commit, reproduced byte-for-byte (deviation 2) |
| E07 F423 / Ffull / Dfull | ✓ | ✓ | ✓ | ✓ routes + probabilities | ✗ | ✓ (336/336 intervals) | ✗ | ✗ | ✓ | checkpoints not kept |
| **E07-A (D423)** | ✓ | ✓ | ✓ | ✓ routes + probabilities | ◐ (ARC run public; split 42 kept privately; others not saved) | ✓ (+ original evaluation code re-run, identical) | ✓ (ARC run) | ✗ (evaluation only) | ✓ | official-split models not downloadable |
| E07-B kNN blend | ✓ | ✓ | ✓ | ✓ | — | ✓ (196/196 intervals) | — | ✗ | ✓ | needs E07 validation probabilities to rerun |
| E08 Avengers | ✓ wrapper + submodule | ✓ | ✓ | ✓ | ✗ (embeddings not published) | ✓ | — | ✗ | ✓ (MIT code via submodule) | needs gte embeddings |
| E08 EmbedLLM | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ | — | ✗ | ✓ | no transfer run (cut) |
| E08 GraphRouter | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ | — | ✗ | ✓ (MIT) | receives task description; no transfer run |
| gte-kNN / gte + head controls | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ | — | ✗ | ✓ | needs gte embeddings |
| Random, Best Single, Dataset Oracle, per-query Oracle | ✓ | ✓ | ✓ | ✓ outcome matrix | — | ✓ | — | — | ✓ (derived from MIT release) | Dataset Oracle is a hindsight reference |
| RouterDC, MODEL-SAT | ✗ (not re-run) | — | — | ✗ (published values only) | — | ◐ (published values quoted) | — | ✗ | — | unpaired, peak-on-test values |
| LiveCodeBench transfer | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ | ✗ | ✗ | ✓ | one dataset; lr chosen with LCB in seed-42 fitting data |
| ARC-Challenge transfer | ✓ | ✓ | ✓ | ✓ | ✓ (E07-A, E06-B) | ✓ (Brier: summary) | ✓ | ✗ | ✓ | near ceiling |
| Full-input variants (Ffull, Dfull) | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ | ✗ | ✗ | ✓ | — |
| Best-Single fallback | ✓ | ✓ | ✓ | ✓ thresholds in run records | — | ✓ | ◐ (package `--policy gated`) | ✗ | ✓ | never fired for E07-A on LCB |
| Route concentration / probability quality / hardware post hoc | ✓ | — | ✓ | ✓ | — | ✓ (ARC Brier from summary) | — | — | ✓ | post hoc |
| Statistics (bootstrap, robustness rule) | ✓ + port | ✓ | — | ✓ | — | ✓ (837/837) | — | — | ✓ | splits overlap; no multiplicity correction |
| Preregistration records | ✓ (exported) | — | — | ✓ | — | ✓ hashes and ordering | — | — | ✓ | internal Git, not certified |

## 6. Security and privacy audit

| Check | Method | Result |
|---|---|---|
| Secrets in the working tree | Gitleaks 8.30.1 (`gitleaks dir`), release binary verified against the official checksum | 13 findings, all false positives (Hugging Face revision hashes, SHA-256 digests, one model name); covered by a documented allowlist in `.gitleaks.toml`; re-scan: no leaks |
| Secrets in the Git history | Gitleaks `git` mode on this repository's history before publication | no leaks (7 commits, local run and GitHub Actions); commit author identity is the GitHub no-reply address only |
| API keys, tokens, SSH keys, `.env`, passwords | pattern search (`hf_…`, `sk-…`, `ghp_…`, `gho_…`, `BEGIN … PRIVATE KEY`, `password`, `MODAL_TOKEN`) | none |
| Local paths and user names | 252 + 61 + 27 + 12 + 4 occurrences of Windows paths under the user profile in 100 files | masked (`<LOCAL_WORKSPACE>`, `<LOCAL_APPDATA>`, `<HOME>`); post-check finds none, also inside `.gz`/`.xz` logs |
| Cloud-account identifiers | Modal workspace name in app URLs and CLI notes | masked (`<modal-workspace>`, `<modal-profile>`); app ids kept (no access without credentials) |
| Billing exports | 9 raw Modal billing files | not published; aggregated totals in `provenance/cloud_cost_summary.json` |
| E-mail addresses | search for `@` addresses | no personal address in the published files; commit author identity is the GitHub no-reply address |
| Prompt text / model responses / embeddings | file inventory; input files are Git-ignored in the original tree | none published |
| Unrelated private material | selection rules in `tools/build_snapshot.py` | dashboard study, design notes, Word export, exploration data excluded (`provenance/excluded_files.csv`, 27 files) |
| Git history of the private repository | not transferred | new repository with its own history |

## 7. License audit

| Component | Owner | License | Treatment |
|---|---|---|---|
| Experiment code under `thesis/`, new code under `src/`, `scripts/`, `tools/`, `tests/` | the authors (written with AI assistance; no third-party code except below) | Apache-2.0 (code) and CC BY 4.0 (documentation, generated data); chosen by the authors on 2026-12-11; scope in `NOTICE` | published |
| `thesis/experiments/08_baseline_routers/embedllm_fast.py` | contains lines 185–263 of LLMRouterBench `baselines/EmbedLLM/algorithm/mf.py` verbatim | MIT (LLMRouterBench contributors) | notice in `THIRD_PARTY_NOTICES.md` |
| LLMRouterBench code (incl. Avengers, EmbedLLM, GraphRouter (MIT, U Lab @ UIUC), Best-route (MIT, Microsoft)) | LLMRouterBench contributors and original authors | MIT | Git submodule, not vendored |
| LLMRouterBench data release | LLMRouterBench contributors | MIT; underlying datasets keep their own terms | not redistributed; derived outcome matrix published with notice |
| Laya model and package | ConvAI Innovations / N. M. | Apache-2.0 | not redistributed (downloaded) |
| ModernBERT-large architecture (inside Laya) | Answer.AI / LightOn | Apache-2.0 | not redistributed |
| gte-Qwen2-7B-instruct | Alibaba-NLP | Apache-2.0 | not redistributed |
| Mini Intelligence v1/v2 | the first author | Apache-2.0 | linked |
| Manuscript reference values (`configs/paper_reference_values.yaml`) | the authors | numbers only | published |

The documentation in this repository paraphrases and links the manuscript; it does not reproduce manuscript text or
figures beyond regenerated plots of the authors' own results.

## 8. Publication record

| Item | Value |
|---|---|
| Repository | https://github.com/yahya308/mini-intelligence-reproducibility (public since 2026-12-11; created private on 2026-12-10 and published after the checks above) |
| Release | `v1.0.0` — https://github.com/yahya308/mini-intelligence-reproducibility/releases/tag/v1.0.0 |
| Release commit | `dc0bc160fb4820433b15b236219894c4c9584ffd` (annotated tag object `54b83cd6`) |
| Artifact manifest | `reproduction_artifact_manifest_v1.0.0.json` (release asset): SHA-256 of all 714 files of the release commit and the pinned external artefacts; SHA-256 of the manifest `5572c297cdd0f8dd36c89a949df6bc18c76ae3842957c35f9177ab0d443b82f0` |
| CI on the release commit | GitHub Actions run 48646290638: Level 1 verification on Ubuntu (Python 3.10, 3.12) and Windows (Python 3.12), clean install from `requirements.txt`, tests, regeneration check, Gitleaks on the full history — all passed |
| Earlier CI runs | three runs failed before the release and were fixed: a documentation-path test that assumed the extracted benchmark, and two report columns whose sub-1e-12 residuals differed between numpy builds (no reported value changed) |
| Persistent identifier | none yet (Zenodo archiving requires the authors' account; see §9) |
| Commits | authored with the GitHub no-reply identity of the first author; no AI co-author lines (AI assistance is disclosed in the README) |

## 9. Possible follow-ups (not done; need the authors' decision)

1. Archive release v1.0.0 on Zenodo (GitHub integration) to obtain a DOI, then cite it in the manuscript.
2. Upload the split-42 E07-A checkpoint (1.58 GB, kept by the authors) to allow a Level 2 check on an official split.
3. Publish the 14 E06 checkpoints as release assets (converted to safetensors with a recorded equivalence check).
4. Re-run the evaluation steps of E05, E06 and E08 from a clean clone in the same way as E07 (§4b).
