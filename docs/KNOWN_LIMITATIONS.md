# Known limitations

## Scientific limitations (as stated in the manuscript)

1. **One benchmark, one candidate pool.** All results are on LLMRouterBench's performance-oriented setting with 20 open
   7–9B models and primarily English queries; routing in other languages is unmeasured. Adding a candidate requires
   retraining the success head.
2. **Efficiency is not measured beyond parameter counts.** The 94.4% figure compares encoder parameter counts
   (394,781,696 vs 7,069,121,024). Latency, memory, energy and throughput were not measured and no advantage in them is
   claimed.
3. **Not robustly better than Avengers or EmbedLLM.** Under the matched protocol, E07-A's Dataset-Avg is higher by 0.66
   and 0.55 points, but the 95% paired intervals exclude zero in only 1/5 and 0/5 splits; the preregistered criterion
   (≥ 3/5) is not met. No equivalence test was performed. The difference to GraphRouter (+2.70, 4/5) is robust.
4. **Transfer failure.** With LiveCodeBench held out, E07-A routes all 1,055 queries to Qwen2.5-Coder-7B-Instruct and
   reaches 27.87% against 67.68% for the single best model; the validation-selected fallback never fires. Avengers
   (22.46%) and gte-kNN (25.02%) also fall below the single best model. The best transfer result, the full-input arm
   with fallback (60.57%), still trails it. Each transfer condition covers one dataset.
5. **Selection dependencies.** The encoder learning rate was chosen on the seed-42 split (622 LiveCodeBench rows in its
   fitting data) and reused everywhere; D423 was chosen across overlapping validation sets; 343–390 seed-42 validation
   records fall into each other split's test set. The robustness rule describes consistency across dependent
   estimates; it is not a combined test and includes no multiple-comparison correction.
6. **One training run per split.** Training-seed variance cannot be separated from split variation.
7. **Dataset-level structure.** A dataset-label reference reaches 71.79% Dataset-Avg (0.61 below E07-A); much of the gain
   over the single best model is dataset-level specialisation (MBPP and HumanEval contribute 61.4% of the net gain).
8. **Baselines.** RouterDC and MODEL-SAT were not re-run (cost); only their published, unpaired values are cited.
   GraphRouter's constant-task ablation and fair-arm transfer runs of EmbedLLM and GraphRouter were cut before any run
   (amendment "Değişiklik 1"); two fair-arm neighbourhood sizes were selected at the edge of their grids (Avengers,
   gte-kNN). GraphRouter receives the source dataset's task description, the other routers do not.
9. **Untested initialisations.** Stock ModernBERT-large and other compact encoders were not tested.

## Limitations of this reproducibility package

1. **No training was re-executed for this release.** Level 3 commands are the original ones; their pre-flight checks,
   the data-preparation chain (the rebuilt input file is byte-identical) and the original E07 evaluation (identical
   summary) were executed, but no model was retrained.
2. **Non-determinism.** bf16 autocast and different GPU types change near-tied routes (F423 on L40S vs E06-A on the laptop
   GPU: 18.1% of raw routes differ, Sample-Avg −0.06 points, not robust). A re-run should match aggregates and intervals,
   not every route.
3. **Checkpoints.** Only the ARC-Challenge E07-A checkpoint is public. Official-split models are not downloadable
   (split 42 kept by the authors; others not saved); their recorded test probabilities are published.
4. **Unpublished inputs.** Prompts, the study's input file and the gte embeddings are not redistributed; Level 3 and the
   ARC Level 2 check require the benchmark download (1.28 GB) and, for E08, recomputing the embeddings (GPU, ~30 GB model).
5. **Some numbers rest on stored summaries.** 21 of the 183 manuscript numbers are read from stored summaries rather than
   recomputed from per-query records (e.g. the baselines' internal prompt-level replication metric, E03 analysis
   routers, E01 truncation counts, ARC Brier scores, whose ARC outcome labels are not in the published outcome matrix).
   They are reproducible at Level 3.
6. **Redacted records.** 100 of the 567 snapshot files had local paths or cloud-account names masked; the SHA-256 of
   each original is recorded, so equality with the private originals can be checked on request.
7. **Internal preregistration.** Protocols were committed to a private Git history; timestamps are not certified by a
   third party and the private history itself is not public.
8. **Cloud launchers.** The E07/E08 Modal launchers need a Modal account and incur costs; they were not re-run.
9. **Original documentation language.** Experiment READMEs and work logs are in Turkish; English summaries are in `docs/`.
10. **Platform.** The original pipelines were developed on Windows 11 (local) and Linux (cloud). Level 1 is tested on
    Windows and Ubuntu (GitHub Actions); Level 3 scripts were run on Windows only for this release.
