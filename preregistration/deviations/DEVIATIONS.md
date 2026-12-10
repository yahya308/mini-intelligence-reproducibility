# Deviations from the preregistered protocols

Written for this public release (December 2026) as an English account of deviations that are recorded in the
original documents. It is a separate document; the original protocol texts in `../protocols/` and `../amendments/`
were not edited. The manuscript reports three deviations; each is listed with the original record that documents it.

## 1. Laya package updated before E06 (byte-identical model files)

- **Protocol** (`E06-protocol`, commit `e93a66b`): both E06 conditions use Laya revision
  `7b928d828b7b0e022f929d9bd2e44165aa270148`.
- **What happened**: at the user's request both conditions were run with Laya's GitHub version 0.4.37
  (`d1282e791d71e92f24f816ff3836e4fd1c2ded4a`) and model revision `e333cb7c823cd1787276228260f56d02fbf5180b`. The
  five model files used (weights, encoder configuration, tokenizer files, agent configuration) have identical SHA-256
  in both revisions.
- **When recorded**: dated amendment before feature extraction and training (`E06-amendment-1`, commit `de1d528`,
  2026-11-19 16:21, before the results commit `6418b42`).
- **Record**: `thesis/experiments/06_model_success_prediction/README.md` (section "Protokol değişikliği — 19 Kasım
  2026") and `thesis/experiments/06_model_success_prediction/CALISMA_GUNLUGU.md` step 6 (hashes).

## 2. First E06 job run before its code was committed; outputs reproduced byte for byte from committed code

- **What happened**: the first E06 training/evaluation job was executed from code that was not yet committed. The
  code was then committed (`de1d528`, `921daf1`) and the whole job re-run from the clean, committed tree.
- **Outcome**: features, routes, probabilities, comparison scores, the ARC files of the E05 comparison and all 14
  checkpoints of the re-run were byte-identical to those of the first run; only record fields, timings and table
  labels differed. The committed results (`6418b42`) are those of the re-run.
- **Record**: `thesis/experiments/06_model_success_prediction/CALISMA_GUNLUGU.md` step 13;
  `thesis/experiments/06_model_success_prediction/README.md` ("Plandan sapmalar ve kayıt notları").

## 3. Cancelled E07 cloud orchestrator restarted from the same commit and arguments

- **What happened**: the E07 cloud plan was launched in detached mode on Modal from commit `1d834b2`. Stopping the
  local client made Modal cancel the remote orchestrator (`plan_remote`); the already started `frozen` and `lr`
  stages finished. The deep stages (`deep423`, `deepfull`) were then started on the deployed app from the same
  commit with the same arguments (`modal deploy` + `spawn`).
- **Effect on results**: none intended; all stages record commit `1d834b2`, the same settings and the same input hash.
- **Record**: `thesis/experiments/07_deep_finetune_long_context/README.md` ("Yürütme kaydı");
  `thesis/experiments/07_deep_finetune_long_context/CALISMA_GUNLUGU.md` (around line 280); logs in
  `thesis/experiments/07_deep_finetune_long_context/logs/run_nvidia-l40s/`.

## Other documented changes (amendments, not deviations)

- E07 pre-run audit fixes (`e888310`, `cef2a94`) and the hardware/deep-arm decision (`fe76c2e`), all before any real
  run; method and contrasts unchanged.
- E07-B was preregistered after the E07 results were known, before any blend was computed (`27e7dd7`).
- E08 "Değişiklik 1" (`cabfaa4`): four runs cut for cost before any real run (GraphRouter constant-task ablation,
  EmbedLLM d=3,584 replication, seed-42 repeats of EmbedLLM and GraphRouter replaced by a 300-epoch determinism
  check, fair-arm transfer runs of EmbedLLM and GraphRouter). "Değişiklik 2" (`eca70a7`): budget cap 24 USD, L4 GPUs.
- E05: the README section "Plandan sapmalar ve kayıt notları" states that there was no deviation in method.
