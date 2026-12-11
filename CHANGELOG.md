# Changelog

All notable changes to this repository. Versions follow semantic versioning; the experiment records under `thesis/`
never change after release (a correction would be published as a new, documented file).

## [1.1.0] — 2026-12-11

- Add CPU verification for the revised manuscript's post-hoc dataset classifier and lookup, specialisation,
  conditional paired intervals, reliability, fallback and LiveCodeBench protocol comparison.
- Include recorded classifier labels, combined verification inputs, validation probabilities, derived outcomes,
  numerical tables, vector figures and reproduction commands.
- Retain the four-author manuscript citation and the original software authors.

## Changes after 1.0.0

- Record of the v1.0.0 publication (`docs/REPRODUCIBILITY_AUDIT.md`, §8) and of its commit in the proposed
  availability statement.

## [1.0.0] — 2026-12-11

Tag `v1.0.0`, commit `dc0bc160fb4820433b15b236219894c4c9584ffd`;
https://github.com/yahya308/mini-intelligence-reproducibility/releases/tag/v1.0.0

First public release, accompanying the manuscript "Compact Query Routing for Language Model Selection: Controlled
Evaluation and Transfer on LLMRouterBench" (prepared for Applied Intelligence; unpublished).

- `thesis/`: snapshot of the experiment records of E01–E08 from the authors' private repository (commit `6cc212a`),
  567 files, local paths and cloud-account names masked; manifest with original and published SHA-256.
- `preregistration/`: 12 protocol and amendment records exported from the private Git history, with commit hashes,
  timestamps and SHA-256; separate English account of the three deviations.
- `src/mirepro`, `scripts/`: CPU verification of all 183 manuscript numbers, re-run of 837 stored bootstrap intervals,
  regeneration of tables, figures and result CSV files; Level 2 inference and ARC-Challenge reproduction with the
  released checkpoint; Level 3 data preparation (pinned benchmark archive, checksums, rebuild of the study's inputs)
  and wrappers with pre-flight checks for every original pipeline step.
- `docs/`: protocol, reproduction guide, experiment mapping, data and model availability, compute requirements, known
  limitations, reproducibility audit, proposed availability statements.
- Tests (pytest) and a GitHub Actions workflow (CPU verification and secret scanning).
