# Preregistration records

**What these are.** For E05, E06, E07, E07-B and E08 the authors committed the experimental protocol — arms, primary
and secondary comparisons, decision rule, selection protocol — to their *private* development repository before the
corresponding test evaluation, and recorded later changes as dated amendments without editing the original text.
This folder exports those records from the private Git history. It is an **internal preregistration**: the records
were not deposited with a public registry, Git timestamps are written by Git on the authors' machine and are not
certified by a third party, and this public repository was created in December 2026, after all experiments. The
records support checking the order of decisions within the project; they do not prove it to an outside standard.

**Exactly as committed.** Each file is the protocol document as it existed at the protocol commit
(`<document>@<short commit>.md`), plus the diff that commit introduced (`<id>.patch`). The only modification is the
mechanical masking of local machine paths and cloud-account names (same rules as the snapshot; see
[`../provenance/README.md`](../provenance/README.md)); the number of replacements per file and the SHA-256 of the
unmodified original blob are in [`MANIFEST.json`](MANIFEST.json). The texts are in Turkish, as written. English
summaries: [`../docs/EXPERIMENTAL_PROTOCOL.md`](../docs/EXPERIMENTAL_PROTOCOL.md) and the table below. Later
explanations are kept separate ([`deviations/DEVIATIONS.md`](deviations/DEVIATIONS.md)); nothing in this folder was
merged into the original texts.

| ID | Kind | Commit | Committed (UTC+3) | First results commit | English summary |
|---|---|---|---|---|---|
| E03-design | exploratory design (not a preregistration) | `2de3095` | 2026-11-07 16:15 | `c260942`, 16:33 | E03 main variant (ideas 1+2+3) fixed in code before execution |
| E05-protocol | protocol | `b646624` | 2026-11-18 19:50 | `44f3ef6`, 23:07 | arms A–D, primary D−A (Sample-Avg), TF-IDF kNN, LiveCodeBench hold-out |
| E06-protocol | protocol | `e93a66b` | 2026-11-19 09:15 | `6418b42`, 16:33 | frozen head (A) vs LoRA r=8 (B), primary B−A, fallback grid, LCB and ARC transfer |
| E06-amendment-1 | amendment | `de1d528` | 2026-11-19 16:21 | `6418b42`, 16:33 | Laya 0.4.37 / revision e333cb7 (byte-identical model files) instead of 7b928d8; unspecified implementation choices |
| E07-protocol | protocol | `30aaf59` | 2026-11-20 02:13 | `7913c3c`, 10:21 | 2×2 {frozen, deep} × {423, full}; C1–C5; 3-of-5 rule; lr on seed-42 validation; release-candidate rule |
| E07-amendment-1 | amendment | `e888310` | 2026-11-20 07:06 | `7913c3c` | pre-run audit fixes (method and contrasts unchanged); private input transfer |
| E07-amendment-2 | amendment | `cef2a94` | 2026-11-20 07:15 | `7913c3c` | record of tests after the audit fixes |
| E07-amendment-3 | amendment | `fe76c2e` | 2026-11-20 07:26 | `7913c3c` | decision box: full fine-tuning, L40S, bf16, gc-threshold 2048, checkpoint for the ARC run |
| E07AB-protocol | protocol | `27e7dd7` | 2026-11-20 10:50 | `dae4bbc`, 11:16 | E07-A := D423; E07-B blend; primary B−A (after the E07 results, before any blend was computed) |
| E08-protocol | protocol | `780e0e0` | 2026-11-25 00:20 | `69f2fee`, 2026-12-04 19:53 | replication arm (tolerance 1.0) and fair arm; gte controls; primary Dataset-Avg; RouterDC/MODEL-SAT not re-run |
| E08-amendment-1 | amendment ("Değişiklik 1") | `cabfaa4` | 2026-11-28 00:20 | `69f2fee` | exact fast EmbedLLM path, Modal runner, four cuts, cap 20 USD |
| E08-amendment-2 | amendment ("Değişiklik 2") | `eca70a7` | 2026-12-04 15:14 | `69f2fee` | cap raised to 24 USD; NVIDIA L4 for both routers |

E01–E04 were exploratory and not preregistered. `scripts/verify_results.py` checks the SHA-256 of every file here and
that each protocol/amendment commit precedes its first results commit.

Post-hoc analyses decided after seeing results are labelled as such in the original records
(`thesis/experiments/07_deep_finetune_long_context/posthoc_analysis.py`, commit message "not preregistered").

Built by [`../tools/build_preregistration.py`](../tools/build_preregistration.py).
