# Results (regenerated)

Machine-readable results recomputed from the per-query records under `thesis/`. Regenerate with
`python scripts/export_results.py`, `python scripts/run_statistics.py` and `python scripts/verify_results.py`.
All accuracies are percentages.

| Folder / file | Content | Producer |
|---|---|---|
| `aggregate/official_split_means.csv` | every method: five-split mean and population SD of Dataset-Avg and Sample-Avg, Gain@B, Gap@O | `scripts/export_results.py` |
| `per_split/split_metrics.csv` | every method and official split: n, correct, Sample-Avg, Dataset-Avg | `scripts/export_results.py` |
| `per_dataset/five_split_per_dataset_accuracy.csv` | every method and dataset: five-split mean accuracy; Dataset Oracle (benchmark definition) | `scripts/export_results.py` |
| `transfer/transfer_accuracy.csv` | LiveCodeBench and ARC-Challenge transfer accuracy (methods with transfer runs) | `scripts/export_results.py` |
| `contrasts/all_stored_intervals_rerun.csv` | every stored paired interval (E05–E08, 837), recomputed, with the stored value and the difference | `scripts/run_statistics.py` |
| `contrasts/preregistered_contrasts.csv` | the contrasts reported in the manuscript: mean difference, split counts, robustness verdict, per-split intervals | `scripts/run_statistics.py` |
| `verification/verification_report.{md,json}` | outcome of every integrity, consistency and manuscript-number check | `scripts/verify_results.py` |
| `predictions/` | not a copy: the per-query routes and probabilities are the original files listed in `predictions/README.md` | — |

Method keys (`D423_raw` = E07-A, `fair_*` = E08 fair arm, `ctrl_*` = E08 controls, `rep_*` = E08 replication arm,
`best_outer` = Best Single, …) are described in `aggregate/official_split_means.csv`.
