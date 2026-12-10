# Preregistered and secondary contrasts (five official splits)

Mean paired difference in percentage points; +/- = number of splits whose 95% paired-bootstrap interval lies above/below zero; robust = at least 3 of 5 splits in one direction. Re-run by `scripts/run_statistics.py`.

| Contrast | Sample Δ (pp) | +/- | robust | Dataset Δ (pp) | +/- | robust |
|---|---:|---:|---:|---:|---:|---:|
| E05 D-A | +0.56 | 2 / 0 | no | +0.78 | 1 / 0 | no |
| E06 B-A | +0.02 | 0 / 0 | no | +0.08 | 0 / 1 | no |
| C1 | +0.76 | 3 / 0 | positive | +1.11 | 2 / 0 | no |
| C2 | -0.22 | 0 / 1 | no | -0.05 | 0 / 0 | no |
| C3 | -0.86 | 0 / 2 | no | -1.03 | 0 / 2 | no |
| C4 | -0.18 | 1 / 1 | no | +0.03 | 1 / 0 | no |
| C5 | -0.10 | 1 / 1 | no | +0.09 | 1 / 0 | no |
| E07-B - E07-A | -0.04 | 1 / 0 | no | -0.62 | 1 / 1 | no |
| S1 E07-A - E06-B | +0.68 | 3 / 0 | positive | +1.05 | 0 / 0 | no |
| S2 E07-A - TF-IDF kNN | +1.47 | 4 / 0 | positive | +1.83 | 2 / 0 | no |
| S3 E07-A - Best Single | +4.06 | 5 / 0 | positive | +4.39 | 5 / 0 | positive |
| E07-A - Avengers (fair) | +0.42 | 1 / 0 | no | +0.66 | 1 / 0 | no |
| E07-A - EmbedLLM (fair) | +0.09 | 0 / 0 | no | +0.55 | 0 / 0 | no |
| E07-A - GraphRouter (fair) | +2.82 | 5 / 0 | positive | +2.70 | 4 / 0 | positive |
| E07-A - gte-kNN | +0.10 | 1 / 0 | no | +0.59 | 1 / 0 | no |
| E07-A - gte + head | +1.46 | 3 / 0 | positive | +1.57 | 2 / 0 | no |
| GraphRouter replication peak - fair | +1.11 | 4 / 0 | positive | +1.19 | 3 / 0 | positive |
| Avengers replication - fair | +0.13 | 0 / 0 | no | +0.31 | 1 / 0 | no |
| EmbedLLM replication peak - fair | -1.03 | 0 / 1 | no | -0.02 | 0 / 0 | no |
