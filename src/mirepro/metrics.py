"""Evaluation metrics, as defined in the paper (Sect. 3) and in the experiment code.

* Sample-Avg: accuracy over all test records of a split.
* Dataset-Avg: unweighted mean of the 15 per-dataset accuracies (LLMRouterBench "AvgAcc").
* Both are averaged over the five official splits and reported with the *population* standard deviation (ddof = 0).
* Gain@B: mean over datasets of (a_d - b_d) / b_d; Gap@O: mean over datasets of (o_d - a_d) / o_d, where a_d, b_d,
  o_d are five-split mean accuracies of the router, the global Best Single model and the per-query Oracle.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def sample_avg(scores) -> float:
    return float(np.mean(np.asarray(scores, dtype=float)))


def dataset_avg(scores, datasets) -> float:
    """Equal weight per dataset (same as ``thesis/shared/metrics.py::dataset_avg``)."""
    return float(pd.Series(np.asarray(scores, dtype=float)).groupby(np.asarray(datasets)).mean().mean())


def per_dataset(scores, datasets) -> dict[str, float]:
    s = pd.Series(np.asarray(scores, dtype=float)).groupby(np.asarray(datasets)).mean()
    return {str(k): float(v) for k, v in s.items()}


def mean_sd(values) -> tuple[float, float]:
    """Mean and population standard deviation (ddof = 0), the convention of all experiments."""
    v = np.asarray(values, dtype=float)
    return float(v.mean()), float(v.std(ddof=0))


def gain_at_b(router: dict, best: dict, datasets) -> float:
    return float(np.mean([(router[d] - best[d]) / best[d] for d in datasets]))


def gap_at_o(router: dict, oracle: dict, datasets) -> float:
    return float(np.mean([(oracle[d] - router[d]) / oracle[d] for d in datasets]))


def robust(pos: int, neg: int, minimum: int = 3) -> str:
    """Preregistered decision rule: robust if the 95% interval excludes zero in the same direction in >= 3 of 5 splits."""
    return "positive" if pos >= minimum else "negative" if neg >= minimum else "no"
