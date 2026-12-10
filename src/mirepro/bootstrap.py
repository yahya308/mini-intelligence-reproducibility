"""Paired bootstrap used for every preregistered contrast of E06, E07, E07-B and E08.

This is a line-by-line port of ``thesis/experiments/06_model_success_prediction/evaluate.py::paired_comparisons`` as
generalised in ``thesis/experiments/07_deep_finetune_long_context/scoring.py::paired_ci`` (and re-used unchanged by
``thesis/experiments/08_baseline_routers/scoring_e08.py``). It is reproduced here so that the statistics can be re-run
with numpy only; ``tests/test_bootstrap_port.py`` checks it against the original function when that function's
dependencies are installed, and ``scripts/run_statistics.py`` checks it against every stored interval.

Algorithm (per split): ``B = 2000`` resamples, ``numpy.random.default_rng(0)``. Sample-Avg: test records are
resampled with replacement via multinomial counts in blocks of 100. Dataset-Avg: records are resampled within each
dataset (datasets in ``numpy.unique`` order) and the per-dataset means are averaged with equal weight. The 95%
interval is the 2.5th-97.5th percentile of the resampled differences. Because the counts do not depend on the
values, resampling one contrast at a time gives exactly the same interval as resampling many contrasts jointly.

E01-E05 used a different (index-based) resampler, ``thesis/shared/metrics.py::paired_bootstrap``; see
``bootstrap_indices`` below.
"""

from __future__ import annotations

import numpy as np

BOOTSTRAP_SAMPLES = 2000
BOOTSTRAP_SEED = 0


def paired_ci(values: dict, datasets, pairs: dict, samples: int = BOOTSTRAP_SAMPLES, seed: int = BOOTSTRAP_SEED):
    names = list(pairs)
    diff = np.column_stack([np.asarray(values[a], dtype=float) - np.asarray(values[b], dtype=float)
                            for a, b in pairs.values()])
    datasets = np.asarray(datasets)
    groups = [diff[datasets == ds] for ds in np.unique(datasets)]

    def bootstrap(groups):
        rng = np.random.default_rng(seed)
        draws = np.zeros((samples, len(names)))
        for group in groups:
            n = len(group)
            for offset in range(0, samples, 100):
                block = draws[offset:offset + 100]
                counts = rng.multinomial(n, np.full(n, 1 / n), size=len(block))
                block += counts @ group / (n * len(groups))
        return np.percentile(draws, [2.5, 97.5], axis=0)

    micro = bootstrap([diff])
    macro = micro if len(groups) == 1 else bootstrap(groups)
    micro_mean = diff.mean(axis=0)
    macro_mean = np.mean([group.mean(axis=0) for group in groups], axis=0)
    return {name: {"sample_diff": float(micro_mean[i]), "sample_ci95": micro[:, i].tolist(),
                   "dataset_diff": float(macro_mean[i]), "dataset_ci95": macro[:, i].tolist()}
            for i, name in enumerate(names)}


def bootstrap_indices(a, b, samples: int = BOOTSTRAP_SAMPLES, seed: int = BOOTSTRAP_SEED) -> dict:
    """Port of ``thesis/shared/metrics.py::paired_bootstrap`` (E02-E05; Sample-Avg only)."""
    rng = np.random.default_rng(seed)
    diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    means = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(samples)]
    low, high = np.percentile(means, [2.5, 97.5])
    return {"mean": float(diff.mean()), "ci95": [float(low), float(high)]}


def direction(ci) -> str:
    return "pos" if ci[0] > 0 else "neg" if ci[1] < 0 else "none"
