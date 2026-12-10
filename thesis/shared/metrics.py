"""Puanlama icin ortak yardimcilar (E03 ve sonrasi).

Tanimlar E01 ve E02 ile ayni: Best Single ve Dataset Oracle, degerlendirilen
kumenin kendi icinde secilir.
"""

import numpy as np
import pandas as pd

BOOTSTRAP_SAMPLES = 2000
BOOTSTRAP_SEED = 0


def dataset_avg(values, datasets):
    """Her dataset ayni agirlikta: once dataset ortalamalari, sonra onlarin ortalamasi."""
    return float(pd.Series(values).groupby(np.asarray(datasets)).mean().mean())


def reference_scores(S, datasets):
    """Bir degerlendirme kumesi icin referans yontemlerin sorgu bazli skorlari."""
    datasets = np.asarray(datasets)
    best = int(S.mean(axis=0).argmax())

    dataset_oracle = np.empty(len(S))
    for d in np.unique(datasets):
        rows = datasets == d
        dataset_oracle[rows] = S[rows, S[rows].mean(axis=0).argmax()]

    scores = {
        "random_expected": S.mean(axis=1),
        "best_single": S[:, best],
        "dataset_oracle": dataset_oracle,
        "query_oracle": S.max(axis=1),
    }

    return scores, best


def paired_bootstrap(a, b, samples=BOOTSTRAP_SAMPLES, seed=BOOTSTRAP_SEED):
    """a - b ortalama farki ve %95 guven araligi (sorgular yeniden orneklenir)."""
    rng = np.random.default_rng(seed)
    diff = np.asarray(a) - np.asarray(b)
    means = [
        diff[rng.integers(0, len(diff), len(diff))].mean()
        for _ in range(samples)
    ]
    low, high = np.percentile(means, [2.5, 97.5])

    return {"mean": float(diff.mean()), "ci95": [float(low), float(high)]}


def pct(x):
    return f"{x * 100:.2f}"


def markdown_table(headers, rows):
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(["---"] + ["---:"] * (len(headers) - 1)) + "|",
    ]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]

    return "\n".join(lines)
