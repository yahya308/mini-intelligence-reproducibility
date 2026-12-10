"""Learn category/difficulty decisions using only the outer training questions."""

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

E03_DIR = Path(__file__).resolve().parents[1] / "03_benchmark_informed"
sys.path.insert(0, str(E03_DIR))
from e03_design import TYPES, choose, fit_table

LEVELS = ["easy", "medium", "hard"]
MIN_SUPPORT = 30
FOLDS = 5
# Strongest first, so an exact tie in aggregate CV wins chooses the simpler rule.
STRENGTHS = (np.inf, 300.0, 100.0, 30.0, 0.0)


@dataclass
class Cells:
    category_means: np.ndarray
    cell_means: np.ndarray
    counts: np.ndarray
    best_single: int


def fit_cells(scores, categories, difficulties):
    """Estimate train-only model scores at both levels of the table."""
    use = np.ones(len(scores), dtype=bool)
    category_means, _, _, best = fit_table(scores, categories, use, len(TYPES))
    group = categories.astype(int) * len(LEVELS) + difficulties
    means, counts, _, _ = fit_table(scores, group, use, len(TYPES) * len(LEVELS))
    shape = (len(TYPES), len(LEVELS))
    return Cells(category_means, means.reshape(*shape, -1), counts.reshape(shape), best)


def score_table(fit, strength):
    """Estimate every model's success probability after shrinking to its category mean."""
    category = fit.category_means[:, None, :]
    counts = fit.counts.astype(float)
    if np.isinf(strength):
        weight = np.zeros_like(counts)
    else:
        weight = np.divide(counts, counts + strength, out=np.zeros_like(counts),
                           where=counts >= MIN_SUPPORT)
    return category + weight[:, :, None] * (fit.cell_means - category)


def model_choices(fit, strength):
    return choose(score_table(fit, strength), fit.best_single)


def grouped_folds(prompts, seed):
    """Shuffle unique full prompts and keep duplicate texts in one validation fold."""
    groups, unique = pd.factorize(prompts, sort=False)
    if (groups < 0).any() or len(unique) < FOLDS:
        raise ValueError("Inner CV needs at least five distinct non-null prompts")
    shuffled = np.random.default_rng(seed).permutation(len(unique))
    assignment = np.empty(len(unique), dtype=int)
    assignment[shuffled] = np.arange(len(unique)) % FOLDS
    return assignment[groups]


def select_strength(scores, categories_by_order, difficulties_by_order, folds):
    """Pool held-out scores from all three orders and folds within this outer train split."""
    totals = np.zeros(len(STRENGTHS))
    for fold in range(FOLDS):
        fit_mask = folds != fold
        held = np.flatnonzero(~fit_mask)
        for cats, diffs in zip(categories_by_order, difficulties_by_order, strict=True):
            fit = fit_cells(scores[fit_mask], cats[fit_mask], diffs[fit_mask])
            for i, strength in enumerate(STRENGTHS):
                table = model_choices(fit, strength)
                choices = table[cats[held], diffs[held]]
                totals[i] += scores[held, choices].sum()
    means = totals / (len(scores) * len(categories_by_order))
    return STRENGTHS[totals.argmax()], means.tolist()
