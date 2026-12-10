"""Fit category-model tables and route using normalized LAYA weights."""

import numpy as np


def rank_categories(scores, first, option_positions):
    """Break rounded ties using LAYA's recorded winner, then presentation order."""
    if not np.isfinite(scores).all() or (scores < 0).any():
        raise ValueError("LAYA category scores must be finite and nonnegative")

    rows = np.arange(len(scores))
    if (scores[rows, first] != scores.max(axis=1)).any():
        raise ValueError("Each recorded LAYA winner must have a maximal score")

    tie_order = np.broadcast_to(option_positions, scores.shape).copy()
    tie_order[rows, first] = -1
    return np.lexsort((tie_order, -scores), axis=1)


def top_k_weights(scores, ranked, k):
    """Normalize the top k scores, falling back to the recorded winner for all zeros."""
    if not 1 <= k <= scores.shape[1]:
        raise ValueError("k must be between 1 and the number of categories")

    kept = ranked[:, :k]
    weights = np.take_along_axis(scores, kept, axis=1).astype(float)
    weights[weights[:, 0] == 0, 0] = 1.0
    weights /= weights.sum(axis=1, keepdims=True)

    result = np.zeros(scores.shape, dtype=float)
    np.put_along_axis(result, kept, weights, axis=1)
    return result


def fit_weighted_table(train_scores, train_weights):
    """Compute per-category means from training rows, using training means for empty rows."""
    support = train_weights.sum(axis=0)
    table = np.broadcast_to(train_scores.mean(axis=0), (len(support), train_scores.shape[1])).copy()
    np.divide(train_weights.T @ train_scores, support[:, None], out=table, where=support[:, None] > 0)
    return table, support
