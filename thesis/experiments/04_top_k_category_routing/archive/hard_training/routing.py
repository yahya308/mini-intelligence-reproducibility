"""Select models using the normalized weights of the top LAYA categories."""

import numpy as np


def rank_categories(scores, first, option_positions):
    """Break rounded ties using LAYA's recorded winner, then presentation order."""
    if not np.isfinite(scores).all() or (scores < 0).any():
        raise ValueError("LAYA category scores must be finite and nonnegative")

    rows = np.arange(len(scores))
    maxima = scores.max(axis=1)
    if (maxima <= 0).any() or (scores[rows, first] != maxima).any():
        raise ValueError("Each recorded LAYA winner must have a positive maximal score")

    tie_order = np.broadcast_to(option_positions, scores.shape).copy()
    tie_order[rows, first] = -1
    return np.lexsort((tie_order, -scores), axis=1)


def top_k_weights(scores, ranked, k):
    """Keep the k strongest categories and give them a total weight of one."""
    kept = ranked[:, :k]
    weights = np.take_along_axis(scores, kept, axis=1)
    weights /= weights.sum(axis=1, keepdims=True)

    result = np.zeros_like(scores)
    np.put_along_axis(result, kept, weights, axis=1)
    return result
