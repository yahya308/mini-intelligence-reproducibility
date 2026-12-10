"""E07-B: E07-A (D423) blended with E05's TF-IDF kNN. Pure functions (README "E07-A ve E07-B", 20 Kasım 2026).

p_B = w * p_A + (1 - w) * p_kNN for each of the 20 candidates; the query goes to the highest p_B. Scores within
1e-10 of the row maximum tie and go to the candidate with the highest mean success in the kNN neighbour pool, then
the first index: E05 ``knn_baseline.select_models``'s rule. w is chosen per run on the inner validation rows.

The kNN estimate is E05's, computed by E05's own functions (``neighbor_scores``, ``select_models``); only the
neighbour pool changes (primary: the run's fit rows). ``knn_neighbors`` mirrors E05's neighbour search to expose
the neighbour row indices for the leakage assertion; ``check_knn_mirror`` requires its estimates to equal E05's
bit for bit, so the indices it reports are the ones E05's function used.
"""

import contextlib
import sys

import numpy as np
import pandas as pd

from pipeline import E05, index_sha256

if str(E05) not in sys.path:
    sys.path.append(str(E05))

W_GRID = tuple(i / 10 for i in range(11))
TIE_ATOL = 1e-10  # E05 knn_baseline.select_models
K_PRIMARY = 32
K_SENSITIVITY = (8, 16, 64)
QUERY_BLOCK = 96  # E05 _weighted_scores processes 96 queries per similarity block


# --------------------------------------------------------------------------------------------- blend and routing

def blend(p_a, p_knn, w):
    """w * p_A + (1 - w) * p_kNN in float64; w = 1 returns p_A and w = 0 returns p_kNN exactly."""
    p_a = np.asarray(p_a, dtype=np.float64)
    p_knn = np.asarray(p_knn, dtype=np.float64)
    if p_a.shape != p_knn.shape:
        raise ValueError(f"Probability shapes differ: {p_a.shape} vs {p_knn.shape}")
    if not 0.0 <= w <= 1.0:
        raise ValueError(f"w outside [0, 1]: {w}")
    return w * p_a + (1.0 - w) * p_knn


def route(scores, prior):
    """Highest score; scores within TIE_ATOL of the row maximum tie and go to the highest ``prior`` (then the first
    index). Same expression as E05 knn_baseline.select_models."""
    scores = np.asarray(scores, dtype=np.float64)
    tied = np.isclose(scores, scores.max(axis=1, keepdims=True), rtol=0.0, atol=TIE_ATOL)
    return np.where(tied, np.asarray(prior, dtype=np.float64), -np.inf).argmax(axis=1)


def outcomes(choices, labels):
    labels = np.asarray(labels)
    return labels[np.arange(len(choices)), np.asarray(choices)]


def successes(choices, labels):
    return int(outcomes(choices, labels).sum())


def largest_among(grid, values, best):
    """The largest grid value whose entry equals ``best`` (ties go to the larger w)."""
    return max(w for w, v in zip(grid, values) if v == best)


def select_w(p_a, p_knn, labels, prior, grid=W_GRID):
    """Primary rule: highest routed validation successes; ties go to the larger w."""
    totals = [successes(route(blend(p_a, p_knn, w), prior), labels) for w in grid]
    return largest_among(grid, totals, max(totals)), totals


def mean_bce(probabilities, labels):
    """E06 evaluate.probability_metrics log loss (mean over rows x 20, clipped at 1e-12)."""
    from evaluate import probability_metrics  # E06

    return probability_metrics(np.asarray(probabilities, dtype=np.float64), np.asarray(labels))["log_loss"]


def select_w_bce(p_a, p_knn, labels, grid=W_GRID):
    """Secondary (a): lowest validation BCE; ties go to the larger w."""
    losses = [mean_bce(blend(p_a, p_knn, w), labels) for w in grid]
    return largest_among(grid, losses, min(losses)), losses


def gate(probabilities, raw, best, threshold):
    """E06 gated fallback on top of a raw choice: fall back to ``best`` when p[raw] - p[best] < threshold."""
    probabilities = np.asarray(probabilities, dtype=np.float64)
    raw = np.asarray(raw)
    gains = probabilities[np.arange(len(raw)), raw] - probabilities[:, best]
    fallback = gains < threshold
    return np.where(fallback, best, raw), fallback


def select_threshold(probabilities, raw, labels, best):
    """E06 train.select_threshold over E06's grid with the blend's raw choice; ties go to the larger threshold
    (E06's grid is descending and np.argmax keeps the first maximum)."""
    from train import THRESHOLDS  # E06

    totals = [successes(gate(probabilities, raw, best, t)[0], labels) for t in THRESHOLDS]
    return THRESHOLDS[int(np.argmax(totals))], totals


# --------------------------------------------------------------------------------------------- kNN (E05)

@contextlib.contextmanager
def knn_k(k):
    """Run E05's kNN with ``k`` neighbours (E05 reads its module constant K)."""
    import knn_baseline  # E05

    old = knn_baseline.K
    knn_baseline.K = int(k)
    try:
        yield knn_baseline
    finally:
        knn_baseline.K = old


def _texts(texts, rows):
    return [texts[i] for i in rows]


def knn_estimates(texts, labels, pool, queries, k=K_PRIMARY):
    """E05 knn_baseline.neighbor_scores: similarity-weighted mean success of the k nearest pool rows (TF-IDF fit on
    the pool only). ``labels`` are cast to float64 as in E05 (0/1 values, exact)."""
    pool, queries = np.asarray(pool), np.asarray(queries)
    y = np.asarray(labels, dtype=np.float64)
    with knn_k(k) as knn:
        return knn.neighbor_scores(_texts(texts, pool), y[pool], _texts(texts, queries))


def knn_select(texts, labels, pool, queries, k=K_PRIMARY):
    """E05 knn_baseline.select_models (kNN-only routing) with the given pool."""
    pool, queries = np.asarray(pool), np.asarray(queries)
    y = np.asarray(labels, dtype=np.float64)
    with knn_k(k) as knn:
        return knn.select_models(_texts(texts, pool), y[pool], _texts(texts, queries))


def pool_prior(labels, pool):
    """Mean success of each candidate in the neighbour pool (E05's tie-break prior)."""
    return np.asarray(labels, dtype=np.float64)[np.asarray(pool)].mean(axis=0)


def knn_neighbors(texts, labels, pool, queries, ks=(K_PRIMARY,)):
    """Mirror of E05 ``_weighted_scores`` + ``neighbor_scores`` that also returns the neighbours.

    Returns {k: (neighbour rows (n_queries, min(k, n_pool)) as global row indices, normalized estimates)}.
    Same vectorizer settings, same 96-query similarity blocks and the same per-row arithmetic as E05."""
    from sklearn.feature_extraction.text import TfidfVectorizer

    pool, queries = np.asarray(pool), np.asarray(queries)
    y = np.asarray(labels, dtype=np.float64)[pool]
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, dtype=np.float32)
    reference = vectorizer.fit_transform(_texts(texts, pool)).T
    matrix = vectorizer.transform(_texts(texts, queries))
    prior = y.mean(axis=0)
    out = {}
    for k in ks:
        kk = min(int(k), len(pool))
        out[k] = (np.empty((len(queries), kk), dtype=np.int64), np.empty((len(queries), y.shape[1])))
    for start in range(0, len(queries), QUERY_BLOCK):
        similarity = (matrix[start:start + QUERY_BLOCK] @ reference).toarray()
        for i, row in enumerate(similarity, start=start):
            for k in ks:
                kk = min(int(k), len(pool))
                threshold = np.partition(row, len(row) - kk)[-kk]
                closer = np.flatnonzero(row > threshold)
                tied = np.flatnonzero(row == threshold)[:kk - len(closer)]
                neighbors = np.concatenate([closer, tied])
                estimate = row[neighbors] @ y[neighbors]
                total = row[neighbors].sum(dtype=np.float64)
                if total == 0:
                    estimate, total = prior, 1
                out[k][0][i] = pool[neighbors]
                out[k][1][i] = estimate / total
    return out


def assert_no_leakage(neighbors, allowed, queries):
    """Every neighbour must be an ``allowed`` (pool) row and none may be a query row."""
    neighbors = np.asarray(neighbors)
    outside = ~np.isin(neighbors, np.asarray(allowed))
    if outside.any():
        raise AssertionError(f"{int(outside.sum())} neighbour indices lie outside the allowed pool")
    if np.isin(neighbors, np.asarray(queries)).any():
        raise AssertionError("A query row is its own (or another query's) neighbour")
    return True


def check_knn_mirror(mirror_estimates, e05_estimates):
    """The mirror must reproduce E05's estimates bit for bit (so its neighbour indices are E05's)."""
    if not np.array_equal(np.asarray(mirror_estimates), np.asarray(e05_estimates)):
        diff = np.abs(np.asarray(mirror_estimates) - np.asarray(e05_estimates)).max()
        raise AssertionError(f"kNN mirror differs from E05 neighbor_scores (max abs diff {diff:.3g})")
    return True


# --------------------------------------------------------------------------------------------- rows

def key_positions(source_keys, wanted_keys, key):
    """Position of each wanted key in ``source_keys`` (both DataFrames with the ``key`` columns); every key must
    exist exactly once in the source."""
    source = pd.MultiIndex.from_frame(source_keys[list(key)].reset_index(drop=True))
    wanted = pd.MultiIndex.from_frame(wanted_keys[list(key)].reset_index(drop=True))
    if not source.is_unique or not wanted.is_unique:
        raise ValueError("Duplicate keys")
    take = source.get_indexer(wanted)
    if (take < 0).any():
        raise ValueError(f"{int((take < 0).sum())} keys are missing from the source")
    return take


def check_cache_rows(cache, part, record):
    """A run's cached validation/test rows must be the partition E06/E07 reconstruct and the run record's."""
    checks = {
        "valid_rows_equal_inner_partition": bool(np.array_equal(cache["valid_rows"], part["valid"])),
        "test_rows_equal_split": bool(np.array_equal(cache["test_rows"], part["test"])),
        "valid_index_sha256_equal_record": index_sha256(cache["valid_rows"]) == record["valid_index_sha256"],
        "test_index_sha256_equal_record": index_sha256(cache["test_rows"]) == record["test_index_sha256"],
        "fit_index_sha256_equal_record": index_sha256(part["fit"]) == record["fit_index_sha256"],
        "counts_equal_record": (len(part["fit"]), len(cache["valid_rows"]), len(cache["test_rows"]))
        == (record["n_fit"], record["n_validation"], record["n_test"]),
        "shapes": cache["valid_probabilities"].shape == (len(cache["valid_rows"]), 20)
        and cache["test_probabilities"].shape == (len(cache["test_rows"]), 20),
    }
    failed = [name for name, ok in checks.items() if not ok]
    if failed:
        raise ValueError(f"Cached rows differ from the reconstructed partition: {failed}")
    return checks


# --------------------------------------------------------------------------------------------- analyses

def _mean(values, mask):
    return float(values[mask].mean()) if mask.any() else None


def agreement(choice_a, choice_knn, choice_b, labels):
    """How often A and kNN pick the same model, accuracy when they agree and disagree, and what B does when
    they disagree (follows A's model, kNN's model or a third model)."""
    choice_a, choice_knn, choice_b = map(np.asarray, (choice_a, choice_knn, choice_b))
    sa, sk, sb = (outcomes(c, labels).astype(float) for c in (choice_a, choice_knn, choice_b))
    agree = choice_a == choice_knn
    disagree = ~agree
    follows_a = disagree & (choice_b == choice_a)
    follows_knn = disagree & (choice_b == choice_knn)
    other = disagree & ~follows_a & ~follows_knn
    return {
        "n": int(len(choice_a)), "n_agree": int(agree.sum()), "agree_rate": float(agree.mean()),
        "acc_when_agree": _mean(sa, agree), "b_same_when_agree": int((agree & (choice_b == choice_a)).sum()),
        "n_disagree": int(disagree.sum()),
        "acc_a_when_disagree": _mean(sa, disagree), "acc_knn_when_disagree": _mean(sk, disagree),
        "acc_b_when_disagree": _mean(sb, disagree),
        "b_follows_a": int(follows_a.sum()), "b_follows_knn": int(follows_knn.sum()), "b_other": int(other.sum()),
        "acc_b_follows_a": _mean(sb, follows_a), "acc_b_follows_knn": _mean(sb, follows_knn),
        "acc_b_other": _mean(sb, other),
        "disagree_a_right_knn_wrong": int((disagree & (sa > sk)).sum()),
        "disagree_knn_right_a_wrong": int((disagree & (sk > sa)).sum()),
        "disagree_both_right": int((disagree & (sa == 1) & (sk == 1)).sum()),
        "disagree_both_wrong": int((disagree & (sa == 0) & (sk == 0)).sum()),
    }
