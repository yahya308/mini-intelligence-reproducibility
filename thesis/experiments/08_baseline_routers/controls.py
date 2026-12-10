"""E08 controls on the same frozen gte-Qwen2-7B-instruct embeddings (ours, not published routers).

* ``gte-kNN``: cosine similarity between a query and the fit records (float64), the k nearest fit records (ties at
  the k-th place broken by fit order), estimated success of each candidate = the neighbours' mean correctness, the
  candidate with the highest estimate (ties: the higher fit-set accuracy, then the lower candidate index: E05's
  ``select_models`` tie rule). k in {8, 16, 32, 64}, chosen on the seed-42 validation rows (Dataset-Avg; ties: the
  smaller k), then fixed for all runs.
* ``gte-head``: E06's 20-output success head (LayerNorm -> 128 -> GELU -> dropout 0.1 -> 20) trained by E06
  ``train.fit_arm("A", ...)`` unchanged (16 epochs, batch 128, AdamW lr 1e-3, weight decay 0.01, initial seed 42,
  batch order seed = the run's seed, the epoch with the lowest validation BCE) on the frozen gte embeddings instead
  of Laya's CLS. Raw routing (argmax of the 20 probabilities), as E07-A. CPU, deterministic.
Neighbours, cluster-free statistics and the head's weights use the fit rows only; validation rows only choose k / the
epoch; test rows are scored once.
"""

import numpy as np

KNN_K = (8, 16, 32, 64)


def knn_estimates(fit_emb, fit_labels, query_emb, k, batch=512):
    fit = np.asarray(fit_emb, dtype=np.float64)
    fit /= np.linalg.norm(fit, axis=1, keepdims=True)
    labels = np.asarray(fit_labels, dtype=np.float64)
    out = np.empty((len(query_emb), labels.shape[1]))
    k = min(int(k), len(fit))
    for start in range(0, len(query_emb), batch):
        q = np.asarray(query_emb[start:start + batch], dtype=np.float64)
        q /= np.linalg.norm(q, axis=1, keepdims=True)
        sims = q @ fit.T
        order = np.argsort(-sims, axis=1, kind="stable")[:, :k]
        out[start:start + len(q)] = labels[order].mean(axis=1)
    return out


def knn_choices(estimates, fit_labels):
    prior = np.asarray(fit_labels, dtype=np.float64).mean(axis=0)
    tied = np.isclose(estimates, estimates.max(axis=1, keepdims=True), rtol=0.0, atol=1e-10)
    return np.where(tied, prior, -np.inf).argmax(axis=1)


def knn_route(record_emb, labels, fit_rows, rows, k):
    est = knn_estimates(record_emb[fit_rows], labels[fit_rows], record_emb[rows], k)
    return knn_choices(est, labels[fit_rows]), est


def select_k(scores):
    """Highest validation Dataset-Avg; ties: the smaller k (preregistered)."""
    best = max(scores.values())
    return min(k for k, v in scores.items() if v == best)


def head_run(record_emb, labels, part, device="cpu"):
    """E06-A recipe on frozen gte embeddings. Returns (test choices, test probabilities, validation probabilities,
    E06's training record)."""
    import torch

    import train as e06_train  # E06 train.py (fit_arm, logits_for)

    if "06_model_success_prediction" not in (e06_train.__file__ or ""):
        raise ImportError(f"Imported the wrong train module: {e06_train.__file__}")
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True)
    fit, valid, test = part["fit"], part["valid"], part["test"]
    features = (torch.as_tensor(np.asarray(record_emb, dtype=np.float32), device=device),)
    model, val_p, training = e06_train.fit_arm("A", features, None, fit, valid, labels[fit], labels[valid],
                                               part["seed"])
    test_rows = torch.as_tensor(np.asarray(test), dtype=torch.long, device=device)
    test_p = torch.sigmoid(e06_train.logits_for(model, features, test_rows)).cpu().numpy()
    if test_p.shape != (len(test), labels.shape[1]) or not np.isfinite(test_p).all():
        raise ValueError("Invalid test probabilities")
    return test_p.argmax(axis=1), test_p.astype(np.float32), val_p.astype(np.float32), training
