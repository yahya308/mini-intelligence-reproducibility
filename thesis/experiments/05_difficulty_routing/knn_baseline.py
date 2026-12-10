"""Evaluate a fixed lexical routing baseline on both E05 input representations."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from huggingface_hub import hf_hub_download
from sklearn.feature_extraction.text import TfidfVectorizer
from tokenizers import Tokenizer

from bench_inputs import EXPERIMENT, KEY, candidate_models, load_frame, load_test_masks
from shared.metrics import dataset_avg, paired_bootstrap

TOKENIZER_REVISION = "7b928d828b7b0e022f929d9bd2e44165aa270148"
K = 32


def load_tokenizer():
    path = hf_hub_download(
        "convaiinnovations/laya", "tokenizer/tokenizer.json",
        revision=TOKENIZER_REVISION, local_files_only=True,
    )
    tokenizer = Tokenizer.from_file(path)
    tokenizer.no_padding()
    tokenizer.no_truncation()
    return tokenizer


def prepare_texts(prompts, tokenizer):
    """Return raw text spans corresponding to the same token budgets as Laya."""
    inputs = {"prefix": [], "head_tail": []}
    for start in range(0, len(prompts), 256):
        batch = [prompt.replace("[MASK]", " ") for prompt in prompts[start:start + 256]]
        for prompt, encoded in zip(batch, tokenizer.encode_batch(batch, add_special_tokens=False)):
            prefix = head_tail = prompt
            if len(encoded.ids) > 423:
                offsets = encoded.offsets
                prefix = prompt[:offsets[422][1]]
                head_tail = prompt[:offsets[210][1]] + " " + prompt[offsets[-212][0]:]
            inputs["prefix"].append(prefix)
            inputs["head_tail"].append(head_tail)
    return inputs


def _weighted_scores(train_texts, train_scores, test_texts):
    """Compute score sums and total neighbor weights with bounded memory use."""
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, dtype=np.float32)
    reference = vectorizer.fit_transform(train_texts).T
    queries = vectorizer.transform(test_texts)
    estimates = np.empty((len(test_texts), train_scores.shape[1]))
    totals = np.empty(len(test_texts))
    k = min(K, len(train_texts))
    for start in range(0, len(test_texts), 96):
        similarity = (queries[start:start + 96] @ reference).toarray()
        for i, row in enumerate(similarity, start=start):
            threshold = np.partition(row, len(row) - k)[-k]
            closer = np.flatnonzero(row > threshold)
            # Exact ties at the cutoff are ordered by the stable training-query order.
            tied = np.flatnonzero(row == threshold)[:k - len(closer)]
            neighbors = np.concatenate([closer, tied])
            estimates[i] = row[neighbors] @ train_scores[neighbors]
            totals[i] = row[neighbors].sum(dtype=np.float64)
    return estimates, totals


def neighbor_scores(train_texts, train_scores, test_texts):
    """Similarity-weighted model success estimates; no overlap uses training priors."""
    estimates, totals = _weighted_scores(train_texts, train_scores, test_texts)
    no_match = totals == 0
    estimates[no_match] = train_scores.mean(axis=0)
    totals[no_match] = 1
    return estimates / totals[:, None]


def select_models(train_texts, train_scores, test_texts):
    estimates, _ = _weighted_scores(train_texts, train_scores, test_texts)
    prior = train_scores.mean(axis=0)
    tied = np.isclose(estimates, estimates.max(axis=1, keepdims=True), rtol=0., atol=1e-10)
    return np.where(tied, prior, -np.inf).argmax(axis=1)


def _e04_baseline(frame, scores, models):
    """Verify E04-A against the raw matrix and aggregate its three orders per query."""
    path = EXPERIMENT.parent / "04_top_k_category_routing/artifacts/test_routes.csv"
    routes = pd.read_csv(path, usecols=["seed", "option_order", *KEY, "E04-A_model", "E04-A_score"])
    if routes.duplicated(["seed", "option_order", *KEY]).any():
        raise ValueError("Duplicate E04 route")
    positions = pd.MultiIndex.from_frame(frame[KEY]).get_indexer(pd.MultiIndex.from_frame(routes[KEY]))
    choices = pd.Index(models).get_indexer(routes["E04-A_model"])
    if (positions < 0).any() or (choices < 0).any():
        raise ValueError("Unknown E04 query or model")
    if not np.array_equal(scores[positions, choices], routes["E04-A_score"]):
        raise ValueError("The current benchmark scores do not reproduce E04-A")
    groups = routes.groupby(["seed", *KEY])["E04-A_score"]
    if (groups.size() != 3).any():
        raise ValueError("Expected three option orders per E04 query")
    return groups.mean()


def main():
    frame = load_frame()
    models = candidate_models()
    scores = frame[models].to_numpy()
    inputs = prepare_texts(frame.prompt.tolist(), load_tokenizer())
    e04 = _e04_baseline(frame, scores, models)
    routes = []
    per_seed = {}
    for seed, test in load_test_masks(frame).items():
        train = np.flatnonzero(~test)
        test_rows = np.flatnonzero(test)
        datasets = frame.loc[test, "dataset_id"]
        results = frame.loc[test, KEY].copy()
        results.insert(0, "seed", seed)
        e04_scores = e04.reindex(pd.MultiIndex.from_frame(results[["seed", *KEY]])).to_numpy()
        if not np.isfinite(e04_scores).all():
            raise ValueError(f"Missing E04 comparison query for seed {seed}")
        per_seed[seed] = {}
        for method, texts in inputs.items():
            selected = select_models([texts[i] for i in train], scores[train], [texts[i] for i in test_rows])
            achieved = scores[test_rows, selected]
            results[f"{method}_model"] = np.asarray(models)[selected]
            results[f"{method}_score"] = achieved
            per_seed[seed][method] = {
                "sample_avg": float(achieved.mean()),
                "dataset_avg": dataset_avg(achieved, datasets),
                "paired_sample_diff_vs_e04a": paired_bootstrap(achieved, e04_scores),
            }
        per_seed[seed]["head_tail_minus_prefix"] = paired_bootstrap(results.head_tail_score, results.prefix_score)
        routes.append(results)
        print(f"Seed {seed} prefix={results.prefix_score.mean():.6f}, head_tail={results.head_tail_score.mean():.6f}", flush=True)

    means = {
        method: {
            metric: float(np.mean([result[method][metric] for result in per_seed.values()]))
            for metric in ("sample_avg", "dataset_avg")
        }
        for method in inputs
    }
    summary = {
        "tokenizer_revision": TOKENIZER_REVISION,
        "k": K, "ngram_range": [1, 2], "min_df": 2, "sublinear_tf": True,
        "metric": "cosine", "weights": "cosine similarity", "sklearn_version": sklearn.__version__,
        "test_split_per_seed": per_seed, "test_split_mean_over_seeds": means,
    }
    result_dir = EXPERIMENT / "results"
    artifact_dir = EXPERIMENT / "artifacts"
    result_dir.mkdir(exist_ok=True)
    artifact_dir.mkdir(exist_ok=True)
    (result_dir / "knn_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    pd.concat(routes, ignore_index=True).to_csv(artifact_dir / "knn_scores.csv", index=False, lineterminator="\n")
    print(json.dumps(means, indent=2))


if __name__ == "__main__":
    main()
