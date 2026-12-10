"""Assembled views of the recorded per-query outputs, shared by the verification, statistics, table and figure code.

Every method's *score* on a test record is the recorded 0/1 correctness of the candidate it selected (or, for E05,
the mean over three option orders). Nothing here re-runs a router.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from . import records as R
from .bootstrap import direction, paired_ci
from .metrics import dataset_avg, mean_sd, per_dataset, robust

# Official-split score columns: label -> (table loader, column)
SOURCES = {
    # E07 comparison table (E07 eval, contains references and E06 routes too)
    "best_outer": ("e07c", "best_outer"), "best_fit": ("e07c", "best_fit"),
    "knn_prefix": ("e07c", "knn_prefix"), "knn_headtail": ("e07c", "knn_headtail"), "e05_hybrid": ("e07c", "e05_hybrid"),
    "E06_A_raw": ("e07c", "E06_A_raw"), "E06_B_raw": ("e07c", "E06_B_raw"),
    "E06_A_gate": ("e07c", "E06_A_gate"), "E06_B_gate": ("e07c", "E06_B_gate"),
    **{f"{arm}_{v}": ("e07c", f"{arm}_{v}") for arm in ("F423", "Ffull", "D423", "Dfull") for v in ("raw", "gate")},
    # E07-B table
    "E07B": ("e07b", "B_raw_score"), "E07B_A": ("e07b", "A_raw_score"), "oracle": ("e07b", "oracle_score"),
    "dataset_oracle_split": ("e07b", "dataset_oracle_score"), "E07B_E06_B_raw": ("e07b", "E06_B_raw_score"),
    "E07B_knn_prefix": ("e07b", "knn_prefix_score"), "E07B_best_outer": ("e07b", "best_outer_score"),
    # E08 table
    "E08_E07A": ("e08", "E07A_score"), "E08_best_outer": ("e08", "best_outer_score"),
    "fair_avengers": ("e08", "fair_avengers_score"), "fair_embedllm": ("e08", "fair_embedllm_score"),
    "fair_graphrouter": ("e08", "fair_graphrouter_score"), "ctrl_gte_knn": ("e08", "ctrl_gte_knn_score"),
    "ctrl_gte_head": ("e08", "ctrl_gte_head_score"),
    "rep_avengers:routed": ("e08", "rep_avengers:routed_score"),
    "rep_embedllm_d1024:peak": ("e08", "rep_embedllm_d1024:peak_score"),
    "rep_embedllm_d1024:last": ("e08", "rep_embedllm_d1024:last_score"),
    "rep_embedllm_d1024:peak_noisefree": ("e08", "rep_embedllm_d1024:peak_noisefree_score"),
    "rep_embedllm_d1024:last_noisefree": ("e08", "rep_embedllm_d1024:last_noisefree_score"),
    "rep_graphrouter:peak": ("e08", "rep_graphrouter:peak_score"),
    "rep_graphrouter:last": ("e08", "rep_graphrouter:last_score"),
    # E06 routes
    "E06_A_routes": ("e06", "A_raw_score"), "E06_B_routes": ("e06", "B_raw_score"),
    # random expected value (from the outcome matrix)
    "random_expected": ("rand", "random_expected"),
}

LOADERS = {"e07c": R.e07_comparison, "e07b": R.e07b_routes, "e08": R.e08_routes, "e06": R.e06_routes}


@lru_cache(maxsize=None)
def table(name: str) -> pd.DataFrame:
    if name == "rand":
        return random_table()
    return LOADERS[name]()


@lru_cache(maxsize=None)
def random_table() -> pd.DataFrame:
    """Expected accuracy of a uniform choice for every official/transfer test record (keys from the E07 table)."""
    keys = R.e07_routes()[["split_id", *R.KEY]].copy()
    m = R.outcome_matrix()
    models = R.candidate_models()
    m = m.assign(random_expected=m[models].astype(float).mean(axis=1))[[*R.KEY, "random_expected"]]
    out = keys.merge(m, on=R.KEY, how="left", validate="many_to_one")
    return out


def scores(label: str, split: str) -> tuple[np.ndarray, np.ndarray]:
    src, col = SOURCES[label]
    sub = R.split_frame(table(src), split)
    if col not in sub.columns:
        raise KeyError(f"{label}: column {col} not in {src}")
    vals = sub[col].astype(float).to_numpy()
    if np.isnan(vals).any():
        raise ValueError(f"{label}: missing values in split {split}")
    return vals, sub["dataset_id"].to_numpy()


@lru_cache(maxsize=None)
def split_metrics(label: str) -> dict:
    out = {}
    for s in (*R.OFFICIAL, *R.TRANSFER):
        try:
            v, d = scores(label, s)
        except (KeyError, ValueError):
            continue
        if len(v) == 0:
            continue
        out[s] = {"n": int(len(v)), "sample_avg": float(v.mean()), "dataset_avg": dataset_avg(v, d),
                  "per_dataset": per_dataset(v, d), "correct": float(v.sum())}
    return out


@lru_cache(maxsize=None)
def official(label: str) -> dict:
    m = split_metrics(label)
    s_mean, s_sd = mean_sd([m[s]["sample_avg"] for s in R.OFFICIAL])
    d_mean, d_sd = mean_sd([m[s]["dataset_avg"] for s in R.OFFICIAL])
    pdm = {d: float(np.mean([m[s]["per_dataset"][d] for s in R.OFFICIAL])) for d in R.DATASETS}
    return {"sample_avg_mean": s_mean, "sample_avg_sd": s_sd, "dataset_avg_mean": d_mean, "dataset_avg_sd": d_sd,
            "per_dataset": pdm}


def _pair_values(a: str, b: str, split: str):
    va, da = scores(a, split)
    vb, db = scores(b, split)
    if len(va) != len(vb) or not np.array_equal(da, db):
        raise ValueError(f"{a} and {b} are not aligned in split {split}")
    return va, vb, da


@lru_cache(maxsize=None)
def contrast(a: str, b: str, splits: tuple = R.OFFICIAL) -> dict:
    """Paired bootstrap per split (E06/E07/E08 algorithm) and the preregistered 3-of-5 summary."""
    per = {}
    for s in splits:
        va, vb, d = _pair_values(a, b, s)
        per[s] = paired_ci({"a": va, "b": vb}, d, {"a-b": ("a", "b")})["a-b"]
    out = {"per_split": per}
    for metric in ("sample", "dataset"):
        dirs = {s: direction(per[s][f"{metric}_ci95"]) for s in splits}
        pos = [s for s in splits if dirs[s] == "pos"]
        neg = [s for s in splits if dirs[s] == "neg"]
        out[metric] = {"mean_diff": float(np.mean([per[s][f"{metric}_diff"] for s in splits])),
                       "ci_pos": pos, "ci_neg": neg, "robust": robust(len(pos), len(neg))}
    return out


@lru_cache(maxsize=None)
def transfer_contrast(a: str, b: str, split: str) -> dict:
    va, vb, d = _pair_values(a, b, split)
    return paired_ci({"a": va, "b": vb}, d, {"a-b": ("a", "b")})["a-b"]


# --- outcome-matrix views --------------------------------------------------------------------------------------------

@lru_cache(maxsize=None)
def membership() -> pd.DataFrame:
    """Test records of each official split (keys from the recorded E07 routes)."""
    r = R.e07_routes()
    return r[r["split_id"].isin(R.OFFICIAL)][["split_id", *R.KEY]].copy()


@lru_cache(maxsize=None)
def model_split_dataset_accuracy() -> pd.DataFrame:
    """Accuracy of every candidate on every (official split, dataset) test cell."""
    models = R.candidate_models()
    m = membership().merge(R.outcome_matrix()[[*R.KEY, *models]], on=R.KEY, how="left", validate="many_to_one")
    if m[models].isna().any().any():
        raise ValueError("outcome matrix does not cover every test record")
    return m.groupby(["split_id", "dataset_id"])[models].mean()


def model_five_split_mean(model: str) -> dict:
    acc = model_split_dataset_accuracy()[model].unstack("dataset_id")
    return {d: float(acc[d].mean()) for d in R.DATASETS}


@lru_cache(maxsize=None)
def dataset_oracle_paper_definition() -> dict:
    """LLMRouterBench definition: per dataset, the candidate with the highest five-split mean accuracy."""
    acc = model_split_dataset_accuracy()
    five = acc.groupby("dataset_id").mean()
    return {d: float(five.loc[d].max()) for d in R.DATASETS}
