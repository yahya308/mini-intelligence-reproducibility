"""E06 query universe, candidate outcomes and train/test row indices."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

EXPERIMENT = Path(__file__).resolve().parent
E05 = EXPERIMENT.parent / "05_difficulty_routing"
sys.path.append(str(E05))
from bench_inputs import (KEY, SPLIT_SEEDS, candidate_models, load_config, load_frame,
                          load_prompts as load_e05_prompts, load_test_masks)

FRESH_DATASET = "arcc"
TRANSFER_DATASET = "livecodebench"


def arc_frame(models, *, outcomes):
    """Keep the exact same ARC test population for every candidate; check labels before fitting."""
    directory = Path(load_config()["results_dir"]) / FRESH_DATASET / "test"
    base = None
    for model in models:
        paths = sorted((directory / model).glob("*.json"), reverse=True)
        for path in paths:
            with path.open(encoding="utf-8") as source:
                doc = json.load(source)
            if not doc.get("demo"):
                break
        else:
            raise FileNotFoundError(f"Missing ARC-Challenge test results for {model}")
        if (doc["dataset_name"], doc["split"], doc["model_name"]) != (FRESH_DATASET, "test", model):
            raise ValueError(f"Unexpected result identity at {path}")
        rows = doc["records"]
        current = pd.DataFrame({"record_index": [r["index"] for r in rows],
                                "prompt": [r["prompt"] for r in rows]}).set_index("record_index")
        if current.index.has_duplicates or current.empty or not current.prompt.map(lambda p: isinstance(p, str) and bool(p)).all():
            raise ValueError(f"Invalid ARC test query keys or text in {path}")
        if outcomes:
            scores = pd.Series([r["score"] for r in rows], index=current.index)
            if not scores.isin([0, 1]).all():
                raise ValueError(f"Missing or nonbinary ARC scores in {path}")
            current[model] = scores.astype(float)
        if base is None:
            base = current.sort_index()
        else:
            current = current.sort_index()
            if not current.prompt.equals(base.prompt):
                raise ValueError(f"ARC query IDs or prompt texts differ for {model}")
            if outcomes:
                base[model] = current[model]
    return base.reset_index().assign(dataset_id=FRESH_DATASET, split="test")


def load_prompts():
    arc = arc_frame(candidate_models()[:1], outcomes=False)
    return pd.concat([load_e05_prompts(), arc], ignore_index=True)[[*KEY, "prompt"]]


def build_splits(base, combined, masks):
    base_n = len(base)
    splits = {str(seed): (np.flatnonzero(~test), np.flatnonzero(test)) for seed, test in masks.items()}
    for dataset in (TRANSFER_DATASET, FRESH_DATASET):
        test = np.flatnonzero(combined.dataset_id.eq(dataset))
        held_prompts = set(combined.prompt.iloc[test])
        train = np.flatnonzero(~base.dataset_id.eq(dataset) & ~base.prompt.isin(held_prompts))
        if not len(test) or not len(train):
            raise ValueError(f"Empty transfer train or test slice for {dataset}")
        splits[dataset] = train, test
    for label, (train, test) in splits.items():
        if len(set(train) & set(test)) or np.any(train >= base_n):
            raise ValueError(f"Training population inconsistent in split {label}")
        if set(combined.prompt.iloc[train]).intersection(combined.prompt.iloc[test]):
            raise ValueError(f"Identical full prompts cross split {label}")
    return splits


def load_data():
    base = load_frame()
    models = candidate_models()
    if not np.isin(base[models].to_numpy(), [0, 1]).all():
        raise ValueError("Invalid binary scores in the E05 score matrix")
    combined = pd.concat([base, arc_frame(models, outcomes=True)], ignore_index=True)[[*KEY, "prompt", *models]]
    if combined.duplicated(KEY).any():
        raise ValueError("Duplicate E06 query key")
    return combined, build_splits(base, combined, load_test_masks(base))
