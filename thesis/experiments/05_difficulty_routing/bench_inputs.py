"""Load exactly the E03 query universe and its published official split membership."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

EXPERIMENT = Path(__file__).resolve().parent
E03 = EXPERIMENT.parent / "03_benchmark_informed"
sys.path.insert(0, str(EXPERIMENT.parents[1]))

from shared.benchmark import KEY, SPLIT_SEEDS, candidate_models, load_config

LAYA_KEYS = E03 / "artifacts/e03_laya_types.csv"
SPLIT_RECORDS = E03 / "artifacts/per_query_scores.csv"


def _load_inputs(models):
    """Stream one result file at a time, discarding completions after each file."""
    config = load_config()
    root = Path(config["results_dir"])
    frame = pd.read_csv(LAYA_KEYS, usecols=KEY)
    key_index = pd.MultiIndex.from_frame(frame[KEY])
    if not key_index.is_unique:
        raise ValueError("Duplicate keys in E03 Laya cache")
    positions = {key: i for i, key in enumerate(key_index)}
    prompts = [None] * len(frame)
    for model in models:
        scores = np.full(len(frame), np.nan)
        for dataset in config["filters"]["datasets"]:
            # The benchmark keeps the latest non-demo file per dataset/split/model.
            for folder in sorted((root / dataset).glob("*/" + model)):
                for path in sorted(folder.glob("*.json"), reverse=True):
                    with path.open(encoding="utf-8") as stream:
                        run = json.load(stream)
                    if run.get("demo"):
                        continue
                    identity = dataset, folder.parent.name, model
                    if (run["dataset_name"], run["split"], run["model_name"]) != identity:
                        raise ValueError(f"Unexpected dataset, split or model in {path}")
                    for record in run["records"]:
                        key = dataset, run["split"], record["index"]
                        i = positions.get(key)
                        if i is None:
                            continue
                        if np.isfinite(scores[i]):
                            raise ValueError(f"Duplicate score for {key}, {model}")
                        score = record["score"]
                        scores[i] = 0.0 if score is None else float(score)
                        prompt = record["prompt"]
                        if not isinstance(prompt, str):
                            raise ValueError(f"Expected text input for {key}")
                        if prompts[i] is None:
                            prompts[i] = prompt
                        elif prompts[i] != prompt:
                            raise ValueError(f"Candidate prompts disagree for {key}")
                    break
        if not np.isfinite(scores).all():
            raise ValueError(f"Missing or invalid E03 query scores for {model}")
        frame[model] = scores
    frame["prompt"] = prompts
    return frame


def load_prompts():
    """Read input text from one candidate. load_frame verifies all candidates agree."""
    return _load_inputs(candidate_models()[:1])[[*KEY, "prompt"]]


def load_frame():
    return _load_inputs(candidate_models())


def load_test_masks(frame):
    """Reuse only the key columns of E03's persisted official splits."""
    saved = pd.read_csv(SPLIT_RECORDS, usecols=["seed", *KEY])
    if saved.duplicated(["seed", *KEY]).any() or set(saved.seed) != set(SPLIT_SEEDS):
        raise ValueError("Unexpected or duplicate E03 split membership")
    all_keys = pd.MultiIndex.from_frame(frame[KEY])
    if not all_keys.is_unique:
        raise ValueError("Duplicate query keys in evaluation frame")
    masks = {}
    for seed in SPLIT_SEEDS:
        test_keys = pd.MultiIndex.from_frame(saved.loc[saved.seed == seed, KEY])
        mask = all_keys.isin(test_keys)
        if int(mask.sum()) != len(test_keys):
            raise ValueError(f"Missing E03 test keys for seed {seed}")
        masks[seed] = mask
    return masks
