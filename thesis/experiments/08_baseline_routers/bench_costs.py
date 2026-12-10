"""Per-record cost (USD) of every candidate, read from the local LLMRouterBench result files (``data/``).

GraphRouter is the only E08 router that uses cost: its graph edges carry [utility, cost (min-max normalized per
task), raw score] as features (adaptor ``_generate_router_data_csv``, ``multi_task_graph_router.split_data``). The
E07 input file has no costs, so this module reads them from the same result files the E06 loader read, chooses the
file per (dataset, split, model) with the benchmark loader's rule (latest filename timestamp among non-demo files),
and checks every record's score against the E07 outcome matrix. It also checks that every file lists its records in
ascending record index (``bench_bridge.baseline_records`` relies on that order).

Output (gitignored, ``inputs/e08_costs.npz``): cost [12,653 x 20] float64 in E07 frame order + the key columns.
``results/costs_manifest.json`` (committed) records the chosen files, their SHA-256 and the checks. Costs are not
private, but they stay next to the private input file and are rebuilt from ``data/``.
"""

import json
import re
from pathlib import Path

import numpy as np

from e08_common import COSTS, REPO_ROOT, file_sha256, save_npz

RESULTS_DIR = REPO_ROOT / "data" / "llmrouterbench" / "bench"
STAMP = re.compile(r"(\d{8})_(\d{6})\.json$")


def file_stamp(path):
    match = STAMP.search(path.name)
    return int(match.group(1) + match.group(2)) if match else int(path.stat().st_mtime)


def choose_file(dataset, split, model, root=RESULTS_DIR):
    """The benchmark loader's choice: among non-demo files of (dataset, split, model), the latest by filename stamp."""
    candidates = sorted((root / dataset / split / model).glob("*.json"), key=file_stamp, reverse=True)
    for path in candidates:
        with path.open(encoding="utf-8") as stream:
            doc = json.load(stream)
        if doc.get("demo", False):
            continue
        if (doc.get("dataset_name"), doc.get("split"), doc.get("model_name")) != (dataset, split, model):
            continue
        return path, doc, [p.name for p in candidates]
    raise FileNotFoundError(f"No non-demo result file for {dataset}/{split}/{model}")


def build_costs(frame, models, root=RESULTS_DIR, log=print):
    keys = list(zip(frame.dataset_id, frame.split, frame.record_index.astype(int)))
    position = {key: i for i, key in enumerate(keys)}
    labels = frame[list(models)].to_numpy(dtype=float)
    cost = np.full((len(frame), len(models)), np.nan)
    files, problems = [], []
    for dataset, split in sorted(set(zip(frame.dataset_id, frame.split))):
        for m, model in enumerate(models):
            path, doc, candidates = choose_file(dataset, split, model, root)
            indices = [int(r["index"]) for r in doc["records"]]
            ascending = all(a < b for a, b in zip(indices, indices[1:]))
            n_matched, score_mismatch = 0, 0
            for record in doc["records"]:
                row = position.get((dataset, split, int(record["index"])))
                if row is None:
                    continue
                n_matched += 1
                score = record.get("score")
                score = 0.0 if score is None else float(score)
                if score != labels[row, m]:
                    score_mismatch += 1
                value = record.get("cost")
                cost[row, m] = 0.0 if value is None else float(value)
            expected = sum(1 for d, s, _ in keys if d == dataset and s == split)
            if not ascending:
                problems.append(f"{path.name}: records not in ascending index order")
            if score_mismatch:
                problems.append(f"{path.name}: {score_mismatch} scores differ from the E07 outcome matrix")
            if n_matched != expected:
                problems.append(f"{path.name}: matched {n_matched} of {expected} records")
            files.append(dict(dataset=dataset, split=split, model=model,
                              path=path.relative_to(REPO_ROOT).as_posix(), sha256=file_sha256(path),
                              bytes=path.stat().st_size, candidates=candidates, ascending_index=ascending,
                              matched=n_matched, score_mismatch=score_mismatch))
            del doc
        log(f"costs: {dataset}/{split} done")
    if np.isnan(cost).any():
        problems.append(f"{int(np.isnan(cost).sum())} cost cells missing")
    if (cost < 0).any():
        problems.append("negative cost")
    return cost, files, problems


def write_costs(frame, models, cost, path=COSTS):
    save_npz(path, compressed=True, cost=cost, dataset_id=frame.dataset_id.to_numpy().astype(str),
             split=frame.split.to_numpy().astype(str), record_index=frame.record_index.to_numpy().astype(np.int64),
             models=np.asarray(models, dtype=str))
    return dict(file=Path(path).name, file_sha256=file_sha256(path), shape=list(cost.shape),
                cost_array_sha256=__import__("e08_common").array_sha256(cost))


def load_costs(frame, models, path=COSTS, manifest=None):
    with np.load(path, allow_pickle=False) as data:
        arrays = {k: data[k] for k in data.files}
    if list(arrays["models"]) != list(models):
        raise ValueError("Cost file models differ")
    for column in ("dataset_id", "split"):
        if not np.array_equal(arrays[column], frame[column].to_numpy().astype(str)):
            raise ValueError(f"Cost file {column} differs from the frame")
    if not np.array_equal(arrays["record_index"], frame.record_index.to_numpy().astype(np.int64)):
        raise ValueError("Cost file record_index differs from the frame")
    if manifest is not None and file_sha256(path) != manifest["output"]["file_sha256"]:
        raise ValueError("Cost file differs from results/costs_manifest.json")
    return arrays["cost"]
