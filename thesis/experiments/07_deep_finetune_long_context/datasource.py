"""E07 input context: the E06 query universe, the 20 outcomes and the seven E06 runs' row indices.

Two sources give the same context:

* ``bench``: E06 ``data.load_data()`` over the local LLMRouterBench result files (the ``data/`` folder), then E06
  ``train.inner_partition`` for the fit/validation partition of every run.
* an export file written by ``export_inputs.py`` (keys, prompts, 20 outcomes, every run's train/test/fit/validation
  indices) for machines without ``data/``. Its fit/validation indices are recomputed with E06's ``inner_partition``
  from the file's own prompts and must match.

Both are checked against what E06 recorded: the key hash (``features_info.json`` ``keys_sha256``), the float32
outcome matrix hash (``training_info.json`` ``score_matrix_sha256``) and every run's fit, validation and test index
hashes and Best Single models (``training_info.json`` ``per_split``).
"""

import hashlib
import json
import lzma
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from pipeline import E06, SPLIT_ORDER, file_sha256, index_sha256

EXPORT_FORMAT = "e07-inputs/1"


@dataclass
class Context:
    frame: pd.DataFrame  # KEY + prompt + 20 model columns (float64 0/1), E06 row order
    models: list
    splits: dict  # label -> (train, test), E06 data.build_splits
    parts: dict  # label -> dict(seed, train, test, fit, valid)
    source: dict = field(default_factory=dict)

    @property
    def labels(self):
        return self.frame[self.models].to_numpy(dtype=np.float32)

    @property
    def prompts(self):
        return self.frame.prompt.to_numpy()


def keys_sha256(frame):
    from data import KEY

    return hashlib.sha256(frame[KEY].to_csv(index=False, lineterminator="\n").encode()).hexdigest()


def score_matrix_sha256(frame, models):
    return hashlib.sha256(frame[models].to_numpy(dtype=np.float32).tobytes()).hexdigest()


def prompts_sha256(prompts):
    digest = hashlib.sha256()
    for text in prompts:
        data = text.encode("utf-8")
        digest.update(len(data).to_bytes(8, "little"))
        digest.update(data)
    return digest.hexdigest()


def build_parts(frame, splits):
    from train import INITIAL_SEED, inner_partition  # E06

    prompts = frame.prompt.to_numpy()
    parts = {}
    for label in SPLIT_ORDER:
        train, test = splits[label]
        seed = int(label) if label.isdigit() else INITIAL_SEED
        fit, valid = inner_partition(train, prompts, seed)
        parts[label] = dict(seed=seed, train=np.asarray(train), test=np.asarray(test), fit=fit, valid=valid)
    return parts


def verify_against_e06(frame, models, parts):
    """Stop unless keys, outcomes, row indices and Best Single models are E06's."""
    features = json.loads((E06 / "results/features_info.json").read_text(encoding="utf-8"))
    training = json.loads((E06 / "results/training_info.json").read_text(encoding="utf-8"))
    checks = {"keys_sha256": keys_sha256(frame) == features["keys_sha256"],
              "score_matrix_sha256": score_matrix_sha256(frame, models) == training["score_matrix_sha256"],
              "models": list(models) == training["models"],
              "split_labels": list(parts) == list(training["per_split"])}
    labels = frame[models].to_numpy(dtype=np.float32)
    for label, part in parts.items():
        saved = training["per_split"].get(label, {})
        fit_best = models[int(labels[part["fit"]].mean(axis=0).argmax())]
        outer_best = models[int(labels[part["train"]].mean(axis=0).argmax())]
        checks[f"{label}_indices"] = (
            index_sha256(part["fit"]) == saved.get("fit_index_sha256")
            and index_sha256(part["valid"]) == saved.get("validation_index_sha256")
            and index_sha256(part["test"]) == saved.get("test_index_sha256")
            and part["seed"] == saved.get("fold_seed")
            and (len(part["train"]), len(part["fit"]), len(part["valid"]), len(part["test"]))
            == (saved.get("outer_train"), saved.get("fit"), saved.get("validation"), saved.get("test")))
        checks[f"{label}_best_single"] = (fit_best == saved.get("fit_best_model")
                                          and outer_best == saved.get("outer_train_best_model"))
        if set(part["fit"]) & set(part["valid"]) or set(part["train"]) & set(part["test"]):
            checks[f"{label}_disjoint"] = False
    failed = [name for name, ok in checks.items() if not ok]
    if failed:
        raise ValueError(f"E07 inputs differ from E06's recorded inputs: {failed}")
    return checks


def read_export(path):
    """Read an export file into an E06-shaped frame and splits; fit/validation indices from the file."""
    from data import KEY

    path = Path(path)
    with lzma.open(path, "rb") as stream:
        text = stream.read()
    doc = json.loads(text.decode("utf-8"))
    doc_sha = hashlib.sha256(text).hexdigest()
    if doc.get("format") != EXPORT_FORMAT:
        raise ValueError(f"Unexpected export format in {path}: {doc.get('format')}")
    rows, models = doc["rows"], doc["models"]
    labels = np.asarray([[int(c) for c in row] for row in rows["labels"]], dtype=np.float64)
    if labels.shape != (len(rows["prompt"]), len(models)) or not np.isin(labels, [0.0, 1.0]).all():
        raise ValueError("Invalid outcome matrix in the export file")
    frame = pd.DataFrame({"dataset_id": rows["dataset_id"], "split": rows["split"],
                          "record_index": np.asarray(rows["record_index"], dtype=np.int64),
                          "prompt": rows["prompt"]})
    frame = pd.concat([frame, pd.DataFrame(labels, columns=models)], axis=1)[[*KEY, "prompt", *models]]
    if set(doc["splits"]) != set(SPLIT_ORDER):
        raise ValueError("Export file split labels differ from E06")
    splits, file_parts = {}, {}
    for label in SPLIT_ORDER:  # E06 order; the file stores keys sorted
        part = doc["splits"][label]
        arrays = {name: np.asarray(part[name], dtype=np.int64) for name in ("train", "test", "fit", "valid")}
        splits[label] = (arrays["train"], arrays["test"])
        file_parts[label] = dict(seed=int(part["seed"]), **arrays)
    if doc["checks"]["prompts_sha256"] != prompts_sha256(frame.prompt):
        raise ValueError("Prompt text in the export file does not match its recorded hash")
    doc["_json_sha256"] = doc_sha
    return frame, models, splits, file_parts, doc


def load_context(source="bench"):
    """E06's frame, splits and inner partitions from the bench files or an export file, verified against E06."""
    if source == "bench":
        from data import candidate_models, load_data  # E06

        frame, splits = load_data()
        models = candidate_models()
        parts = build_parts(frame, splits)
        description = dict(kind="bench", loader="E06 data.load_data + train.inner_partition")
    else:
        path = Path(source)
        frame, models, splits, file_parts, doc = read_export(path)
        parts = build_parts(frame, splits)
        for label in SPLIT_ORDER:
            for name in ("seed", "train", "test", "fit", "valid"):
                if not np.array_equal(parts[label][name], file_parts[label][name]):
                    raise ValueError(f"Export file {name} indices of {label} differ from E06's inner_partition")
        description = dict(kind="export", path=str(path), file_sha256=file_sha256(path),
                           json_sha256=doc["_json_sha256"],
                           note="compare json_sha256 with results/inputs_manifest.json (the reference hash)")
    checks = verify_against_e06(frame, models, parts)
    description.update(rows=len(frame), prompts_sha256=prompts_sha256(frame.prompt), e06_checks=checks)
    return Context(frame=frame, models=list(models), splits=splits, parts=parts, source=description)
