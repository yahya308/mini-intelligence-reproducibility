"""Bridge to the benchmark code in ``external/LLMRouterBench`` (submodule ``c77cb05``) without changing a byte of it.

* No ``__pycache__`` is ever written into the submodule (``sys.dont_write_bytecode``).
* ``wandb`` is replaced by an in-memory stub (EmbedLLM ``mf.py`` and GraphRouter log to it); nothing is uploaded.
* GraphRouter's ``data_processing.utils`` is replaced by a stub that keeps only the four file helpers the router
  imports (``loadjson``/``savejson``/``loadpkl``/``savepkl``, same bodies). The real module imports
  sentence-transformers, bert_score and litellm and downloads all-MiniLM-L6-v2 at import time; none of that is used
  by the router.
* Embeddings come from a cache-only generator: it serves precomputed gte-Qwen2-7B-instruct vectors by exact text and
  raises on a miss, so no adaptor or router ever calls the network.
* ``baseline_records`` turns rows of the E07 input context into the benchmark's ``BaselineRecord`` objects in the
  order the benchmark loader yields them on the authors' Linux machines (result files sorted by path: dataset,
  split, model; records in file order, i.e. by record index), so the adaptors' "last record wins" merging of
  repeated prompts and every tie order are the original ones.
"""

import importlib.util
import json
import os
import pickle
import sys
import types
from pathlib import Path

sys.dont_write_bytecode = True

from e08_common import BENCH, ensure_tiktoken_cache  # noqa: E402

TIKTOKEN_CACHE = ensure_tiktoken_cache()  # cl100k_base offline (None: not cached yet; needs one wifi fetch)

if str(BENCH) not in sys.path:
    sys.path.insert(0, str(BENCH))

import numpy as np  # noqa: E402

EMBEDDING_MODEL_NAME = "gte_Qwen2-7B-instruct"  # the name in the benchmark's config/embedding_config.yaml


# ------------------------------------------------------------------------------------------------- stubs

class _Summary(dict):
    pass


def install_wandb_stub(on_log=None):
    """An in-memory ``wandb``: ``init``/``login``/``finish`` do nothing, ``log`` forwards to ``on_log``,
    ``run.summary`` is a dict. Returns the stub module."""
    stub = types.ModuleType("wandb")
    stub.__e08_stub__ = True
    stub.logged = []
    stub.run = types.SimpleNamespace(summary=_Summary())

    def log(payload, step=None, **_):
        if on_log is not None:
            on_log(payload, step)

    stub.log = log
    stub.init = lambda *a, **k: stub.run
    stub.login = lambda *a, **k: True
    stub.finish = lambda *a, **k: None
    os.environ["WANDB_MODE"] = "disabled"
    sys.modules["wandb"] = stub
    return stub


def install_graphrouter_utils_stub():
    """``data_processing.utils`` with only the file helpers GraphRouter's router imports (same bodies)."""
    if "data_processing.utils" in sys.modules and getattr(sys.modules["data_processing.utils"], "__e08_stub__", False):
        return sys.modules["data_processing.utils"]
    package = types.ModuleType("data_processing")
    package.__path__ = []
    utils = types.ModuleType("data_processing.utils")
    utils.__e08_stub__ = True

    def loadjson(filename):
        with open(filename, "r", encoding="utf-8") as file:
            return json.load(file)

    def savejson(data, filename):
        with open(filename, "w") as json_file:
            json.dump(data, json_file, indent=4)

    def loadpkl(filename):
        with open(filename, "rb") as file:
            return pickle.load(file)

    def savepkl(data, filename):
        with open(filename, "wb") as pkl_file:
            pickle.dump(data, pkl_file)

    utils.loadjson, utils.savejson, utils.loadpkl, utils.savepkl = loadjson, savejson, loadpkl, savepkl
    package.utils = utils
    sys.modules["data_processing"] = package
    sys.modules["data_processing.utils"] = utils
    return utils


def load_file_module(name, path):
    """Import a benchmark script (not a package module) from its file under a unique name."""
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


# ------------------------------------------------------------------------------------------------- embeddings

class CachedEmbeddingGenerator:
    """Stands in for ``generators.generator.EmbeddingGenerator``: exact-text lookup, no network, no truncation
    (our longest prompt has 2,809 cl100k tokens, far below the benchmark's 25,000-token limit)."""

    def __init__(self, vectors_by_text, model_name=EMBEDDING_MODEL_NAME):
        self.vectors = vectors_by_text
        self.model_name = model_name
        self.config_name = model_name
        self.hits = 0

    def generate_embedding(self, text):
        from generators.generator import EmbeddingOutput

        try:
            vector = self.vectors[text]
        except KeyError as error:
            raise KeyError(f"text not in the precomputed embedding cache (sha256 prefix "
                           f"{__import__('hashlib').sha256(text.encode()).hexdigest()[:12]})") from error
        self.hits += 1
        return EmbeddingOutput(embeddings=[float(v) for v in np.asarray(vector, dtype=np.float32)], prompt_tokens=0)


# ------------------------------------------------------------------------------------------------- records

def baseline_records(frame, models, rows, costs=None):
    """``BaselineRecord`` objects for the given frame rows and all ``models``, in the benchmark loader's order.

    ``costs``: optional [n_frame_rows, n_models] array (USD per record and model, from the result files); 0 if None.
    The loader sorts result files by path (dataset/split/model/file, case-sensitive as on Linux) and yields each
    file's records in file order, which is ascending record index in every file (checked by bench_costs.py).
    """
    from baselines.schema import BaselineRecord

    rows = np.asarray(rows, dtype=np.int64)
    sub = frame.iloc[rows]
    order = np.lexsort((sub.record_index.to_numpy(), sub.split.to_numpy(), sub.dataset_id.to_numpy()))
    ordered_rows = rows[order]
    by_dataset_split = {}
    for row in ordered_rows:
        key = (frame.dataset_id.iat[row], frame.split.iat[row])
        by_dataset_split.setdefault(key, []).append(row)
    labels = frame[list(models)].to_numpy(dtype=float)
    records = []
    for key in sorted(by_dataset_split):
        group = by_dataset_split[key]
        for m, model in sorted(enumerate(models), key=lambda pair: pair[1]):
            for row in group:
                records.append(BaselineRecord(
                    dataset_id=frame.dataset_id.iat[row], split=frame.split.iat[row], model_name=model,
                    record_index=int(frame.record_index.iat[row]), origin_query="", prompt=frame.prompt.iat[row],
                    prediction="", raw_output=None, ground_truth="", score=float(labels[row, m]),
                    prompt_tokens=0, completion_tokens=0,
                    cost=0.0 if costs is None else float(costs[row, m])))
    return records


def prompt_groups(frame, rows):
    """(dataset_id, prompt) -> list of frame rows, ascending record index: the adaptors' merging unit."""
    groups = {}
    sub = frame.iloc[np.asarray(rows, dtype=np.int64)]
    for row, dataset, prompt, index in zip(np.asarray(rows), sub.dataset_id, sub.prompt, sub.record_index):
        groups.setdefault((dataset, prompt), []).append((int(index), int(row)))
    return {key: [row for _, row in sorted(items)] for key, items in groups.items()}


def adaptor_instance(cls):
    """An adaptor object without running its ``__init__`` (which opens the benchmark config / embedding API); only
    its pure conversion methods are used."""
    return object.__new__(cls)


__all__ = ["install_wandb_stub", "install_graphrouter_utils_stub", "load_file_module", "CachedEmbeddingGenerator",
           "baseline_records", "prompt_groups", "adaptor_instance", "EMBEDDING_MODEL_NAME"]
