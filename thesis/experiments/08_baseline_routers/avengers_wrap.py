"""Avengers (``baselines/AvengersPro/simple_cluster_router.py``) through the benchmark's own code.

Replication arm (paper setting, prompt level): the official adaptor's conversion
(``AvengersProAdaptor._convert_records_to_jsonl_format``: one item per (dataset, prompt), "last record wins" scores,
index = smallest record index), its JSONL/baseline writers, the router's own file loader, ``build_cluster_model``
(L2 ``Normalizer`` + ``KMeans(n_clusters, random_state=seed, n_init=10)`` + per-cluster model ranking) and
``evaluate_routing``. The only change is the embedding source: ``_global_embedding_cache`` (the router's class-level
cache) is filled with the precomputed vectors and ``_create_embedding_generator`` returns the cache-only generator,
so the router never calls an API. Paper settings: k = 64 (Appendix B.3), top_k = 1, beta = 9, max_router = 1 (the
repository's example config; top_k and beta are not in the paper; with top_k = 1, beta has no effect).

Fair arm (record level): the same router class on one item per record (repeated prompts are separate items, as in
E07), clusters and rankings from the fit rows only, (k, top_k) chosen on the seed-42 validation rows, test scored
once.
"""

import contextlib
import io
import json
from pathlib import Path

import numpy as np

import bench_bridge  # noqa: F401  (sys.path, no bytecode in the submodule)
from bench_bridge import CachedEmbeddingGenerator, EMBEDDING_MODEL_NAME, adaptor_instance, baseline_records, prompt_groups
from e08_common import array_sha256, file_sha256

PAPER = dict(n_clusters=64, top_k=1, beta=9.0, max_router=1, max_workers=8, cluster_batch_size=1000)
FAIR_K = (16, 32, 64, 128)
FAIR_TOP_K = (1, 3)
FAIR_BETA = 9.0


def _modules():
    from baselines.adaptors.avengerspro_adaptor import AvengersProAdaptor
    from baselines.adaptors.common import get_unique_models
    from baselines.AvengersPro.config import SimpleClusterConfig
    from baselines.AvengersPro.simple_cluster_router import SimpleClusterRouter

    return AvengersProAdaptor, get_unique_models, SimpleClusterConfig, SimpleClusterRouter


def router_class():
    _, _, _, SimpleClusterRouter = _modules()

    class CachedClusterRouter(SimpleClusterRouter):
        """SimpleClusterRouter whose embedding generator is the cache-only one (no API endpoint)."""

        generator = None

        def _create_embedding_generator(self):
            if self.generator is None:
                raise RuntimeError("CachedClusterRouter.generator is not set")
            return self.generator

    return CachedClusterRouter


def fill_cache(vectors_by_text):
    """Fill the router's class-level cache. Values as float64 arrays: the API path builds
    ``np.array(embeddings, dtype=float)`` from the same numbers."""
    _, _, _, SimpleClusterRouter = _modules()
    SimpleClusterRouter._global_embedding_cache.clear()
    SimpleClusterRouter._global_embedding_cache.update(
        {t: np.asarray(v, dtype=np.float32).astype(np.float64) for t, v in vectors_by_text.items()})
    return len(SimpleClusterRouter._global_embedding_cache)


def make_router(workdir, seed, vectors_by_text, n_clusters, top_k, beta, max_router=1, max_workers=8,
                cluster_batch_size=1000, train_path=None, test_path=None, baseline_path=None):
    _, _, SimpleClusterConfig, _ = _modules()
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    placeholders = {}
    for name, given in (("train", train_path), ("test", test_path), ("baseline", baseline_path)):
        if given is None:
            given = workdir / f"placeholder_{name}.{'json' if name == 'baseline' else 'jsonl'}"
            given.write_text("{}" if name == "baseline" else "", encoding="utf-8")
        placeholders[name] = str(given)
    config = SimpleClusterConfig(
        train_data_path=placeholders["train"], test_data_path=placeholders["test"],
        baseline_scores_path=placeholders["baseline"], seed=int(seed), n_clusters=int(n_clusters),
        max_router=int(max_router), top_k=int(top_k), beta=float(beta), max_workers=int(max_workers),
        cluster_batch_size=int(cluster_batch_size), embedding_model=EMBEDDING_MODEL_NAME,
        embedding_base_url="cache://e08-no-network", embedding_api_key="cache-only", embedding_config_path=None,
        excluded_models=[], ood_datasets=[])
    cls = router_class()
    cls.generator = CachedEmbeddingGenerator(vectors_by_text)
    fill_cache(vectors_by_text)
    return cls(config)


def _quiet(stream):
    return contextlib.redirect_stdout(stream)


def routing_table(results):
    """(dataset, index) and selected model of every evaluated item, in evaluation order."""
    return [(d["dataset"], int(d["index"]), d["selected_models"][0], float(d["is_correct"]))
            for d in results["routing_details"]]


def cluster_summary(router):
    centers = np.asarray(router.cluster_centers)
    sizes = {int(k): int(v["total"]) for k, v in router.cluster_rankings.items()}
    return dict(n_clusters=int(centers.shape[0]), centers_sha256=array_sha256(centers),
                clusters_with_data=len(sizes), size_min=min(sizes.values()), size_max=max(sizes.values()),
                kmeans_n_iter=int(router.kmeans_model.n_iter_), kmeans_inertia=float(router.kmeans_model.inertia_))


# ------------------------------------------------------------------------------------------------- replication

def replicate(frame, models, train_rows, test_rows, seed, vectors_by_text, workdir, params=PAPER, log_stream=None):
    """The paper setting on one official split. Returns per-record choices for ``test_rows`` and the code's own
    prompt-level metrics."""
    AvengersProAdaptor, get_unique_models, _, _ = _modules()
    workdir = Path(workdir) / f"seed{seed}_split0.7"
    workdir.mkdir(parents=True, exist_ok=True)
    train_records = baseline_records(frame, models, train_rows)
    test_records = baseline_records(frame, models, test_rows)
    all_models = get_unique_models(train_records + test_records)
    if list(all_models) != sorted(models):
        raise ValueError("Adaptor model list differs from the candidates")
    adaptor = adaptor_instance(AvengersProAdaptor)
    stream = log_stream or io.StringIO()
    with _quiet(stream):
        train_data = adaptor._convert_records_to_jsonl_format(train_records, all_models)
        test_data = adaptor._convert_records_to_jsonl_format(test_records, all_models)
        paths = {name: workdir / name for name in ("train.jsonl", "test.jsonl", "baseline_scores.json")}
        adaptor._write_jsonl(paths["train.jsonl"], train_data)
        adaptor._write_jsonl(paths["test.jsonl"], test_data)
        adaptor._write_baseline_scores(paths["baseline_scores.json"], adaptor._generate_baseline_scores(test_records))
        router = make_router(workdir, seed, vectors_by_text, params["n_clusters"], params["top_k"], params["beta"],
                             params["max_router"], params["max_workers"], params["cluster_batch_size"],
                             paths["train.jsonl"], paths["test.jsonl"], paths["baseline_scores.json"])
        train_items, test_items = router.load_and_split_data()
        router.build_cluster_model(train_items)
        results = router.evaluate_routing(test_items)
    if router.generator.hits:
        raise RuntimeError("The embedding cache missed a text (generator was called)")
    table = routing_table(results)
    choice_by_key = {}
    for item, (dataset, index, model, _) in zip(test_items, table):
        if (item["dataset"], int(item["index"])) != (dataset, index):
            raise ValueError("Routing details out of order")
        choice_by_key[(dataset, item["query"])] = model
    groups = prompt_groups(frame, test_rows)
    if set(groups) != set(choice_by_key):
        raise ValueError("Prompt groups of the test rows differ from the adaptor's test items")
    model_index = {m: i for i, m in enumerate(models)}
    position = {int(r): k for k, r in enumerate(np.asarray(test_rows))}
    choices = np.full(len(test_rows), -1, dtype=np.int64)
    for key, rows in groups.items():
        for row in rows:
            choices[position[row]] = model_index[choice_by_key[key]]
    prompt_level = dict(n_items=len(test_items), n_train_items=len(train_items),
                        dataset_avg=results["accuracy"] / 100, sample_avg=results["all_sample_avg"] / 100,
                        per_dataset={d: p["accuracy"] / 100 for d, p in results["dataset_performance"].items()},
                        selected_counts=dict(results["model_selection_stats"]))
    return dict(choices=choices, prompt_level=prompt_level, cluster=cluster_summary(router),
                file_sha256={name: file_sha256(p) for name, p in paths.items()},
                config=router.config.to_dict() if hasattr(router.config, "to_dict") else dict(params, seed=seed))


# ------------------------------------------------------------------------------------------------- fair arm

def record_items(frame, models, rows):
    """One router item per record (no merging); scores in candidate order (the adaptor's key order on Linux)."""
    labels = frame[list(models)].to_numpy(dtype=float)
    zero = {"completion_tokens": 0, "cost": 0.0, "prompt_tokens": 0}
    return [dict(query=frame.prompt.iat[r], dataset=frame.dataset_id.iat[r], index=int(frame.record_index.iat[r]),
                 records={m: float(labels[r, j]) for j, m in enumerate(models)}, usages={m: dict(zero) for m in models})
            for r in np.asarray(rows)]


def fit(frame, models, fit_rows, seed, k, vectors_by_text, workdir, log_stream=None):
    router = make_router(Path(workdir) / f"k{k}", seed, vectors_by_text, k, 1, FAIR_BETA)
    with _quiet(log_stream or io.StringIO()):
        router.build_cluster_model(record_items(frame, models, fit_rows))
    return router


def route(router, frame, models, rows, top_k, log_stream=None):
    """Model index per row and the router's own Dataset-Avg / Sample-Avg on those rows."""
    router.config.top_k = int(top_k)
    items = record_items(frame, models, rows)
    with _quiet(log_stream or io.StringIO()):
        results = router.evaluate_routing(items)
    if router.generator.hits:
        raise RuntimeError("The embedding cache missed a text (generator was called)")
    model_index = {m: i for i, m in enumerate(models)}
    table = routing_table(results)
    if [(it["dataset"], it["index"]) for it in items] != [(d, i) for d, i, _, _ in table]:
        raise ValueError("Routing details out of order")
    choices = np.asarray([model_index[m] for _, _, m, _ in table], dtype=np.int64)
    return choices, dict(dataset_avg=results["accuracy"] / 100, sample_avg=results["all_sample_avg"] / 100)


def select_rule(scores):
    """Highest validation Dataset-Avg; ties: smaller k, then smaller top_k (preregistered)."""
    best = max(scores.values())
    return min((k, t) for (k, t), v in scores.items() if v == best)


def json_ready(selection):
    return json.loads(json.dumps({f"k{k}_top{t}": v for (k, t), v in selection.items()}))
