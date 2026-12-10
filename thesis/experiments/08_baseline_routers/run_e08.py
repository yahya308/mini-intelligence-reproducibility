"""E08 orchestrator: one stage per invocation (README "Yeniden çalıştırma").

    texts         the text list (all unique prompts of the 7 runs + GraphRouter descriptions) and the 50-text Modal
                  smoke subset -> inputs/ (gitignored) + results/texts_manifest.json                    (CPU)
    costs         per-record candidate costs from data/ (GraphRouter edge feature) -> inputs/e08_costs.npz +
                  results/costs_manifest.json                                                           (CPU, RAM)
    embed-import  check a fetched Modal embedding folder and file it under .cache/embeddings/<name> with
                  results/embedding_manifest_<name>.json                                                 (CPU)
    replicate     replication arm, 5 official splits (+ a seed-42 repeat): --router avengers|embedllm|graphrouter
    fair          fair arm, 7 runs: --router avengers|embedllm|graphrouter|graphrouter_const
    controls      gte-kNN and gte-head, 7 runs                                                           (CPU)
    eval          scores, contrasts, replication verdict, tables                                         (CPU)
    logs          copy the stage logs from --log-dir into logs/<subdir>/ (never overwrites tracked files)
    smoke         every router and control end to end on ~160 records with stand-in embeddings, temp folder
    probe         full-size timing probe (seed 42) with stand-in embeddings, short epochs, temp folder

run_e08.py only orchestrates: data preparation, the routers' code paths and the selection rules live in the modules
listed in ``e08_common.RUN_SOURCES`` whose SHA-256 enters every run's configuration hash. Each run writes
``results/runs/<method>/<run>.json`` and ``.cache/runs/<method>/<run>.npz`` atomically and is skipped when a
finished output with the same hash exists. Main stages refuse a dirty Git tree or a modified benchmark submodule
and take the laptop-wide heavy-job lock (%TEMP%/gpu_heavy.lock) for the whole stage.
"""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
import sys  # noqa: E402

sys.dont_write_bytecode = True

import argparse  # noqa: E402
import contextlib  # noqa: E402
import shutil  # noqa: E402
import tempfile  # noqa: E402
from pathlib import Path  # noqa: E402
from time import perf_counter  # noqa: E402

import numpy as np  # noqa: E402

import e08_common as C  # noqa: E402
from e08_common import (COSTS, OFFICIAL, REAL, SPLIT_ORDER, TEXTS, Paths, begin_stage, file_sha256,  # noqa: E402
                        finish_stage, heavy_lock, index_sha256, log, read_json, save_npz, source_hashes, stable_hash,
                        utc_now, write_json)
import embeddings as E  # noqa: E402

STAGES = ("texts", "costs", "embed-import", "replicate", "fair", "controls", "eval", "logs", "smoke", "probe",
          "determinism")
REP_ROUTERS = ("avengers", "embedllm", "graphrouter")
FAIR_ROUTERS = ("avengers", "embedllm", "graphrouter", "graphrouter_const")
REPEAT = "42_repeat"
SMOKE_TEXTS = TEXTS.with_name("e08_texts_smoke50.jsonl.xz")


def real_settings():
    import avengers_wrap as A
    import controls as K
    import embedllm_wrap as M

    # Değişiklik 1 (27 Nov 2026): the seed-42 repeats of EmbedLLM and GraphRouter, the EmbedLLM d3584 replication,
    # the GraphRouter constant-task ablation and the fair transfer runs of EmbedLLM and GraphRouter are not run
    # (cost); the Avengers repeat and all Avengers / control runs stay.
    return dict(kind="real", avengers_rep=dict(A.PAPER), avengers_k=A.FAIR_K, avengers_top_k=A.FAIR_TOP_K,
                avengers_beta=A.FAIR_BETA, embedllm_dims=(1024,), embedllm_lr=M.PAPER["learning_rate"],
                embedllm_epochs=M.PAPER["num_epochs"], embedllm_batch=M.PAPER["batch_size"],
                embedllm_grid=dict(M.FAIR_GRID), graphrouter_epochs=10000, knn_k=K.KNN_K, repeat=True,
                repeat_routers=("avengers",), fair_transfer_routers=("avengers",), cut=CUT)


# Değişiklik 1 cuts, with the reason reported as "çalıştırılmadı".
CUT = {
    "rep_embedllm_d3584": "maliyet (Değişiklik 1, kesinti 3); seed 42 adil ızgarası d3584'ü yine eğitir",
    "fair_graphrouter_const": "maliyet (Değişiklik 1, kesinti 2)",
    "rep_embedllm_d1024:42_repeat": "maliyet (kesinti 1); yerine 300 epoch'luk bit düzeyinde belirlenimcilik denetimi",
    "rep_graphrouter:42_repeat": "maliyet (kesinti 1); yerine 300 epoch'luk bit düzeyinde belirlenimcilik denetimi",
    "fair_embedllm:transfer": "maliyet (kesinti 4): LiveCodeBench- ve ARC-dışarıda adil çalıştırmalar",
    "fair_graphrouter:transfer": "maliyet (kesinti 4): LiveCodeBench- ve ARC-dışarıda adil çalıştırmalar",
}


def smoke_settings():
    """Kısaltılmış ayarlar; kesintiler uygulanmaz, böylece duman testi bütün kod yollarını dener."""
    s = real_settings()
    s.update(kind="smoke", avengers_rep=dict(s["avengers_rep"], n_clusters=8), avengers_k=(2, 4),
             embedllm_dims=(1024, 3584), embedllm_epochs=3, embedllm_batch=512, graphrouter_epochs=20,
             knn_k=(2, 4), repeat_routers=("avengers", "embedllm", "graphrouter"),
             fair_transfer_routers=("avengers", "embedllm", "graphrouter", "graphrouter_const"), cut={})
    return s


# ------------------------------------------------------------------------------------------------- environment

class Env:
    def __init__(self, args, paths, record, settings, ctx, table, parts=None, costs=None, costs_id=None):
        self.args, self.paths, self.record, self.settings = args, paths, record, settings
        self.ctx, self.frame, self.models = ctx, ctx.frame, ctx.models
        self.parts = parts or ctx.parts
        self.table = table
        self.costs, self.costs_id = costs, costs_id
        self.matrix = ctx.labels
        self.record_emb = None
        if table is not None:
            self.record_emb, _ = E.record_matrix(self.frame, table)
        self.device = args.device if args.device != "auto" else ("cuda" if _cuda() else "cpu")
        self.versions = C.versions()
        self.sources = source_hashes()

    @property
    def emb_id(self):
        if self.table is None:
            return None
        return dict(name=self.table.name, file_sha256=self.table.meta.get("embeddings_sha256") or
                    self.table.meta.get("digest"), texts_digest=E.texts_digest(self.table.entries))

    def run_hash(self, method, label, config, gpu=False, uses_costs=False):
        keys = ("numpy", "pandas", "scikit-learn", "scipy", "torch", "torch_geometric")
        return stable_hash(dict(method=method, label=label, config=config, inputs=self.ctx.source["json_sha256"],
                                embeddings=self.emb_id, costs=self.costs_id if uses_costs else None,
                                sources=self.sources, versions={k: self.versions.get(k) for k in keys},
                                device=self.device, gpu=self.versions.get("gpu") if gpu else None))

    def done(self, method, label, run_hash):
        record_path, out = self.paths.run_record(method, label), self.paths.run_outputs(method, label)
        if record_path.exists() and out.exists():
            doc = read_json(record_path)
            return doc.get("run_hash") == run_hash and file_sha256(out) == doc.get("outputs_sha256")
        return False

    def save(self, method, label, record, **arrays):
        out = self.paths.run_outputs(method, label)
        save_npz(out, **arrays)
        record.update(outputs=self.paths.relative(out), outputs_sha256=file_sha256(out), written_utc=utc_now(),
                      git_commit=self.record["git"]["commit"], git_dirty=self.record["git"]["dirty"])
        write_json(self.paths.run_record(method, label), record)
        log(f"[{method}] {label}: wrote {self.paths.relative(self.paths.run_record(method, label))}")

    def workdir(self, *parts):
        path = self.paths.work.joinpath(*parts)
        path.mkdir(parents=True, exist_ok=True)
        return path

    def vectors(self, rows):
        return self.table.by_text(self.frame.prompt.iloc[np.asarray(rows)].unique().tolist())

    def masked(self, allowed_rows, hide_prompts=False):
        """A frame copy in which every row outside ``allowed_rows`` has NaN outcomes (and, for the selection stages,
        an empty prompt): the selection and training code of the fair arm and the controls only gets this copy.
        Test prompts stay visible where test rows are routed (they are the inputs)."""
        frame = self.frame.copy()
        hidden = ~np.isin(np.arange(len(frame)), np.asarray(allowed_rows))
        frame.loc[hidden, self.models] = np.nan
        if hide_prompts:
            frame.loc[hidden, "prompt"] = ""
        return frame

    def masked_costs(self, allowed_rows):
        if self.costs is None:
            return None
        costs = self.costs.copy()
        costs[~np.isin(np.arange(len(costs)), np.asarray(allowed_rows))] = np.nan
        return costs


def _cuda():
    try:
        import torch

        return torch.cuda.is_available()
    except ImportError:
        return False


def prune(folder, keep=("train.log",), keep_suffixes=()):
    """Delete the large intermediate files of a finished run (CSV copies of the data, question tensors, model
    states); their SHA-256 are in the run record. Disk space on the laptop is limited."""
    removed = 0
    for path in Path(folder).rglob("*"):
        if path.is_file() and path.name not in keep and not path.name.endswith(tuple(keep_suffixes)):
            removed += path.stat().st_size
            path.unlink()
    return removed


def part_hashes(part):
    return {k: index_sha256(part[k]) for k in ("train", "test", "fit", "valid") if k in part}


def load_env(args, paths, record, settings, parts=None, table=None, costs=None, costs_id=None, need_table=True):
    ctx = C.load_inputs(args.inputs)
    if table is None and need_table:
        entries, json_sha = E.read_texts(TEXTS)
        descriptions = E.load_descriptions(models=ctx.models, datasets=sorted(set(ctx.frame.dataset_id)))
        E.check_texts_against(entries, ctx.frame, ctx.models, descriptions)
        table, manifest = E.load_table(REAL, args.embeddings, entries)
        table.meta["embeddings_sha256"] = manifest["embeddings_file_sha256"]
    return Env(args, paths, record, settings, ctx, table, parts, costs, costs_id)


def load_real_costs(env):
    import bench_costs

    manifest = read_json(REAL.results / "costs_manifest.json")
    env.costs = bench_costs.load_costs(env.frame, env.models, COSTS, manifest)
    env.costs_id = manifest["output"]["file_sha256"]


# ------------------------------------------------------------------------------------------------- replication

def rep_labels(env, router=None):
    labels = [s for s in OFFICIAL if s in env.parts and (not env.args.splits or s in env.args.splits)]
    repeat_routers = env.settings.get("repeat_routers", REP_ROUTERS)
    if (env.settings["repeat"] and "42" in labels and not env.args.no_repeat
            and (router is None or router in repeat_routers)
            and (not env.args.splits or REPEAT in env.args.splits or "42" in env.args.splits)):
        labels.append(REPEAT)
    return labels


def base_part(env, label):
    return env.parts["42" if label == REPEAT else label]


def rep_avengers(env, label):
    import avengers_wrap as A

    part = base_part(env, label)
    params = env.settings["avengers_rep"]
    config = dict(arm="replication", router="avengers", params=params, seed=part["seed"], split=part_hashes(part))
    h = env.run_hash("rep_avengers", label, config)
    if env.done("rep_avengers", label, h):
        return log(f"[rep_avengers] {label}: done (same hash), skipped")
    clock = perf_counter()
    rows = np.concatenate([part["train"], part["test"]])
    res = A.replicate(env.frame, env.models, part["train"], part["test"], part["seed"], env.vectors(rows),
                      env.workdir("rep_avengers", label), params)
    pl = res["prompt_level"]
    record = dict(method="rep_avengers", label=label, run_hash=h, config=config, seconds=perf_counter() - clock,
                  code_metrics=dict(verdict=dict(dataset_avg=pl["dataset_avg"], sample_avg=pl["sample_avg"],
                                                 per_dataset=pl["per_dataset"])),
                  prompt_level=pl, cluster=res["cluster"], adaptor_files_sha256=res["file_sha256"])
    env.save("rep_avengers", label, record, test_rows=np.asarray(part["test"]), choice=res["choices"])
    log(f"[rep_avengers] {label}: Dataset-Avg (code, prompt level) {pl['dataset_avg']:.4f}")


def rep_embedllm(env, label, dim, prune_after=True):
    import torch

    import embedllm_wrap as M

    method = f"rep_embedllm_d{dim}"
    part = base_part(env, label)
    s = env.settings
    config = dict(arm="replication", router="embedllm", dim=dim, lr=s["embedllm_lr"], epochs=s["embedllm_epochs"],
                  batch=s["embedllm_batch"], alpha=M.PAPER["alpha"], model_num=M.PAPER["model_num"],
                  weight_decay="mf.train default 1e-5", seed=M.CODE_SEED, split=part_hashes(part))
    h = env.run_hash(method, label, config, gpu=True)
    if env.done(method, label, h):
        return log(f"[{method}] {label}: done (same hash), skipped")
    clock = perf_counter()
    work = env.workdir(method, label)
    all_rows = np.sort(np.concatenate([part["train"], part["test"]]))
    files = M.write_replication_inputs(env.frame, env.models, all_rows, part["train"], part["test"],
                                       env.vectors(all_rows), work)
    model, tracker, info = M.run_mf(files["files"]["train_ours.csv"], files["files"]["test_ours.csv"],
                                    files["question_embeddings"], dim, s["embedllm_lr"], work, env.device,
                                    num_epochs=s["embedllm_epochs"], batch_size=s["embedllm_batch"])
    test, prompts = np.asarray(part["test"]), files["all_prompts"]
    out = dict(test_rows=test)
    metrics = {}
    for name, sel in (("peak", tracker.best_sel), ("last", tracker.last_sel)):
        out[f"choice_{name}"] = M.prompt_choices_to_records(env.frame, env.models, test, sel["prompt_ids"], sel["picks"],
                                                           prompts, info["model_names"])
        metrics[name] = M.prompt_level_metrics(env.frame, env.models, test, sel["prompt_ids"], sel["picks"], prompts)
    if abs(metrics["peak"]["dataset_avg"] - tracker.best) > 1e-9:
        raise RuntimeError("Recomputed peak Dataset-Avg differs from mf.py's own value")
    for name, path in (("peak", info["best_path"]), ("last", info["final_path"])):
        M.load_state(model, path, env.device)
        picks = M.noise_free_picks(model, tracker.best_sel["prompt_ids"], len(env.models), env.device)
        out[f"choice_{name}_noisefree"] = M.prompt_choices_to_records(
            env.frame, env.models, test, tracker.best_sel["prompt_ids"], picks, prompts, info["model_names"])
        metrics[f"{name}_noisefree"] = M.prompt_level_metrics(env.frame, env.models, test,
                                                              tracker.best_sel["prompt_ids"], picks, prompts)
    history = np.asarray(tracker.history, dtype=float)
    states = {name: file_sha256(path) for name, path in (("peak", info["best_path"]), ("last", info["final_path"]))}
    record = dict(method=method, label=label, run_hash=h, config=config, seconds=perf_counter() - clock,
                  state_sha256=states,
                  code_metrics=dict(verdict=metrics["peak"], last=metrics["last"], peak_epoch=tracker.best_epoch,
                                    post_final_noisy=None if tracker.post_final is None else
                                    {k: tracker.post_final[k] for k in ("dataset_avg", "sample_avg")},
                                    peak_noisefree=metrics["peak_noisefree"], last_noisefree=metrics["last_noisefree"]),
                  code_best=info["code_best"], trainable_parameters=info["trainable_parameters"],
                  adaptor_files_sha256=files["sha256"], gpu=env.versions.get("gpu"),
                  deterministic="torch.use_deterministic_algorithms(True, warn_only=True)")
    del model
    torch.cuda.empty_cache() if env.device == "cuda" else None
    env.save(method, label, record, history=history, **out)
    if prune_after:
        prune(work)
    log(f"[{method}] {label}: peak epoch {tracker.best_epoch}, Dataset-Avg peak {tracker.best:.4f}, "
        f"last {metrics['last']['dataset_avg']:.4f}")


def rep_graphrouter(env, label):
    import graphrouter_wrap as G

    part = base_part(env, label)
    config_extra = dict(train_epoch=env.settings["graphrouter_epochs"])
    config = dict(arm="replication", router="graphrouter", task_mode="task", overrides=config_extra,
                  base_config_sha256=file_sha256(G.GR / "configs" / "config.yaml"), split=part_hashes(part))
    h = env.run_hash("rep_graphrouter", label, config, gpu=True, uses_costs=True)
    if env.done("rep_graphrouter", label, h):
        return log(f"[rep_graphrouter] {label}: done (same hash), skipped")
    clock = perf_counter()
    work = env.workdir("rep_graphrouter", label)
    df, queries = G.replication_frame(env.frame, env.models, part["train"], part["test"], env.costs)
    query_emb, task_emb = G.query_task_matrices(env.table, [q["prompt"] for q in queries],
                                                [q["task_id"] for q in queries], "task")
    cfg = G.paper_config(work / "best_model.pth", **config_extra)
    router, logger = G.run_router(df, query_emb, task_emb, env.table.model_matrix(env.models), env.models, cfg,
                                  env.device)
    test_q = {int(i) for i in np.flatnonzero(router.mask_test.numpy()) // len(env.models)}
    if test_q != {q for q, item in enumerate(queries) if item["is_test"]}:
        raise RuntimeError("GraphRouter's sequential split differs from the official test split")
    summary, hist = G.summarize(router, logger)
    test = np.asarray(part["test"])
    position = {int(r): k for k, r in enumerate(test)}
    rows_of = [q["rows"] for q in queries]
    out = dict(test_rows=test)
    for name, pick in (("peak", logger.best_pick), ("last", logger.last_pick)):
        out[f"choice_{name}"] = G.picks_to_records(rows_of, pick["query_index"], pick["pick"], position, len(test))
    if (out["choice_peak"] < 0).any() or (out["choice_last"] < 0).any():
        raise RuntimeError("Some test records got no GraphRouter pick")
    verdict = dict(dataset_avg=summary["best"]["dataset_avg"], sample_avg=summary["best"]["sample_avg"],
                   per_dataset=summary["best"]["per_task"])
    record = dict(method="rep_graphrouter", label=label, run_hash=h, config=config, config_used=cfg,
                  seconds=perf_counter() - clock,
                  code_metrics=dict(verdict=verdict, last=dict(dataset_avg=summary["last"]["dataset_avg"],
                                                               sample_avg=summary["last"]["sample_avg"],
                                                               per_dataset=summary["last"]["per_task"]),
                                    peak_epoch=summary["best"]["epoch"]),
                  history_sha256=summary["history_sha256"], trainable_parameters=summary["trainable_parameters"],
                  queries=len(queries), edges=len(df), gpu=env.versions.get("gpu"), costs_sha256=env.costs_id,
                  best_state_sha256=file_sha256(cfg["model_path"]))
    env.save("rep_graphrouter", label, record, history=np.stack([hist["test_result"], hist["test_accuracy"],
                                                                 hist["test_per_task_avg_acc"]]), **out)
    log(f"[rep_graphrouter] {label}: best epoch {summary['best']['epoch']}, Dataset-Avg {verdict['dataset_avg']:.4f}")


def stage_replicate(env):
    router = env.args.router
    if router not in REP_ROUTERS:
        raise SystemExit(f"--router must be one of {REP_ROUTERS} for the replication arm")
    if router == "graphrouter" and env.costs is None:
        load_real_costs(env)
    with _deterministic(env):
        for label in rep_labels(env, router):
            if router == "avengers":
                rep_avengers(env, label)
            elif router == "embedllm":
                for dim in env.settings["embedllm_dims"]:
                    if label == REPEAT and dim != env.settings["embedllm_dims"][0]:
                        continue
                    rep_embedllm(env, label, dim)
            else:
                rep_graphrouter(env, label)


@contextlib.contextmanager
def _deterministic(env):
    """Deterministic kernels where PyTorch has them (warn otherwise); recorded in each GPU run."""
    import torch

    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(False)


# ------------------------------------------------------------------------------------------------- fair arm

def fair_labels(env, router=None):
    labels = [s for s in SPLIT_ORDER if s in env.parts and (not env.args.splits or s in env.args.splits)]
    if router is not None and router not in env.settings.get("fair_transfer_routers", FAIR_ROUTERS):
        labels = [s for s in labels if s in OFFICIAL]  # Değişiklik 1, cut 4
    return labels


def write_selection(env, method, doc):
    write_json(env.paths.selection(method), doc)
    log(f"[{method}] selection: {doc['chosen']}")


def read_selection(env, method, selection_hash):
    path = env.paths.selection(method)
    if path.exists():
        doc = read_json(path)
        if doc.get("selection_hash") == selection_hash:
            return doc
    return None


def select_avengers(env):
    import avengers_wrap as A

    part = env.parts["42"]
    s = env.settings
    grid = dict(k=list(s["avengers_k"]), top_k=list(s["avengers_top_k"]), beta=s["avengers_beta"])
    h = env.run_hash("fair_avengers:selection", "42", dict(grid=grid, split=part_hashes(part)))
    doc = read_selection(env, "fair_avengers", h)
    if doc:
        return doc
    allowed = np.concatenate([part["fit"], part["valid"]])
    masked = env.masked(allowed, hide_prompts=True)
    vectors = env.vectors(allowed)
    scores = {}
    for k in grid["k"]:
        router = A.fit(masked, env.models, part["fit"], part["seed"], k, vectors, env.workdir("fair_avengers", "grid"))
        for t in grid["top_k"]:
            _, m = A.route(router, masked, env.models, part["valid"], t)
            scores[(k, t)] = m["dataset_avg"]
            log(f"[fair_avengers] grid k={k} top_k={t}: validation Dataset-Avg {m['dataset_avg']:.4f}")
    k, t = A.select_rule(scores)
    doc = dict(method="fair_avengers", selection_hash=h, split="42", rows="validation only (test outcomes masked)",
               grid=grid, scores=A.json_ready(scores), chosen=dict(k=k, top_k=t, beta=grid["beta"]),
               rule="highest validation Dataset-Avg (the router's own 'accuracy'); ties: smaller k, then smaller top_k",
               written_utc=utc_now())
    write_selection(env, "fair_avengers", doc)
    return doc


def fair_avengers(env, label, chosen):
    import avengers_wrap as A

    part = env.parts[label]
    config = dict(arm="fair", router="avengers", chosen=chosen, seed=part["seed"], split=part_hashes(part))
    h = env.run_hash("fair_avengers", label, config)
    if env.done("fair_avengers", label, h):
        return log(f"[fair_avengers] {label}: done (same hash), skipped")
    clock = perf_counter()
    masked = env.masked(np.concatenate([part["fit"], part["valid"]]))
    vectors = env.vectors(np.concatenate([part["fit"], part["valid"], part["test"]]))
    router = A.fit(masked, env.models, part["fit"], part["seed"], chosen["k"], vectors,
                   env.workdir("fair_avengers", label))
    valid_choice, valid_metrics = A.route(router, masked, env.models, part["valid"], chosen["top_k"])
    test_choice, _ = A.route(router, masked, env.models, part["test"], chosen["top_k"])
    record = dict(method="fair_avengers", label=label, run_hash=h, config=config, seconds=perf_counter() - clock,
                  validation=valid_metrics, cluster=A.cluster_summary(router))
    env.save("fair_avengers", label, record, test_rows=np.asarray(part["test"]), choice=test_choice,
             valid_rows=np.asarray(part["valid"]), valid_choice=valid_choice)


def embedllm_grid_config(env):
    s = env.settings
    return dict(dim=list(s["embedllm_grid"]["dim"]), lr=list(s["embedllm_grid"]["lr"]), epochs=s["embedllm_epochs"],
                batch=s["embedllm_batch"])


def embedllm_grid_tags(env):
    grid = embedllm_grid_config(env)
    return [(dim, lr, f"d{dim}_lr{lr:.0e}") for dim in grid["dim"] for lr in grid["lr"]]


def grid_point_path(env, tag):
    return env.paths.results / "selection" / "fair_embedllm_grid" / f"{tag}.json"


def embedllm_grid_point(env, dim, lr, train=True):
    """One point of the fair EmbedLLM grid on seed 42 (fit rows; selection on validation; test outcomes masked).
    Independent of the other points, so the four can run in parallel (Değişiklik 1)."""
    import embedllm_wrap as M

    part = env.parts["42"]
    grid = embedllm_grid_config(env)
    tag = f"d{dim}_lr{lr:.0e}"
    config = dict(arm="fair-selection", router="embedllm", dim=dim, lr=lr, epochs=grid["epochs"], batch=grid["batch"],
                  split=part_hashes(part))
    h = env.run_hash("fair_embedllm:grid", tag, config, gpu=True)
    path = grid_point_path(env, tag)
    if path.exists():
        doc = read_json(path)
        best = env.paths.root / doc["best_path"]
        if doc.get("run_hash") == h and best.exists() and file_sha256(best) == doc["best_state_sha256"]:
            log(f"[fair_embedllm] grid {tag}: done (same hash), skipped")
            return doc
    if not train:
        raise RuntimeError(f"fair EmbedLLM grid point {tag} is missing or stale (run the grid first)")
    clock = perf_counter()
    masked = env.masked(np.concatenate([part["fit"], part["valid"]]), hide_prompts=True)
    _, res = M.fair_train(masked, env.models, part, env.record_emb, dim, lr,
                          env.workdir("fair_embedllm", "grid", f"42_{tag}"), env.device,
                          num_epochs=grid["epochs"], batch_size=grid["batch"])
    doc = dict(tag=tag, dim=dim, lr=lr, run_hash=h, config=config, best_epoch=res["best_epoch"],
               best_valid_dataset_avg_noisy=res["best_valid_dataset_avg_noisy"],
               best_path=env.paths.relative(res["best_path"]), best_state_sha256=file_sha256(res["best_path"]),
               seconds=perf_counter() - clock, sha256=res["sha256"], history=res["history"],
               evaluator=res["info"].get("evaluator"), gpu=env.versions.get("gpu"), written_utc=utc_now(),
               git_commit=env.record["git"]["commit"])
    write_json(path, doc)
    prune(Path(res["best_path"]).parent, keep_suffixes=("_best.pth", ".log"))
    log(f"[fair_embedllm] grid {tag}: best validation Dataset-Avg {doc['best_valid_dataset_avg_noisy']:.4f} at "
        f"epoch {doc['best_epoch']}")
    return doc


def select_embedllm(env, train_missing=True):
    """The seed-42 grid selection. Trains only the grid points that are missing (locally all four; on Modal the four
    points are computed in parallel first, so this only reads them)."""
    part = env.parts["42"]
    grid = embedllm_grid_config(env)
    h = env.run_hash("fair_embedllm:selection", "42", dict(grid=grid, split=part_hashes(part)), gpu=True)
    doc = read_selection(env, "fair_embedllm", h)
    if doc:
        return doc
    runs = {tag: embedllm_grid_point(env, dim, lr, train=train_missing) for dim, lr, tag in embedllm_grid_tags(env)}
    scores = {tag: r["best_valid_dataset_avg_noisy"] for tag, r in runs.items()}
    best = max(scores.values())
    tag = min((t for t, v in scores.items() if v == best), key=lambda t: (runs[t]["dim"], runs[t]["lr"]))
    doc = dict(method="fair_embedllm", selection_hash=h, split="42", rows="validation only (test outcomes masked)",
               grid=grid, scores=scores, runs=runs, chosen=dict(dim=runs[tag]["dim"], lr=runs[tag]["lr"], tag=tag),
               rule="highest peak validation Dataset-Avg (mf.py's own criterion on the validation loader); ties: "
                    "smaller dim, then smaller lr", written_utc=utc_now())
    write_selection(env, "fair_embedllm", doc)
    return doc


def fair_embedllm(env, label, selection):
    import embedllm_wrap as M

    part = env.parts[label]
    s, chosen = env.settings, selection["chosen"]
    config = dict(arm="fair", router="embedllm", chosen=chosen, epochs=s["embedllm_epochs"], batch=s["embedllm_batch"],
                  split=part_hashes(part))
    h = env.run_hash("fair_embedllm", label, config, gpu=True)
    if env.done("fair_embedllm", label, h):
        return log(f"[fair_embedllm] {label}: done (same hash), skipped")
    clock = perf_counter()
    if label == "42":
        run = selection["runs"][chosen["tag"]]
        best_path = env.paths.root / run["best_path"]
        if file_sha256(best_path) != run["best_state_sha256"]:
            raise RuntimeError("The selected seed-42 state changed after the selection")
        model = M.rebuild_model(env.record_emb, part, chosen["dim"], env.device)
        training = dict(reused_training_from="selection run " + chosen["tag"], best_epoch=run["best_epoch"])
    else:
        masked = env.masked(np.concatenate([part["fit"], part["valid"]]))
        model, res = M.fair_train(masked, env.models, part, env.record_emb, chosen["dim"], chosen["lr"],
                                  env.workdir("fair_embedllm", label), env.device, num_epochs=s["embedllm_epochs"],
                                  batch_size=s["embedllm_batch"])
        best_path = res["best_path"]
        training = dict(best_epoch=res["best_epoch"], best_valid_dataset_avg_noisy=res["best_valid_dataset_avg_noisy"],
                        history=res["history"], sha256=res["sha256"])
    test_choice = M.fair_test(model, part, best_path, len(env.models), env.device, "test")
    valid_choice = M.fair_test(model, part, best_path, len(env.models), env.device, "valid")
    record = dict(method="fair_embedllm", label=label, run_hash=h, config=config, seconds=perf_counter() - clock,
                  training=training, best_state_sha256=file_sha256(best_path), gpu=env.versions.get("gpu"))
    env.save("fair_embedllm", label, record, test_rows=np.asarray(part["test"]), choice=test_choice,
             valid_rows=np.asarray(part["valid"]), valid_choice=valid_choice)
    if label != "42":
        prune(Path(best_path).parent, keep_suffixes=("_best.pth", ".log"))


def fair_graphrouter(env, label, task_mode):
    import torch

    import graphrouter_wrap as G

    method = "fair_graphrouter" if task_mode == "task" else "fair_graphrouter_const"
    part = env.parts[label]
    config_extra = dict(train_epoch=env.settings["graphrouter_epochs"])
    config = dict(arm="fair", router="graphrouter", task_mode=task_mode, overrides=config_extra,
                  base_config_sha256=file_sha256(G.GR / "configs" / "config.yaml"), split=part_hashes(part))
    h = env.run_hash(method, label, config, gpu=True, uses_costs=True)
    if env.done(method, label, h):
        return log(f"[{method}] {label}: done (same hash), skipped")
    clock = perf_counter()
    allowed = np.concatenate([part["fit"], part["valid"]])
    masked = env.masked(allowed)
    df, universe, qparts = G.fair_frame(masked, env.models, part, env.masked_costs(allowed))
    prompts = env.frame.prompt.to_numpy()[universe]
    query_emb, task_emb = G.query_task_matrices(env.table, prompts, env.frame.dataset_id.to_numpy()[universe],
                                                task_mode)
    work = env.workdir(method, label)
    cfg = G.paper_config(work / "best_model.pth", **config_extra)
    router, logger = G.run_router(df, query_emb, task_emb, env.table.model_matrix(env.models), env.models, cfg,
                                  env.device, parts=qparts)
    summary, hist = G.summarize(router, logger)
    gnn = router.GNN_predict
    gnn.model.load_state_dict(torch.load(cfg["model_path"], map_location=env.device))
    out = {}
    for name, data, rows in (("test", router.data_for_test, part["test"]), ("valid", router.data_for_GNN_validate,
                                                                             part["valid"])):
        qidx, picks = gnn.predict_picks(data)
        position = {int(r): k for k, r in enumerate(np.asarray(rows))}
        out[name] = G.picks_to_records([[int(r)] for r in universe], qidx, picks, position, len(rows))
        if (out[name] < 0).any():
            raise RuntimeError(f"{method} {label}: some {name} records got no pick")
    record = dict(method=method, label=label, run_hash=h, config=config, config_used=cfg,
                  seconds=perf_counter() - clock,
                  selection=dict(epoch=summary["best"]["epoch"], valid_sample_avg=summary["best"]["sample_avg"],
                                 valid_dataset_avg=summary["best"]["dataset_avg"],
                                 rule="graph_nn.py's own criterion (mean score of the picked model) on validation"),
                  history_sha256=summary["history_sha256"], best_state_sha256=file_sha256(cfg["model_path"]),
                  queries=len(universe), gpu=env.versions.get("gpu"), costs_sha256=env.costs_id,
                  cost_normalization="min-max per task over fit rows")
    env.save(method, label, record, test_rows=np.asarray(part["test"]), choice=out["test"],
             valid_rows=np.asarray(part["valid"]), valid_choice=out["valid"],
             history=np.stack([hist["test_result"], hist["test_accuracy"], hist["test_per_task_avg_acc"]]))


def stage_fair(env):
    router = env.args.router
    if router not in FAIR_ROUTERS:
        raise SystemExit(f"--router must be one of {FAIR_ROUTERS} for the fair arm")
    method = "fair_graphrouter_const" if router == "graphrouter_const" else None
    if method in env.settings.get("cut", {}):
        raise SystemExit(f"{method} is not run (Değişiklik 1): {env.settings['cut'][method]}")
    if router.startswith("graphrouter") and env.costs is None:
        load_real_costs(env)
    with _deterministic(env):
        if router == "avengers":
            chosen = select_avengers(env)["chosen"]
            for label in fair_labels(env, router):
                fair_avengers(env, label, chosen)
        elif router == "embedllm":
            selection = select_embedllm(env)
            for label in fair_labels(env, router):
                fair_embedllm(env, label, selection)
        else:
            for label in fair_labels(env, router):
                fair_graphrouter(env, label, "task" if router == "graphrouter" else "constant")


# ------------------------------------------------------------------------------------------------- controls

def stage_controls(env):
    import controls as K

    part = env.parts["42"]
    grid = list(env.settings["knn_k"])
    h = env.run_hash("ctrl_gte_knn:selection", "42", dict(grid=grid, split=part_hashes(part)))
    doc = read_selection(env, "ctrl_gte_knn", h)
    if doc is None:
        allowed = np.concatenate([part["fit"], part["valid"]])
        masked = env.masked(allowed, hide_prompts=True).loc[:, env.models].to_numpy(dtype=float)
        scores = {}
        datasets = env.frame.dataset_id.to_numpy()
        for k in grid:
            choice, _ = K.knn_route(env.record_emb, masked, part["fit"], part["valid"], k)
            scores[k] = C.dataset_avg(masked[part["valid"], choice], datasets[part["valid"]])
            log(f"[ctrl_gte_knn] grid k={k}: validation Dataset-Avg {scores[k]:.4f}")
        doc = dict(method="ctrl_gte_knn", selection_hash=h, split="42", grid=grid, scores=scores,
                   chosen=dict(k=K.select_k(scores)), rule="highest validation Dataset-Avg; ties: smaller k",
                   written_utc=utc_now())
        write_selection(env, "ctrl_gte_knn", doc)
    k = doc["chosen"]["k"]
    for label in fair_labels(env):
        part = env.parts[label]
        allowed = np.concatenate([part["fit"], part["valid"]])
        masked = env.masked(allowed).loc[:, env.models].to_numpy(dtype=float)
        config = dict(control="gte_knn", k=k, split=part_hashes(part))
        h = env.run_hash("ctrl_gte_knn", label, config)
        if not env.done("ctrl_gte_knn", label, h):
            clock = perf_counter()
            test_choice, _ = K.knn_route(env.record_emb, masked, part["fit"], part["test"], k)
            valid_choice, _ = K.knn_route(env.record_emb, masked, part["fit"], part["valid"], k)
            env.save("ctrl_gte_knn", label, dict(method="ctrl_gte_knn", label=label, run_hash=h, config=config,
                                                  seconds=perf_counter() - clock),
                     test_rows=np.asarray(part["test"]), choice=test_choice, valid_rows=np.asarray(part["valid"]),
                     valid_choice=valid_choice)
        config = dict(control="gte_head", recipe="E06 train.fit_arm('A')", device="cpu", split=part_hashes(part))
        h = env.run_hash("ctrl_gte_head", label, config)
        if not env.done("ctrl_gte_head", label, h):
            clock = perf_counter()
            test_choice, test_p, val_p, training = K.head_run(env.record_emb, masked, part, device="cpu")
            env.save("ctrl_gte_head", label, dict(method="ctrl_gte_head", label=label, run_hash=h, config=config,
                                                   seconds=perf_counter() - clock, training=training),
                     test_rows=np.asarray(part["test"]), choice=test_choice, test_probabilities=test_p,
                     valid_rows=np.asarray(part["valid"]), valid_probabilities=val_p)


# ------------------------------------------------------------------------------------------------- determinism

def determinism_check(env, router, epochs):
    """Değişiklik 1 (cut 1): instead of a full second seed-42 replication, the replication run of ``router`` on seed
    42 is trained twice for ``epochs`` epochs into two scratch roots; picks, per-epoch history and the saved states
    must be bit-identical. Result: results/determinism_<router>.json (in ``env.paths``)."""
    import shutil
    import tempfile

    if router not in ("embedllm", "graphrouter"):
        raise SystemExit("determinism: --router embedllm or graphrouter")
    if router == "graphrouter" and env.costs is None:
        load_real_costs(env)
    settings = dict(env.settings, embedllm_epochs=epochs, graphrouter_epochs=epochs)
    outputs, states = [], []
    scratch = Path(tempfile.mkdtemp(prefix=f"e08_det_{router}_"))
    clock = perf_counter()
    for k in (0, 1):
        sub = Env(env.args, Paths(scratch / f"run{k}"), env.record, settings, env.ctx, None, env.parts, env.costs,
                  env.costs_id)
        sub.table, sub.record_emb = env.table, env.record_emb
        with _deterministic(sub):
            if router == "embedllm":
                rep_embedllm(sub, "42", 1024, prune_after=False)
                method = "rep_embedllm_d1024"
            else:
                rep_graphrouter(sub, "42")
                method = "rep_graphrouter"
        with np.load(sub.paths.run_outputs(method, "42")) as data:
            outputs.append({k2: data[k2] for k2 in data.files})
        record = read_json(sub.paths.run_record(method, "42"))
        states.append(record.get("state_sha256") or record.get("best_state_sha256"))
    same = {key: bool(np.array_equal(outputs[0][key], outputs[1][key])) for key in outputs[0]}
    doc = dict(router=router, epochs=epochs, label="42", arrays_identical=same, all_identical=all(same.values())
               and states[0] == states[1], states=states, seconds=perf_counter() - clock, gpu=env.versions.get("gpu"),
               device=env.device, git_commit=env.record["git"]["commit"], written_utc=utc_now(),
               replaces="the seed-42 repeat run of the replication arm (Değişiklik 1, cut 1)")
    write_json(env.paths.results / f"determinism_{router}.json", doc)
    shutil.rmtree(scratch, ignore_errors=True)
    log(f"[determinism] {router} {epochs} epochs x 2: {'IDENTICAL' if doc['all_identical'] else 'DIFFERENT'} {same}")
    return doc


# ------------------------------------------------------------------------------------------------- eval

def repeat_checks(env):
    out = {}
    for method, key in (("rep_avengers", "choice"), ("rep_embedllm_d1024", "choice_peak"),
                        ("rep_graphrouter", "choice_peak")):
        a, b = env.paths.run_outputs(method, "42"), env.paths.run_outputs(method, REPEAT)
        if not (a.exists() and b.exists()):
            continue
        with np.load(a) as x, np.load(b) as y:
            ca, cb = x[key], y[key]
        ra, rb = read_json(env.paths.run_record(method, "42")), read_json(env.paths.run_record(method, REPEAT))
        out[method] = dict(agreement=float(np.mean(ca == cb)), identical=bool(np.array_equal(ca, cb)),
                           dataset_avg_42=ra["code_metrics"]["verdict"]["dataset_avg"],
                           dataset_avg_repeat=rb["code_metrics"]["verdict"]["dataset_avg"],
                           centers_identical=(ra.get("cluster", {}).get("centers_sha256") ==
                                              rb.get("cluster", {}).get("centers_sha256")) if "cluster" in ra else None)
    return out


def stage_eval(env):
    import scoring_e08 as S

    summary, routes, _ = S.evaluate(env.ctx, env.paths, parts=env.parts, log=log)
    summary["repeat_noise_floor"] = repeat_checks(env)
    for router in ("embedllm", "graphrouter"):
        path = env.paths.results / f"determinism_{router}.json"
        if path.exists():
            summary.setdefault("determinism", {})[router] = read_json(path)
    summary["not_run_degisiklik_1"] = env.settings.get("cut", {})
    for method in ("fair_avengers", "fair_embedllm", "ctrl_gte_knn"):
        path = env.paths.selection(method)
        if path.exists():
            summary.setdefault("selections", {})[method] = read_json(path)["chosen"]
    hashes = S.write_outputs(env.paths, summary, routes)
    return hashes


# ------------------------------------------------------------------------------------------------- inputs stages

def stage_texts(args, paths, record):
    ctx = C.load_inputs(args.inputs)
    descriptions = E.load_descriptions(models=ctx.models, datasets=sorted(set(ctx.frame.dataset_id)))
    entries = E.build_texts(ctx.frame, ctx.models, descriptions)
    info = E.write_texts(TEXTS, entries)
    smoke = E.smoke_subset(entries)
    smoke_info = E.write_texts(SMOKE_TEXTS, smoke, subset_of=E.texts_digest(entries))
    smoke_info["indices"] = [e["i"] for e in smoke]
    finish_stage(paths, "texts", record, output=info, smoke_subset=smoke_info, inputs=ctx.source,
                 descriptions_sha256=descriptions["file_sha256"],
                 privacy="the text files contain benchmark prompt text: never committed; move only by private "
                         "transfer (Modal volume e08-io)")
    write_json(paths.results / "texts_manifest.json", dict(full=info, smoke50=smoke_info,
                                                            git=record["git"], written_utc=utc_now()))
    log(f"[texts] {info['count']} texts {info['kinds']}, digest {info['digest'][:12]}; smoke subset "
        f"{smoke_info['count']} texts")


def stage_costs(args, paths, record):
    import bench_costs

    ctx = C.load_inputs(args.inputs)
    cost, files, problems = bench_costs.build_costs(ctx.frame, ctx.models, log=log)
    if problems:
        raise RuntimeError(f"Cost export refused: {problems[:10]}")
    output = bench_costs.write_costs(ctx.frame, ctx.models, cost)
    doc = dict(output=output, files=files, inputs=ctx.source["json_sha256"], git=record["git"], written_utc=utc_now(),
               rule="per (dataset, split, model): the latest non-demo result file by filename timestamp "
                    "(benchmark BaselineDataLoader); every score equals the E07 outcome matrix; records in "
                    "ascending index order in every file")
    write_json(paths.results / "costs_manifest.json", doc)
    finish_stage(paths, "costs", record, output=output, n_files=len(files))
    log(f"[costs] {len(files)} result files, cost matrix {cost.shape}, total {cost.sum():.4f} USD")


def stage_embed_import(args, paths, record):
    """A fetched Modal output folder: the full list becomes an embedding table (manifest + checks); a subset run
    (the 50-text smoke, the 500-text sensitivity job) is recorded as results/embedding_<name>.json."""
    import json

    entries, json_sha = E.read_texts(TEXTS)
    source = Path(args.source)
    meta = json.loads((source / "meta.json").read_text(encoding="utf-8"))
    if meta.get("subset") not in (None, "all"):
        matrix = np.load(source / "embeddings.npy", allow_pickle=False)
        problems, norms = E.verify_matrix(matrix, len(meta["indices"]) * len(meta.get("variants", [None])))
        by_i = {e["i"]: e for e in entries}
        subset_digest = E.texts_digest([by_i[i] for i in meta["indices"]])
        if meta.get("texts_digest") not in (subset_digest, E.texts_digest(entries)):
            problems.append("the embedded texts are not the local text list's texts at these indices")
        doc = dict(name=args.embeddings, subset=meta.get("subset"), problems=problems, norms_check=norms,
                   embeddings_file_sha256=file_sha256(source / "embeddings.npy"),
                   meta_file_sha256=file_sha256(source / "meta.json"),
                   meta={k: v for k, v in meta.items() if k not in ("token_counts",)}, imported_utc=utc_now())
        write_json(paths.results / f"embedding_{args.embeddings}.json", doc)
        return log(f"[embed-import] {args.embeddings}: subset run recorded ({len(meta['indices'])} texts, problems "
                   f"{problems or 'none'})")
    table, manifest = E.import_embeddings(source, entries, json_sha)
    target = paths.embeddings(args.embeddings)
    if source.resolve() != target.resolve():
        target.mkdir(parents=True, exist_ok=True)
        for name in ("embeddings.npy", "meta.json"):
            shutil.copyfile(source / name, target / name)
    manifest["name"] = args.embeddings
    smoke = paths.embeddings("smoke50") / "embeddings.npy"
    if smoke.exists():  # the Modal smoke embedded 50 of these texts in other batches: how close are they?
        smoke_meta = json.loads((smoke.parent / "meta.json").read_text(encoding="utf-8"))
        a = np.load(smoke).astype(np.float64)
        b = table.matrix[np.asarray(smoke_meta["indices"])].astype(np.float64)
        cos = (a * b).sum(axis=1) / np.linalg.norm(a, axis=1) / np.linalg.norm(b, axis=1)
        manifest["smoke50_vs_this"] = dict(cos_min=float(cos.min()), cos_mean=float(cos.mean()),
                                           identical_rows=int((a == b).all(axis=1).sum()))
    write_json(paths.results / f"embedding_manifest_{args.embeddings}.json", manifest)
    finish_stage(paths, f"embed_import_{args.embeddings}", record, manifest=manifest)
    log(f"[embed-import] {args.embeddings}: {manifest['rows']} x {manifest['dim']}, "
        f"sha {manifest['embeddings_file_sha256'][:12]}")


def stage_logs(args, paths):
    import subprocess

    target = paths.root / "logs" / (args.log_subdir or "run")
    target.mkdir(parents=True, exist_ok=True)
    for source in sorted(Path(args.log_dir).glob("*.log")):
        dest = target / source.name
        tracked = subprocess.run(["git", "ls-files", "--error-unmatch", str(dest)], cwd=C.REPO_ROOT,
                                 capture_output=True).returncode == 0
        if tracked:
            log(f"[logs] {dest.name} is tracked by Git: not overwritten")
            continue
        tmp = dest.with_name(f".{dest.name}.tmp")
        shutil.copyfile(source, tmp)
        tmp.replace(dest)
        log(f"[logs] {source} -> {paths.relative(dest)}")


# ------------------------------------------------------------------------------------------------- smoke / probe

def smoke_parts(ctx, per_dataset=(5, 2, 3), seed=0):
    """~160 records: per dataset 5 fit + 2 validation prompts from seed 42's inner partition and 3 of its test
    prompts (so the GraphRouter sequential 70/30 split recovers the subset split); plus a LiveCodeBench-held-out
    run on the same records."""
    rng = np.random.default_rng(seed)
    frame, full = ctx.frame, ctx.parts["42"]
    groups = {}
    for name in ("fit", "valid", "test"):
        for row in full[name]:
            groups.setdefault((name, frame.dataset_id.iat[row], frame.prompt.iat[row]), []).append(int(row))
    chosen = {"fit": [], "valid": [], "test": []}
    for dataset in sorted(set(frame.dataset_id.iloc[full["test"]])):
        for name, n in zip(("fit", "valid", "test"), per_dataset):
            keys = sorted(k for k in groups if k[0] == name and k[1] == dataset)
            for i in rng.choice(len(keys), size=min(n, len(keys)), replace=False):
                chosen[name].extend(groups[keys[int(i)]])
    part = {k: np.sort(np.asarray(v, dtype=np.int64)) for k, v in chosen.items()}
    part["train"] = np.sort(np.concatenate([part["fit"], part["valid"]]))
    part["seed"] = 42
    lcb = frame.dataset_id.to_numpy() == "livecodebench"
    every = np.sort(np.concatenate([part["train"], part["test"]]))
    held = dict(seed=42, test=every[lcb[every]], fit=part["fit"][~lcb[part["fit"]]],
                valid=part["valid"][~lcb[part["valid"]]])
    held["train"] = np.sort(np.concatenate([held["fit"], held["valid"]]))
    return {"42": part, "livecodebench": held}


def stage_smoke(args):
    clock = perf_counter()
    root = Path(tempfile.mkdtemp(prefix="e08_smoke_"))
    paths = Paths(root)
    record = begin_stage("smoke", require_clean=False)
    ctx = C.load_inputs(args.inputs)
    parts = smoke_parts(ctx)
    rows = np.unique(np.concatenate([np.concatenate([p["fit"], p["valid"], p["test"]]) for p in parts.values()]))
    descriptions = E.load_descriptions(models=ctx.models, datasets=sorted(set(ctx.frame.dataset_id)))
    entries = E.build_texts(ctx.frame, ctx.models, descriptions)
    keep = set(ctx.frame.prompt.iloc[rows])
    entries = [e for e in entries if e["kind"] != "prompt" or e["text"] in keep]
    table = E.standin_table(entries)
    sub_frame_table = E.EmbeddingTable(entries, table.matrix, table.name, table.meta)
    env = Env(args, paths, record, smoke_settings(), ctx, None, parts)
    env.table = sub_frame_table
    emb = np.zeros((len(ctx.frame), table.dim), dtype=np.float32)
    emb[rows] = sub_frame_table.for_texts(ctx.frame.prompt.iloc[rows].tolist())
    env.record_emb = emb
    if COSTS.exists() and (REAL.results / "costs_manifest.json").exists():
        load_real_costs(env)
        cost_note = "real cost file"
    else:
        env.costs = np.random.default_rng(1).uniform(0, 1e-3, size=(len(ctx.frame), len(ctx.models)))
        env.costs_id, cost_note = "synthetic-uniform-seed1", "synthetic costs (no inputs/e08_costs.npz yet)"
    timings = {}
    with heavy_lock("e08 smoke"):
        for stage, routers in (("replicate", REP_ROUTERS), ("fair", FAIR_ROUTERS)):
            for router in routers:
                env.args.router = router
                t = perf_counter()
                (stage_replicate if stage == "replicate" else stage_fair)(env)
                timings[f"{stage}:{router}"] = perf_counter() - t
        t = perf_counter()
        stage_controls(env)
        timings["controls"] = perf_counter() - t
    t = perf_counter()
    hashes = stage_eval(env)
    timings["eval"] = perf_counter() - t
    summary = read_json(paths.results / "summary.json")
    report = dict(root=str(root), git=record["git"], submodule=record["submodule"], rows=int(len(rows)),
                  parts={k: {n: int(len(v)) for n, v in p.items() if n != "seed"} for k, p in parts.items()},
                  device=env.device, gpu=env.versions.get("gpu"), embeddings="stand-in random unit vectors (3584)",
                  costs=cost_note, timings_s=timings, total_s=perf_counter() - clock, outputs=hashes,
                  methods={label: {m: round(v["dataset_avg"], 4) for m, v in summary["per_split"][label]["metrics"].items()}
                           for label in summary["per_split"]},
                  replication=summary.get("replication"), repeats=summary.get("repeat_noise_floor"),
                  selections=summary.get("selections"))
    write_json(root / "smoke_report.json", report)
    report["pruned_bytes"] = prune(paths.work, keep_suffixes=(".log", ".json"))
    log("SMOKE REPORT " + str(report))
    print((paths.results / "tables.md").read_text(encoding="utf-8"))


def stage_probe(args):
    """Full-size seed-42 timing with stand-in embeddings: Avengers k-means (k=64), EmbedLLM 2 and 6 epochs (both
    dims), GraphRouter 20 and 120 epochs, both controls. Writes nothing into the repository."""
    import avengers_wrap as A
    import controls as K
    import embedllm_wrap as M
    import graphrouter_wrap as G

    root = Path(tempfile.mkdtemp(prefix="e08_probe_"))
    record = begin_stage("probe", require_clean=False)
    ctx = C.load_inputs(args.inputs)
    descriptions = E.load_descriptions(models=ctx.models, datasets=sorted(set(ctx.frame.dataset_id)))
    table = E.standin_table(E.build_texts(ctx.frame, ctx.models, descriptions))
    env = Env(args, Paths(root), record, real_settings(), ctx, table)
    part = ctx.parts["42"]
    out = dict(gpu=env.versions.get("gpu"), device=env.device)
    costs = np.zeros((len(ctx.frame), len(ctx.models)))
    with heavy_lock("e08 probe"), _deterministic(env):
        t = perf_counter()
        rows = np.concatenate([part["train"], part["test"]])
        A.replicate(ctx.frame, ctx.models, part["train"], part["test"], 42, env.vectors(rows), root / "av", A.PAPER)
        out["avengers_replication_s"] = perf_counter() - t
        all_rows = np.sort(rows)
        files = M.write_replication_inputs(ctx.frame, ctx.models, all_rows, part["train"], part["test"],
                                           env.vectors(all_rows), root / "mf")
        for dim in M.DIMS:
            for epochs in (2, 6):  # the difference gives the per-epoch time without the set-up
                t = perf_counter()
                M.run_mf(files["files"]["train_ours.csv"], files["files"]["test_ours.csv"],
                         files["question_embeddings"], dim, 1e-4, root / f"mf{dim}_{epochs}", env.device,
                         num_epochs=epochs)
                out[f"embedllm_d{dim}_{epochs}epochs_s"] = perf_counter() - t
            out[f"embedllm_d{dim}_s_per_epoch"] = (out[f"embedllm_d{dim}_6epochs_s"] - out[f"embedllm_d{dim}_2epochs_s"]) / 4
        df, queries = G.replication_frame(ctx.frame, ctx.models, part["train"], part["test"], costs)
        q, tk = G.query_task_matrices(table, [x["prompt"] for x in queries], [x["task_id"] for x in queries], "task")
        for epochs in (20, 120):  # the difference gives the per-epoch time without the set-up
            t = perf_counter()
            G.run_router(df, q, tk, table.model_matrix(ctx.models), ctx.models,
                         G.paper_config(root / "gr.pth", train_epoch=epochs), env.device)
            out[f"graphrouter_{epochs}epochs_s"] = perf_counter() - t
        out["graphrouter_s_per_epoch"] = (out["graphrouter_120epochs_s"] - out["graphrouter_20epochs_s"]) / 100
        t = perf_counter()
        K.knn_route(env.record_emb, ctx.labels, part["fit"], part["test"], 32)
        out["knn_s"] = perf_counter() - t
        t = perf_counter()
        K.head_run(env.record_emb, ctx.labels, part)
        out["head_s"] = perf_counter() - t
    write_json(root / "probe.json", out)
    prune(root, keep=("probe.json",), keep_suffixes=(".log",))
    log("PROBE " + str(out))


# ------------------------------------------------------------------------------------------------- main

def parse_args(argv=None):
    env = os.environ.get
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stage", required=True, choices=STAGES)
    parser.add_argument("--router", default=None)
    parser.add_argument("--inputs", default=env("E08_INPUTS", str(C.INPUTS)))
    parser.add_argument("--embeddings", default=env("E08_EMBEDDINGS", "primary"),
                        help="embedding variant name (.cache/embeddings/<name>; primary or a preregistered variant)")
    parser.add_argument("--source", default=None, help="embed-import: the fetched Modal output folder")
    parser.add_argument("--splits", nargs="*", default=None, help="restrict to these runs (default: all)")
    parser.add_argument("--no-repeat", action="store_true", help="replicate: skip the seed-42 repeat run")
    parser.add_argument("--device", default=env("E08_DEVICE", "auto"), help="auto | cuda | cpu")
    parser.add_argument("--log-dir", default=env("E08_LOG_DIR", str(Path(tempfile.gettempdir()) / "e08_runs")))
    parser.add_argument("--log-subdir", default=None)
    parser.add_argument("--epochs", type=int, default=300, help="determinism: epochs per run (Değişiklik 1: 300)")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    paths = REAL
    if args.stage == "smoke":
        return stage_smoke(args)
    if args.stage == "probe":
        return stage_probe(args)
    if args.stage == "logs":
        return stage_logs(args, paths)
    record = begin_stage(args.stage, require_clean=True)
    if args.stage == "texts":
        return stage_texts(args, paths, record)
    if args.stage == "costs":
        with heavy_lock("e08 costs export (RAM)"):
            return stage_costs(args, paths, record)
    if args.stage == "embed-import":
        return stage_embed_import(args, paths, record)
    if args.embeddings != "primary":  # the preregistered second embedding variant gets its own output root
        if args.stage in ("fair", "controls"):
            raise SystemExit(f"--stage {args.stage} runs on the primary embeddings only (preregistration 2); "
                             f"got --embeddings {args.embeddings}")
        paths = Paths(REAL.root / "variants" / args.embeddings)
    env = load_env(args, paths, record, real_settings())
    name = f"{args.stage}_{args.router}" if args.router else args.stage
    clock = perf_counter()
    with heavy_lock(f"e08 {name}"):
        if args.stage == "replicate":
            stage_replicate(env)
        elif args.stage == "fair":
            stage_fair(env)
        elif args.stage == "controls":
            stage_controls(env)
        elif args.stage == "determinism":
            determinism_check(env, args.router, args.epochs)
    hashes = stage_eval(env) if args.stage == "eval" else None
    finish_stage(paths, name, record, embeddings=env.emb_id, inputs=env.ctx.source, settings=env.settings,
                 outputs_sha256=hashes, seconds=perf_counter() - clock)


if __name__ == "__main__":
    main()
