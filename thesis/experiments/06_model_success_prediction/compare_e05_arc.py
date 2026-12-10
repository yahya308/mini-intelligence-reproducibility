"""Transfer the legacy E05 head+tail hybrid to ARC using the original E05 environment."""

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from hashlib import file_digest
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd

from data import E05, EXPERIMENT, FRESH_DATASET, KEY, arc_frame, candidate_models
from provenance import loaded_sources, start_record

# E05 and E06 each define evaluate.py. These imports refer to E05's unmodified evaluation.
sys.path.insert(0, str(E05))
from evaluate_secondary import (HYBRIDS, KNN_WEIGHTS, LEVELS, TYPES, combined_choices, encode_columns,
                                fit_cells, grouped_folds, score_table, validate_weights)
from bench_inputs import load_frame
from knn_baseline import TOKENIZER_REVISION, load_tokenizer, neighbor_scores, prepare_texts
from huggingface_hub import hf_hub_download

FIT = EXPERIMENT / ".cache/arc_e05_fit.npz"
FIT_INFO = EXPERIMENT / "results/arc_e05_fit.json"
SIGNALS = EXPERIMENT / "artifacts/arc_e05_signals.csv"
ROUTES = EXPERIMENT / "artifacts/arc_e05_hybrid.csv"
SUMMARY = EXPERIMENT / "results/arc_e05_summary.json"
BASE_SIGNALS = E05 / "artifacts/e05_laya_predictions.csv"
RUN_INFO = EXPERIMENT / "results/arc_e05_run_info.json"
PACKAGES = ("laya", "torch", "numpy", "pandas", "scikit-learn", "tokenizers", "huggingface-hub")


def hash_file(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def put(path, writer):
    path.parent.mkdir(parents=True, exist_ok=True)
    # Preserve .npz extension for numpy's file-name handling.
    tmp = path.with_name(f".{os.getpid()}-{path.name}")
    try:
        writer(tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def put_json(path, obj):
    put(path, lambda tmp: tmp.write_text(json.dumps(obj, indent=2, allow_nan=False)+"\n",encoding="utf8"))


def record_stage(stage, record, outputs):
    """Add one stage's provenance to RUN_INFO; records of the other stages are kept as written."""
    record.update(finished_utc=datetime.now(timezone.utc).isoformat(),
                  installed_versions={name: metadata.version(name) for name in PACKAGES},
                  loaded_source_sha256=loaded_sources(),
                  outputs_sha256={path.relative_to(EXPERIMENT).as_posix(): hash_file(path) for path in outputs})
    info = json.loads(RUN_INFO.read_text(encoding="utf8")) if RUN_INFO.exists() else {"stages": {}}
    info["stages"][stage] = record
    put_json(RUN_INFO, info)


def fit():
    record = start_record("compare_e05_arc.py fit")
    models = candidate_models()
    base = load_frame()
    arc = arc_frame(models[:1], outcomes=False)
    train = np.flatnonzero(~base.prompt.isin(arc.prompt))
    labels = pd.read_csv(BASE_SIGNALS).set_index(KEY).loc[pd.MultiIndex.from_frame(base[KEY])]
    cats = encode_columns(labels, "headtail", "category", TYPES)
    difficulty = encode_columns(labels, "headtail", "difficulty", LEVELS)
    y = base[models].to_numpy()
    texts = prepare_texts([*base.prompt, *arc.prompt], load_tokenizer())["head_tail"]
    # The cached file load_tokenizer() reads; its snapshot folder name is the revision actually used.
    tokenizer_file = Path(hf_hub_download("convaiinnovations/laya", "tokenizer/tokenizer.json",
                                          revision=TOKENIZER_REVISION, local_files_only=True))
    train_texts = np.array(texts[:len(base)], dtype=object)
    arc_texts = texts[len(base):]
    folds = grouped_folds(base.prompt.iloc[train].to_numpy(), 42)
    weights, cv = validate_weights(y, cats, difficulty, train_texts, train, folds)
    lexical = neighbor_scores(train_texts[train], y[train], arc_texts)
    strength = HYBRIDS["hybrid_difficulty"]
    tables = np.stack([score_table(fit_cells(y[train], c[train], d[train]), strength)
                       for c, d in zip(cats, difficulty, strict=True)])
    weight = weights["hybrid_difficulty"]
    put(FIT, lambda p: np.savez_compressed(p, tables=tables, prior=y[train].mean(axis=0),
                                           lexical=lexical, weight=weight, models=np.array(models),
                                           record_index=arc.record_index.to_numpy()))
    put_json(FIT_INFO, {"checkpoint":tokenizer_file.parents[1].name, "fit_queries":len(train), "arc_queries":len(arc),
                        "validation_seed":42, "candidate_weights":KNN_WEIGHTS, "selected":weight,
                        "inner_cv":cv["hybrid_difficulty"], "shrinkage":strength,
                        "fit_sha256":hash_file(FIT), "base_signals_sha256":hash_file(BASE_SIGNALS)})
    record.update(tokenizer_revision=tokenizer_file.parents[1].name, tokenizer_sha256=hash_file(tokenizer_file))
    record_stage("fit", record, [FIT, FIT_INFO])
    print(f"E05 fit on {len(train)} training queries, selected kNN weight {weight}",flush=True)


def extract_signals():
    record = start_record("compare_e05_arc.py signals")
    # E05's CUDA wrapper composes its prompts from exact token IDs and uses the pinned fast path.
    sys.path.insert(0, str(E05))
    import run as legacy

    if legacy.REVISION != TOKENIZER_REVISION or legacy.laya.__version__ != "0.3.20":
        raise ValueError("Use the legacy E05 Laya 0.3.20 environment")
    snapshot = legacy.snapshot_download(legacy.CHECKPOINT, revision=legacy.REVISION, local_files_only=True,
                                        allow_patterns=["rl_agent_config.json", "model.safetensors",
                                                        "tokenizer/*", "encoder/*"])
    agent = legacy.laya.load(snapshot, device="cuda", fast=True)
    if agent.device.type != "cuda" or agent._fast is None:
        raise ValueError("E05 CUDA fast path unavailable")
    frame = arc_frame(candidate_models()[:1], outcomes=False)
    states = []
    for i in range(0,len(frame),128):
        texts = [s.replace(agent.tok.mask_token, " ") for s in frame.prompt.iloc[i:i+128]]
        states.extend(legacy.query_views(ids)[1] for ids in agent.tok(texts, add_special_tokens=False)["input_ids"])
    out = frame[KEY].copy()
    for order, seed in enumerate(legacy.ORDER_SEEDS):
        questions = {"category": legacy.task_question(legacy.task_type_order(seed)),
                     "difficulty": legacy.difficulty_question(order)}
        for signal, question in questions.items():
            template = legacy.question_template(agent, question)
            out[f"headtail_{signal}_o{order}"] = legacy.infer(agent, states, template)
            print(f"E05 ARC {signal} order {order} complete",flush=True)
    put(SIGNALS, lambda p: out.to_csv(p,index=False,lineterminator="\n"))
    snapshot = Path(snapshot)
    record.update(laya_version=legacy.laya.__version__, laya_model_revision=snapshot.name,
                  weights_sha256=hash_file(snapshot / "model.safetensors"), fast_path=agent._fast is not None,
                  torch_version=str(legacy.torch.__version__), device=legacy.torch.cuda.get_device_name())
    record_stage("signals", record, [SIGNALS])


def score():
    record = start_record("compare_e05_arc.py score")
    models = candidate_models()
    frame = arc_frame(models, outcomes=True)
    keys = pd.MultiIndex.from_frame(frame[KEY])
    signals_run = json.loads(RUN_INFO.read_text(encoding="utf8"))["stages"].get("signals") if RUN_INFO.exists() else None
    if signals_run is None or signals_run["outputs_sha256"].get(SIGNALS.relative_to(EXPERIMENT).as_posix()) != hash_file(SIGNALS):
        raise ValueError("ARC signals have no matching signals-stage record; run --stage signals first")
    labels = pd.read_csv(SIGNALS).set_index(KEY)
    if not labels.index.is_unique or len(labels) != len(keys) or not keys.isin(labels.index).all():
        raise ValueError("ARC signal population does not match benchmark")
    labels = labels.loc[keys]
    cats = encode_columns(labels, "headtail", "category", TYPES)
    diffs = encode_columns(labels, "headtail", "difficulty", LEVELS)
    info = json.loads(FIT_INFO.read_text(encoding="utf8"))
    if info["fit_sha256"] != hash_file(FIT) or info["base_signals_sha256"] != hash_file(BASE_SIGNALS):
        raise ValueError("E05 fit files changed")
    with np.load(FIT,allow_pickle=False) as cache:
        if cache["models"].tolist()!=models or not np.array_equal(cache["record_index"],frame.record_index):
            raise ValueError("ARC fit model names or query row order changed")
        table = cache["tables"][np.arange(3)[:,None],cats,diffs]
        selected = combined_choices(cache["lexical"],table,float(cache["weight"]),cache["prior"])
    route = frame[KEY].copy()
    for order, index in enumerate(selected):
        route[f"hybrid_difficulty_model_o{order}"] = np.asarray(models)[index]
    route["hybrid_difficulty"] = frame[models].to_numpy()[np.arange(len(frame)),selected].mean(axis=0)
    put(ROUTES, lambda p: route.to_csv(p,index=False,lineterminator="\n"))
    put_json(SUMMARY, {"dataset": FRESH_DATASET, "queries":len(frame), "sample_avg":float(route.hybrid_difficulty.mean()),
                       "dataset_avg":float(route.hybrid_difficulty.mean()), "checkpoint":signals_run["laya_model_revision"],
                       "training":info, "signals_sha256":hash_file(SIGNALS), "routes_sha256":hash_file(ROUTES)})
    record_stage("score", record, [ROUTES, SUMMARY])
    print(f"ARC: E05 hybrid {route.hybrid_difficulty.mean():.4%}",flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["fit","signals","score","all"], default="all")
    stage = parser.parse_args().stage
    if stage in {"fit","all"}:
        fit()
    if stage in {"signals","all"}:
        extract_signals()
    if stage in {"score","all"}:
        score()
