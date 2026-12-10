"""E07 orchestrator: one stage per invocation.

Stages (README "Yeniden çalıştırma"):

    frozen    F423 and Ffull: E06 feature extraction for both views + E06-A head, 7 runs each   (GPU)
    lr        stage 0: the deep variant on the seed-42 inner fit/validation partition, encoder lr grid;
              validation only, never touches test rows                                      (GPU)
    deep423   D423, 7 runs, encoder lr from stage 0                                         (GPU)
    deepfull  Dfull, 7 runs, encoder lr from stage 0                                        (GPU)
    eval      scores, contrasts, bootstrap, tables                                          (CPU)
    logs      copy the stage logs from --log-dir into logs/run_<GPU name>/ (never overwrites tracked files)
    smoke     tiny end-to-end (all 4 arms, 1 epoch, real long prompts) into a temp folder   (GPU)

run.py only orchestrates; every rule that affects a model or its predictions lives in recipe.py and the
modules it calls, whose SHA-256 enters each run's configuration hash (pipeline.TRAIN_SOURCES).

Every run writes its outputs atomically (temp file, then rename) and is skipped when a finished output with the
same configuration hash exists, so a crash loses only the current run. Main stages refuse to run on a dirty Git
tree. Every option also reads an environment variable (E07_DEEP, E07_AMP, E07_INPUTS, E07_OUT, E07_LOG_DIR,
E07_VRAM_CAP, E07_GC_TOKENS, E07_SAVE_CHECKPOINT_FOR).
"""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # before torch starts CUDA (deterministic cuBLAS)

import argparse  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
from pathlib import Path  # noqa: E402
from time import perf_counter  # noqa: E402

import numpy as np  # noqa: E402

from pipeline import (ARM_VIEW, LR_SELECTION_SPLIT, REAL, SPLIT_ORDER, Paths, begin_stage,  # noqa: E402
                      check_consistency, file_sha256, finish_stage, index_sha256, read_json, save_npz, setup_torch,
                      stable_hash, torch_save, utc_now, versions, write_json)
import recipe  # noqa: E402
from datasource import load_context  # noqa: E402
from views import (build_inputs, e06_headtail_hash, e06_recorded_headtail_hash, load_tokenizer,  # noqa: E402
                   tokenize)

STAGES = ("frozen", "lr", "deep423", "deepfull", "eval", "logs", "smoke")
DEEP_ARMS = {"deep423": "D423", "deepfull": "Dfull"}


def log(message):
    print(message, flush=True)


def default_log_dir():
    return Path(tempfile.gettempdir()) / "e07_runs"


def parse_args(argv=None):
    env = os.environ.get
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stage", required=True, choices=STAGES)
    parser.add_argument("--deep", choices=("lora", "full"), default=env("E07_DEEP"),
                        help="deep variant; required for lr, deep423, deepfull and smoke")
    parser.add_argument("--amp", choices=("bf16", "fp16"), default=env("E07_AMP", "bf16"))
    parser.add_argument("--inputs", default=env("E07_INPUTS", "bench"),
                        help="'bench' (E06 loader over data/) or an export file from export_inputs.py")
    parser.add_argument("--out", type=Path, default=env("E07_OUT"),
                        help="output root (results/, artifacts/, .cache/); default: the experiment folder "
                             "(smoke: a temp folder)")
    parser.add_argument("--log-dir", type=Path, default=env("E07_LOG_DIR", str(default_log_dir())))
    parser.add_argument("--log-subdir", default=env("E07_LOG_SUBDIR"),
                        help="logs stage: folder under logs/ (default: run_<GPU name>)")
    parser.add_argument("--vram-cap", default=env("E07_VRAM_CAP", "auto"), help="auto | none | GiB")
    parser.add_argument("--gc-tokens", type=int, default=int(env("E07_GC_TOKENS", "2048")),
                        help="checkpoint micro-batches with more padded tokens than this (recipe: 2048)")
    parser.add_argument("--save-checkpoint-for", default=env("E07_SAVE_CHECKPOINT_FOR", ""),
                        help="full fine-tuning only: comma list of runs to save (e.g. 'arcc' or 'Dfull:arcc'); "
                             "LoRA and frozen-head checkpoints are always saved")
    parser.add_argument("--micro-cap", type=int, default=2048, help="padded tokens per micro-batch (recipe: 2048)")
    parser.add_argument("--smoke-max-content", type=int, default=None,
                        help="smoke only: use only prompts with at most this many content tokens")
    parser.add_argument("--smoke-lr", type=float, default=None, help="smoke only: skip the mini stage 0, use this lr")
    args = parser.parse_args(argv)
    if args.stage in ("lr", "deep423", "deepfull", "smoke") and args.deep is None:
        parser.error("--deep {lora,full} is required for this stage (README: hardware and deep-variant decision)")
    if args.stage != "smoke" and (args.micro_cap != 2048 or args.smoke_max_content or args.smoke_lr):
        parser.error("--micro-cap, --smoke-max-content and --smoke-lr are smoke-test options only")
    return args


# ----------------------------------------------------------------------------------------------- shared setup

class Env:
    """Inputs every stage shares: provenance, torch setup, verified E06 context and token views."""

    def __init__(self, args, paths, stage, require_clean, gpu):
        self.args, self.paths, self.stage = args, paths, stage
        self.record = begin_stage(stage, require_clean)
        self.record.update(argv=sys.argv, options={k: str(v) for k, v in vars(args).items()}, output_root=str(paths.root))
        self.torch_info = setup_torch(args.vram_cap) if gpu else None
        self.gpu = self.torch_info["gpu"] if gpu else None
        if gpu and args.amp == "bf16" and not self.torch_info["bf16_supported"]:
            raise RuntimeError(f"{self.gpu} (compute capability {self.torch_info['gpu_capability']}) has no native "
                               "bf16; use --amp fp16 for every stage of this 2x2")
        clock = perf_counter()
        self.ctx = load_context(args.inputs)
        self.models = self.ctx.models
        self.labels = self.ctx.labels
        self.tokenizer = load_tokenizer()
        self.contents = tokenize(self.ctx.prompts, self.tokenizer)
        if e06_headtail_hash(self.contents) != e06_recorded_headtail_hash():
            raise ValueError("Token ids of the 423 view differ from E06's (features_info.json headtail_ids_sha256)")
        self.content_len = np.asarray([len(ids) for ids in self.contents])
        self.ids = dict(cls=self.tokenizer.cls_token_id, sep=self.tokenizer.sep_token_id, pad=self.tokenizer.pad_token_id)
        self.record.update(input_source=self.ctx.source, torch_setup=self.torch_info, versions=versions(),
                           token_check="423-view ids equal E06 headtail_ids_sha256", load_seconds=perf_counter() - clock)
        log(f"[{stage}] {len(self.ctx.frame)} rows from {self.ctx.source['kind']}, GPU {self.gpu}, amp {args.amp}")

    def inputs(self, view):
        built = build_inputs(self.contents, view, self.ids["cls"], self.ids["sep"])
        if built["guard_count"]:
            raise ValueError(f"{built['guard_count']} prompts exceed the full-view limit; protocol assumed none")
        return built

    def encoder_meta(self):
        from encoder import LAYA_GIT, LAYA_VERSION, MODEL_ID, REVISION, WEIGHTS_SHA256  # E06

        return dict(model=MODEL_ID, revision=REVISION, weights_sha256=WEIGHTS_SHA256, laya_version=LAYA_VERSION,
                    laya_git=LAYA_GIT)

    def load_encoder(self):
        from deep_model import load_base_encoder

        encoder, agent_tok = load_base_encoder("cuda")
        if (agent_tok.cls_token_id, agent_tok.sep_token_id, agent_tok.pad_token_id) != tuple(self.ids.values()):
            raise ValueError("Laya agent tokenizer special ids differ")
        return encoder


# ----------------------------------------------------------------------------------------------- files

def run_done(paths, arm, label, run_hash):
    record_path, outputs = paths.run_record(arm, label), paths.run_outputs(arm, label)
    if not record_path.exists() or not outputs.exists():
        return False
    record = read_json(record_path)
    return record.get("run_hash") == run_hash and file_sha256(outputs) == record["outputs"]["sha256"]


def save_run(paths, arm, label, record, val_rows, val_p, test_rows, test_p):
    out = paths.run_outputs(arm, label)
    save_npz(out, valid_rows=np.asarray(val_rows), valid_probabilities=val_p.astype(np.float32),
             test_rows=np.asarray(test_rows), test_probabilities=test_p.astype(np.float32))
    record["outputs"] = dict(path=paths.relative(out), sha256=file_sha256(out))
    record["finished_utc"] = utc_now()
    write_json(paths.run_record(arm, label), record)


def checkpoint_entry(paths, path, fmt):
    return dict(path=paths.relative(path), sha256=file_sha256(path), bytes=path.stat().st_size, format=fmt)


def collect_arm(env, paths, arm, labels):
    """One compressed float32 probability file per arm, rows in E06 order (split order, then test index order)."""
    from data import KEY  # E06

    frame = env.ctx.frame
    chunks, run_hashes, records = [], {}, {}
    for label in labels:
        record = read_json(paths.run_record(arm, label))
        outputs = paths.run_outputs(arm, label)
        if file_sha256(outputs) != record["outputs"]["sha256"]:
            raise ValueError(f"{outputs} differs from its run record")
        with np.load(outputs) as arrays:
            rows, probs = arrays["test_rows"], arrays["test_probabilities"]
        keys = frame.iloc[rows][KEY]
        chunks.append((label, keys, probs))
        run_hashes[label], records[label] = record["run_hash"], record
    target = paths.artifacts / f"probs_{arm}.npz"
    save_npz(target, probabilities=np.concatenate([c[2] for c in chunks]).astype(np.float32),
             model_names=np.asarray(env.models),
             split_id=np.concatenate([np.full(len(c[1]), c[0]) for c in chunks]),
             dataset_id=np.concatenate([c[1].dataset_id.to_numpy(dtype=str) for c in chunks]),
             split=np.concatenate([c[1].split.to_numpy(dtype=str) for c in chunks]),
             record_index=np.concatenate([c[1].record_index.to_numpy(dtype=np.int64) for c in chunks]))
    first = records[labels[0]]
    meta = dict(arm=arm, view=ARM_VIEW[arm], splits=list(labels), run_hashes=run_hashes, sha256=file_sha256(target),
                bytes=target.stat().st_size, deep_variant=first.get("deep_variant"), amp=first["amp"],
                gpu=first["gpu"], gc_tokens=first.get("gc_tokens"), written_utc=utc_now())
    if any(r["gpu"] != meta["gpu"] or r["amp"] != meta["amp"] for r in records.values()):
        raise ValueError(f"{arm}: runs from different GPUs or precisions")
    write_json(paths.results / f"probs_{arm}.json", meta)
    log(f"[{arm}] wrote {target.name}: {meta['bytes']:,} bytes")
    return meta


# ----------------------------------------------------------------------------------------------- frozen arms

def frozen_features(env, paths, encoder, view, rows):
    """Extract (or reuse) pooled features of ``view`` for ``rows``."""
    built = env.inputs(view)
    config = recipe.frozen_features_config(view, built, rows, env.args.amp, env.gpu, env.encoder_meta())
    config_hash = stable_hash(config)
    cache, info_path = paths.cache / f"features_{view}.npz", paths.results / f"features_{view}_info.json"
    if info_path.exists() and cache.exists():
        info = read_json(info_path)
        if info["config_hash"] == config_hash and file_sha256(cache) == info["cache_sha256"]:
            with np.load(cache) as arrays:
                log(f"[frozen] reusing {cache.name}")
                return arrays["pooled"], info
    log(f"[frozen] extracting view {view} for {len(rows)} rows")
    pooled, info = recipe.extract_frozen(encoder, built, rows, len(env.ctx.frame), env.ids["pad"], env.args.amp, log)
    if view == "423":
        info["e06_feature_comparison"] = compare_e06_features(env, pooled, rows)
    save_npz(cache, compressed=False, pooled=pooled)
    info.update(config=config, config_hash=config_hash, view=view, amp=env.args.amp, gpu=env.gpu,
                cache=paths.relative(cache), cache_sha256=file_sha256(cache), guard_count=built["guard_count"],
                rows_with_content_over_423=int((env.content_len[rows] > 423).sum()), finished_utc=utc_now())
    write_json(info_path, info)
    return pooled, info


def compare_e06_features(env, pooled, rows):
    """Bitwise comparison with E06's local feature cache (.cache is not in Git; skipped when absent)."""
    from data import KEY
    from pipeline import E06

    path = E06 / ".cache/features_headtail.npz"
    if not path.exists():
        return dict(available=False)
    with np.load(path) as cache:
        for column in KEY:
            if not np.array_equal(cache[column], env.ctx.frame[column].to_numpy()):
                return dict(available=True, keys_match=False)
        theirs = cache["pooled"][rows]
    ours = pooled[rows]
    return dict(available=True, keys_match=True, rows=len(rows), bitwise_equal=bool(np.array_equal(ours, theirs)),
                max_abs_diff=float(np.abs(ours - theirs).max()), e06_cache_sha256=file_sha256(path))


def run_frozen_arms(env, paths, parts, encoder):
    rows = recipe.frozen_feature_rows(parts, len(env.ctx.frame), all_runs=len(parts) == len(SPLIT_ORDER))
    features = {view: frozen_features(env, paths, encoder, view, rows)[0] for view in ("423", "full")}
    for arm in ("F423", "Ffull"):
        view = ARM_VIEW[arm]
        feature_info = read_json(paths.results / f"features_{view}_info.json")
        for label, part in parts.items():
            config = recipe.frozen_run_config(arm, label, part, feature_info, env.labels, env.args.amp, env.gpu)
            run_hash = stable_hash(config)
            if run_done(paths, arm, label, run_hash):
                log(f"[{arm}] {label}: done, skipped")
                continue
            model, val_p, test_p, threshold, best, training = recipe.train_frozen(features[view], part, env.labels)
            ckpt = paths.checkpoint(arm, label)
            torch_save(ckpt, recipe.frozen_checkpoint_payload(model, arm, label, view, env.models, threshold, best,
                                                              training["best_epoch"], run_hash, env.encoder_meta()))
            record = dict(arm=arm, split_id=label, view=view, deep_variant=None, amp=env.args.amp, gpu=env.gpu,
                          gc_tokens=None, config=config, run_hash=run_hash, fold_seed=part["seed"],
                          n_fit=len(part["fit"]), n_validation=len(part["valid"]), n_test=len(part["test"]),
                          **recipe.part_hashes(part), best_model_index=best, fit_best_model=env.models[best],
                          best_epoch=training["best_epoch"], min_val_bce=training["min_val_bce"],
                          history=training["history"], threshold=training["threshold"],
                          val_successes_by_threshold=training["val_successes_by_threshold"],
                          trainable_parameters=training["trainable_parameters"], seconds=training["seconds"],
                          checkpoint=checkpoint_entry(paths, ckpt, "torch .pt, head state_dict fp32"))
            if arm == "F423":
                record["e06_A_comparison"] = compare_e06_split(env, label, part, test_p, training)
            save_run(paths, arm, label, record, part["valid"], val_p, part["test"], test_p)
            note = record.get("e06_A_comparison", {}).get("max_abs_prob_diff", "not comparable")
            log(f"[{arm}] {label}: epoch {training['best_epoch']}, val BCE {training['min_val_bce']:.4f}, "
                f"threshold {training['threshold']}" + (f", vs E06-A: {note}" if arm == "F423" else ""))
    return features


def compare_e06_split(env, label, part, test_p, training):
    """F423 should re-run E06-A: compare probabilities, threshold and epoch with E06's records."""
    import pandas as pd

    from data import KEY
    from pipeline import E06

    split_info = read_json(E06 / "results/training_info.json")["per_split"][label]
    saved = split_info["arms"]["A"]
    if (index_sha256(part["fit"]), index_sha256(part["valid"])) != (split_info["fit_index_sha256"],
                                                                     split_info["validation_index_sha256"]):
        return dict(comparable=False, reason="fit/validation rows differ from E06's (smoke subset)")
    with np.load(E06 / "artifacts/e06_probabilities.npz") as arrays:
        rows = arrays["split_id"] == label
        keys = pd.MultiIndex.from_arrays([arrays[k][rows] for k in KEY])
        probs = arrays["A"][rows]
    take = keys.get_indexer(pd.MultiIndex.from_frame(env.ctx.frame.iloc[part["test"]][KEY]))
    if (take < 0).any():
        return dict(comparable=False, reason="test rows are not all in E06's saved probabilities")
    theirs = probs[take]
    return dict(comparable=True, max_abs_prob_diff=float(np.abs(test_p - theirs).max()),
                bitwise_equal=bool(np.array_equal(test_p, theirs)), e06_threshold=saved["threshold"],
                same_threshold=saved["threshold"] == training["threshold"], e06_best_epoch=saved["best_epoch"],
                same_epoch=saved["best_epoch"] == training["best_epoch"])


# ----------------------------------------------------------------------------------------------- deep arms

def settings_for(env, lr, max_epochs=5):
    return recipe.deep_settings(env.args.deep, lr, env.args.amp, env.args.gc_tokens, env.args.micro_cap, max_epochs)


def train_hash_for(env, arm, label, part, settings, built):
    config = recipe.train_config(arm, label, part, settings, built["view_sha256"], env.labels, env.models,
                                 env.encoder_meta(), env.gpu)
    return config, stable_hash(config)


def stage_lr(env, paths, max_epochs=5, grid=None):
    from deep_train import LR_GRIDS

    label = LR_SELECTION_SPLIT
    part = env.ctx.parts[label] if not hasattr(env, "smoke_parts") else env.smoke_parts[label]
    grid = grid or LR_GRIDS[env.args.deep]
    built = env.inputs("423")
    model = recipe.DeepModel(env.load_encoder(), env.args.deep, len(env.models))
    # run_lr_selection hands train_one only fit + validation outcomes (everything else NaN) and a row guard.
    # In the real stage env.labels is already masked (stage_lr_main); the smoke test keeps them for its D arms.
    stage_labels = env.labels

    def train_one(lr, fit, valid, masked, allowed):
        settings = settings_for(env, lr, max_epochs)
        config, train_hash = train_hash_for(env, "D423", label, part, settings, built)
        if recipe.labels_sha(masked, np.concatenate([fit, valid])) != config["labels_sha256"]:
            raise RuntimeError("Masked labels differ on fit/validation rows")
        record_path = paths.lr_record(lr)
        if record_path.exists() and paths.lr_outputs(lr).exists():
            done = read_json(record_path)
            if done["train_hash"] == train_hash and file_sha256(paths.lr_outputs(lr)) == done["outputs"]["sha256"]:
                log(f"[lr] {lr:g}: done, skipped")
                return done
        router, counts = model.fresh_router(settings)
        log(f"[lr] {env.args.deep} lr {lr:g}: fit {len(fit)}, validation {len(valid)}")
        data = recipe.run_data(built, masked, env.ids["pad"], allowed=allowed)
        result, val_logits = recipe.train_run(router, data, part, settings, log)
        out = paths.lr_outputs(lr)
        save_npz(out, valid_rows=valid, valid_logits=val_logits)
        ckpt, note = None, "full fine-tuning: stage-0 checkpoints are not kept; D423-42 is retrained"
        if env.args.deep == "lora":
            meta = dict(stage="lr", arm="D423", split_id=label, lr=lr, train_hash=train_hash, models=env.models,
                        encoder=env.encoder_meta(), deep_variant=env.args.deep)
            ckpt = recipe.save_and_verify_checkpoint(paths.lr_checkpoint(lr), router, meta, data, valid, val_logits,
                                                     settings)
            ckpt["path"], note = paths.relative(paths.lr_checkpoint(lr)), None
        record = dict(stage="lr", arm="D423", split_id=label, lr=lr, deep_variant=env.args.deep, amp=env.args.amp,
                      gpu=env.gpu, gc_tokens=env.args.gc_tokens, config=config, train_hash=train_hash,
                      parameters=counts, **result, checkpoint=ckpt, checkpoint_note=note,
                      outputs=dict(path=paths.relative(out), sha256=file_sha256(out)), test_rows_used=0,
                      finished_utc=utc_now())
        write_json(record_path, record)
        return record

    chosen, results = recipe.run_lr_selection(stage_labels, part, train_one, grid)
    selection = dict(rule="lowest best-epoch validation BCE on the seed-42 inner validation partition; "
                          "exact ties go to the smaller lr; test rows never loaded into the stage-0 code path",
                     deep_variant=env.args.deep, amp=env.args.amp, gpu=env.gpu, gc_tokens=env.args.gc_tokens,
                     grid=list(map(float, grid)), chosen_lr=chosen, split_id=label, max_epochs=max_epochs,
                     results={f"{lr:g}": dict(min_val_bce=r["min_val_bce"], best_epoch=r["best_epoch"],
                                               epochs_run=r["epochs_run"], train_hash=r["train_hash"],
                                               record=paths.relative(paths.lr_record(lr)))
                              for lr, r in results.items()},
                     chosen_train_hash=results[chosen]["train_hash"], written_utc=utc_now())
    write_json(paths.results / "lr_selection.json", selection)
    log(f"[lr] chosen encoder lr {chosen:g} ({env.args.deep})")
    return selection


def stage_deep(env, paths, arm, lr, parts, max_epochs=5):
    import torch

    built = env.inputs(ARM_VIEW[arm])
    model = recipe.DeepModel(env.load_encoder(), env.args.deep, len(env.models))
    selection = read_json(paths.results / "lr_selection.json") if (paths.results / "lr_selection.json").exists() else None
    for label, part in parts.items():
        settings = settings_for(env, lr, max_epochs)
        config, train_hash = train_hash_for(env, arm, label, part, settings, built)
        run_hash = stable_hash(recipe.run_config(train_hash, part["test"]))
        if run_done(paths, arm, label, run_hash):
            log(f"[{arm}] {label}: done, skipped")
            continue
        fit, valid, test = part["fit"], part["valid"], part["test"]
        data = recipe.run_data(built, env.labels, env.ids["pad"])
        router, counts = model.fresh_router(settings)
        stage0 = None
        if arm == "D423" and label == LR_SELECTION_SPLIT and paths.lr_record(lr).exists():
            stage0 = read_json(paths.lr_record(lr))
        reuse = recipe.reusable_stage0(selection, stage0, train_hash, settings.variant, paths.root)
        clock = perf_counter()
        if reuse:
            result, val_logits = recipe.load_stage0(router, reuse, paths.root, data, valid, settings)
            result["reused_training_from"] = paths.relative(paths.lr_record(lr))
            log(f"[{arm}] {label}: reusing the stage-0 run (same training hash), validation check diff "
                f"{result['reuse_check_max_abs_logit_diff']:.2g}")
        else:
            log(f"[{arm}] {label}: fit {len(fit)}, validation {len(valid)}, test {len(test)}, lr {lr:g}")
            result, val_logits = recipe.train_run(router, data, part, settings, log)
            if stage0 is not None and stage0["train_hash"] == train_hash:
                with np.load(paths.root / stage0["outputs"]["path"]) as arrays:
                    result["stage0_comparison"] = recipe.compare_with_stage0(stage0, arrays["valid_logits"], result,
                                                                             val_logits)
                cmp = result["stage0_comparison"]
                log(f"[{arm}] {label}: retrained twin of the stage-0 run: "
                    f"{'identical' if cmp['identical'] else 'MISMATCH'} (val BCE diff {cmp['val_bce_diff']:.3g}, "
                    f"max val prob diff {cmp['max_abs_val_prob_diff']:.3g}, epochs {cmp['stage0_best_epoch']}"
                    f"/{cmp['best_epoch']})")
        train_seconds = perf_counter() - clock
        clock = perf_counter()
        test_logits = recipe.predict(router, data, test, settings)
        predict_seconds = perf_counter() - clock
        done = recipe.finish_predictions(val_logits, test_logits, env.labels, fit, valid)
        meta = dict(stage=env.stage, arm=arm, split_id=label, lr=lr, train_hash=train_hash, run_hash=run_hash,
                    models=env.models, threshold=done["threshold_name"], best_model_index=done["best"],
                    encoder=env.encoder_meta(), deep_variant=settings.variant)
        target = paths.checkpoints / arm / f"{label}{recipe.checkpoint_suffix(settings.variant)}"
        if reuse:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(paths.root / reuse["checkpoint"]["path"], target.with_suffix(".tmp"))
            os.replace(target.with_suffix(".tmp"), target)
            ckpt = checkpoint_entry(paths, target, reuse["checkpoint"]["format"])
            ckpt.update(reload_check_max_abs_logit_diff=result["reuse_check_max_abs_logit_diff"])
            note = "copied from the stage-0 run"
        elif recipe.checkpoint_wanted(settings.variant, arm, label, env.args.save_checkpoint_for):
            ckpt = recipe.save_and_verify_checkpoint(target, router, meta, data, valid, val_logits, settings)
            ckpt["path"], note = paths.relative(target), None
        else:
            ckpt, note = None, "full fine-tuning checkpoint not saved (not in --save-checkpoint-for)"
        peak = max([h.get("peak_allocated_bytes", 0) for h in result["history"]] + [torch.cuda.max_memory_allocated()])
        peak_reserved = max([h.get("peak_reserved_bytes", 0) for h in result["history"]] + [torch.cuda.max_memory_reserved()])
        record = dict(arm=arm, split_id=label, view=ARM_VIEW[arm], deep_variant=settings.variant, amp=settings.amp,
                      gpu=env.gpu, gc_tokens=env.args.gc_tokens, lr=lr, config=config, train_hash=train_hash,
                      run_hash=run_hash, fold_seed=part["seed"], n_fit=len(fit), n_validation=len(valid),
                      n_test=len(test), **recipe.part_hashes(part), best_model_index=done["best"],
                      fit_best_model=env.models[done["best"]], threshold=done["threshold_name"],
                      val_successes_by_threshold=done["val_successes_by_threshold"], parameters=counts,
                      **result, seconds=dict(train=train_seconds, predict_test=predict_seconds),
                      test_samples_per_s=len(test) / predict_seconds,
                      peak_vram=dict(allocated_bytes=peak, reserved_bytes=peak_reserved,
                                     note="maximum over the training epochs (as trained; stage 0 for a reused run) "
                                          "and the test prediction"),
                      checkpoint=ckpt, checkpoint_note=note)
        save_run(paths, arm, label, record, valid, done["val_p"], test, done["test_p"])
        log(f"[{arm}] {label}: best epoch {record['best_epoch']}, val BCE {record['min_val_bce']:.5f}, "
            f"threshold {record['threshold']}, train {train_seconds / 60:.1f} min, test {len(test) / predict_seconds:.1f}/s")


def check_lr_selection(selection, expected_train_hash, deep, amp, gpu, gc_tokens):
    """Refuse a stale or foreign lr_selection.json: same variant, precision, GPU, --gc-tokens, and the D423-42
    training hash recomputed now for the chosen lr must equal the stored one (same code, data, settings)."""
    problems = []
    for key, value in (("deep_variant", deep), ("amp", amp), ("gpu", gpu), ("gc_tokens", gc_tokens)):
        if selection.get(key) != value:
            problems.append(f"{key}: stored {selection.get(key)!r}, now {value!r}")
    if selection.get("chosen_train_hash") != expected_train_hash:
        problems.append("the D423-42 training hash for the chosen lr differs (code, inputs or settings changed "
                        "since stage 0)")
    if problems:
        raise RuntimeError("Refusing to use results/lr_selection.json: " + "; ".join(problems))
    return selection["chosen_lr"]


def chosen_lr(env, paths):
    path = paths.results / "lr_selection.json"
    if not path.exists():
        raise RuntimeError("Run --stage lr first (results/lr_selection.json missing)")
    selection = read_json(path)
    settings = settings_for(env, selection["chosen_lr"], selection.get("max_epochs", 5))
    _, expected = train_hash_for(env, "D423", LR_SELECTION_SPLIT, env.ctx.parts[LR_SELECTION_SPLIT], settings,
                                 env.inputs("423"))
    return check_lr_selection(selection, expected, env.args.deep, env.args.amp, env.gpu, env.args.gc_tokens)


# ----------------------------------------------------------------------------------------------- stages

def stage_frozen_main(args, paths):
    env = Env(args, paths, "frozen", require_clean=True, gpu=True)
    check_consistency(paths, env.gpu, args.amp)
    encoder = env.load_encoder()
    run_frozen_arms(env, paths, env.ctx.parts, encoder)
    for arm in ("F423", "Ffull"):
        collect_arm(env, paths, arm, list(SPLIT_ORDER))
    finish_stage(paths, "frozen", env.record, amp=args.amp, gpu=env.gpu)


def stage_lr_main(args, paths):
    env = Env(args, paths, "lr", require_clean=True, gpu=True)
    check_consistency(paths, env.gpu, args.amp, args.deep, args.gc_tokens)
    # Stage 0 keeps the outcomes of the seed-42 fit and validation rows only; every other row's outcomes are
    # removed from memory before any model code runs (the loader reads them while checking the score matrix).
    part = env.ctx.parts[LR_SELECTION_SPLIT]
    env.labels, keep = recipe.mask_outside(env.labels, part["fit"], part["valid"])
    if keep[part["test"]].any():
        raise RuntimeError("Stage 0 partition overlaps its test rows")
    env.ctx.frame = env.ctx.frame.drop(columns=env.models)
    env.record["stage0_label_masking"] = dict(rows_with_outcomes=int(keep.sum()), test_rows=len(part["test"]),
                                              note="outcomes outside fit+validation set to NaN; model columns dropped")
    selection = stage_lr(env, paths)
    finish_stage(paths, "lr", env.record, amp=args.amp, gpu=env.gpu, deep_variant=args.deep,
                 gc_tokens=args.gc_tokens, lr_selection=selection)


def stage_deep_main(args, paths, stage):
    arm = DEEP_ARMS[stage]
    env = Env(args, paths, stage, require_clean=True, gpu=True)
    check_consistency(paths, env.gpu, args.amp, args.deep, args.gc_tokens)
    lr = chosen_lr(env, paths)
    stage_deep(env, paths, arm, lr, env.ctx.parts)
    collect_arm(env, paths, arm, list(SPLIT_ORDER))
    finish_stage(paths, stage, env.record, amp=args.amp, gpu=env.gpu, deep_variant=args.deep,
                 gc_tokens=args.gc_tokens, chosen_lr=lr)


def stage_eval_main(args, paths):
    from scoring import checkpoint_manifest, evaluate, write_outputs

    env = Env(args, paths, "eval", require_clean=True, gpu=False)
    metas = {arm: read_json(paths.results / f"probs_{arm}.json") for arm in ("F423", "Ffull", "D423", "Dfull")}
    if len({(m["gpu"], m["amp"]) for m in metas.values()}) != 1 or metas["D423"]["deep_variant"] != metas["Dfull"]["deep_variant"]:
        raise RuntimeError(f"The four arms do not share GPU, precision and deep variant: {metas}")
    summary, scores, routes = evaluate(env.ctx, paths, env.content_len, log=log)
    info = write_outputs(paths, summary, scores, routes, env.record)
    write_json(paths.results / "checkpoint_manifest.json", checkpoint_manifest(paths))
    finish_stage(paths, "eval", info, arms=metas)
    print((paths.results / "tables.md").read_text(encoding="utf-8"))


def slug(text):
    return "".join(c if c.isalnum() else "-" for c in str(text).lower()).strip("-") or "unknown"


def git_tracked(path):
    import subprocess

    from pipeline import REPO_ROOT

    try:
        subprocess.run(["git", "ls-files", "--error-unmatch", str(path)], cwd=REPO_ROOT, check=True,
                       capture_output=True)
        return True
    except (OSError, subprocess.CalledProcessError):
        return False


def copy_logs(sources, target_dir, is_tracked=git_tracked):
    """Atomic copies; a tracked file is never overwritten (identical content is skipped, different content
    stops the copy)."""
    copied, skipped = [], []
    target_dir.mkdir(parents=True, exist_ok=True)
    for path in sources:
        target = target_dir / path.name
        if target.exists() and is_tracked(target):
            if target.read_bytes() == path.read_bytes():
                skipped.append(target)
                continue
            raise RuntimeError(f"{target} is tracked by Git and differs; refusing to overwrite it")
        tmp = target.with_name(f".{target.name}.{os.getpid()}.tmp")
        try:
            shutil.copyfile(path, tmp)
            os.replace(tmp, target)
        finally:
            tmp.unlink(missing_ok=True)
        copied.append(target)
    return copied, skipped


def stage_logs(args, paths):
    """Copy the stage logs into logs/run_<environment>/ (GPU name, or --log-subdir)."""
    if args.log_subdir:
        subdir = args.log_subdir
    else:
        import torch

        subdir = "run_" + slug(torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu")
    source = Path(args.log_dir)
    logs = sorted(source.glob("*.log"))
    copied, skipped = copy_logs(logs, paths.logs / subdir)
    for target in copied:
        log(f"copied -> {target}")
    for target in skipped:
        log(f"unchanged (tracked) {target}")
    if not logs:
        log(f"no logs in {source}")


def smoke_rows(env, rng, rows, n, n_long, max_content):
    """``n`` rows: the ``n_long`` longest eligible rows plus a random sample of the rest."""
    rows = np.asarray(rows)
    if max_content:
        rows = rows[env.content_len[rows] <= max_content]
    longest = rows[np.argsort(-env.content_len[rows], kind="stable")[:n_long]]
    rest = np.setdiff1d(rows, longest)
    return np.sort(np.concatenate([longest, rng.choice(rest, n - len(longest), replace=False)]))


def stage_smoke(args):
    import torch

    from deep_train import LR_GRIDS

    root = args.out or Path(tempfile.gettempdir()) / f"e07_smoke_{args.deep}_{args.amp}"
    if root.resolve() == REAL.root.resolve():
        raise RuntimeError("The smoke test must not write into the experiment folder")
    if root.exists():
        shutil.rmtree(root)
    paths = Paths(root)
    wall = perf_counter()
    env = Env(args, paths, "smoke", require_clean=False, gpu=True)
    part = env.ctx.parts["42"]
    rng = np.random.default_rng(0)
    fit = smoke_rows(env, rng, part["fit"], 96, 6, args.smoke_max_content)
    valid = smoke_rows(env, rng, part["valid"], 32, 4, args.smoke_max_content)
    test = smoke_rows(env, rng, part["test"], 32, 4, args.smoke_max_content)
    smoke_part = dict(seed=42, train=np.sort(np.concatenate([fit, valid])), test=test, fit=fit, valid=valid)
    env.smoke_parts = {"42": smoke_part}
    rows = np.concatenate([fit, valid, test])
    report = dict(started_utc=env.record["started_utc"], git=env.record["git"], options=env.record["options"],
                  rows=dict(fit=len(fit), valid=len(valid), test=len(test),
                            content_over_423=int((env.content_len[rows] > 423).sum()),
                            content_over_2046=int((env.content_len[rows] > 2046).sum()),
                            longest_content=int(env.content_len[rows].max())),
                  timings={}, torch=env.torch_info)
    torch.cuda.reset_peak_memory_stats()
    clock = perf_counter()
    encoder = env.load_encoder()
    report["e06_batch_parity"] = e06_batch_parity(env, encoder) if args.amp == "bf16" else "skipped (fp16)"
    run_frozen_arms(env, paths, env.smoke_parts, encoder)
    for arm in ("F423", "Ffull"):
        collect_arm(env, paths, arm, ["42"])
    del encoder
    torch.cuda.empty_cache()
    report["timings"]["frozen_seconds"] = perf_counter() - clock
    report["peak_vram_frozen_bytes"] = torch.cuda.max_memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    clock = perf_counter()
    if args.smoke_lr is None:
        selection = stage_lr(env, paths, max_epochs=1, grid=LR_GRIDS[args.deep])
        lr = selection["chosen_lr"]
        _, expected = train_hash_for(env, "D423", "42", env.smoke_parts["42"], settings_for(env, lr, 1),
                                     env.inputs("423"))
        report["lr_selection_check"] = check_lr_selection(selection, expected, args.deep, args.amp, env.gpu,
                                                          args.gc_tokens) == lr
    else:
        lr = args.smoke_lr
    report["timings"]["lr_seconds"] = perf_counter() - clock
    for arm in ("D423", "Dfull"):
        torch.cuda.reset_peak_memory_stats()
        clock = perf_counter()
        stage_deep(env, paths, arm, lr, env.smoke_parts, max_epochs=1)
        collect_arm(env, paths, arm, ["42"])
        report["timings"][f"{arm}_seconds"] = perf_counter() - clock
        record = read_json(paths.run_record(arm, "42"))
        epoch = record["history"][0]
        report[arm] = dict(train_samples_per_s=epoch["train_samples_per_s"], eval_samples_per_s=epoch["eval_samples_per_s"],
                           test_samples_per_s=record["test_samples_per_s"], peak_allocated_bytes=epoch.get("peak_allocated_bytes"),
                           peak_reserved_bytes=epoch.get("peak_reserved_bytes"), micro_batches=epoch["micro_batches"],
                           checkpointed_micro_batches=epoch["checkpointed_micro_batches"],
                           skipped_steps=epoch["skipped_steps"], val_bce=record["min_val_bce"],
                           reused_stage0=record.get("reused_training_from"),
                           stage0_comparison=record.get("stage0_comparison"), parameters=record["parameters"],
                           checkpoint=record["checkpoint"], checkpoint_note=record.get("checkpoint_note"))
    clock = perf_counter()
    from scoring import evaluate, write_outputs

    summary, scores, routes = evaluate(env.ctx, paths, env.content_len, eval_parts=env.smoke_parts, log=log)
    write_outputs(paths, summary, scores, routes, dict(stage="smoke"))
    report["timings"]["eval_seconds"] = perf_counter() - clock
    report["timings"]["wall_seconds"] = perf_counter() - wall
    report["lr"] = lr
    report["contrasts"] = {k: v["sample_diff"] for k, v in summary["per_split"]["42"]["paired"].items() if k.startswith("C")}
    report["finished_utc"] = utc_now()
    write_json(paths.results / "smoke_report.json", report)
    log(f"[smoke] done in {report['timings']['wall_seconds']:.0f} s; outputs in {root}")
    log(open(paths.results / "smoke_report.json", encoding="utf-8").read())


def e06_batch_parity(env, encoder):
    """Re-encode four of E06's own extraction batches (two shortest, two longest) with E07's code; compare bitwise
    with E06's local feature cache. The full-run check covers every row (features_423_info.json)."""
    from frozen_arms import E06_BATCH
    from pipeline import E06

    path = E06 / ".cache/features_headtail.npz"
    if not path.exists():
        return dict(available=False)
    built = env.inputs("423")
    first = {}
    for row, view in enumerate(built["views"]):
        first.setdefault(view, row)
    unique_rows = list(first.values())
    ordered = sorted(range(len(unique_rows)), key=lambda i: len(built["inputs"][unique_rows[i]]))
    n_batches = (len(ordered) + E06_BATCH - 1) // E06_BATCH
    out = {}
    with np.load(path) as cache:
        reference = cache["pooled"]
    for b in (0, 1, n_batches - 2, n_batches - 1):
        rows = [unique_rows[i] for i in ordered[b * E06_BATCH:(b + 1) * E06_BATCH]]
        pooled, _ = recipe.extract_frozen(encoder, built, rows, len(built["inputs"]), env.ids["pad"], "bf16",
                                          lambda *_: None)
        ours, theirs = pooled[rows], reference[rows]
        out[f"batch_{b}"] = dict(width=int(max(len(built["inputs"][r]) for r in rows)),
                                 bitwise_equal=bool(np.array_equal(ours, theirs)),
                                 max_abs_diff=float(np.abs(ours - theirs).max()))
    return out


def main(argv=None):
    if not sys.flags.utf8_mode:
        raise RuntimeError("Run with python -X utf8 (E06 K2)")
    args = parse_args(argv)
    if args.stage == "smoke":
        return stage_smoke(args)
    paths = Paths(args.out) if args.out else REAL
    if args.stage == "frozen":
        stage_frozen_main(args, paths)
    elif args.stage == "lr":
        stage_lr_main(args, paths)
    elif args.stage in DEEP_ARMS:
        stage_deep_main(args, paths, args.stage)
    elif args.stage == "eval":
        stage_eval_main(args, paths)
    elif args.stage == "logs":
        stage_logs(args, paths)


if __name__ == "__main__":
    main()
