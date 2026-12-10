"""Everything that decides how an E07 model is trained, selected, saved or turned into predictions.

``run.py`` only orchestrates (which stage, which rows, where files go, skip/resume). This module is listed in
``pipeline.TRAIN_SOURCES``, so its SHA-256 enters every run's configuration hash: changing any rule here makes
finished runs stale instead of silently mixing old and new recipes.
"""

import gc
from time import perf_counter

import numpy as np
import torch

from pipeline import ARM_VIEW, array_sha256, file_sha256, index_sha256, source_hashes, versions

STAGE0_SPLIT = "42"


# --------------------------------------------------------------------------------------------- settings / hashes

def deep_settings(variant, lr, amp, gc_tokens, micro_cap=2048, max_epochs=5):
    from deep_train import DeepSettings

    return DeepSettings(variant=variant, encoder_lr=float(lr), amp=amp, gc_token_threshold=int(gc_tokens),
                        micro_token_cap=int(micro_cap), max_epochs=int(max_epochs))


def labels_sha(labels, rows):
    return array_sha256(labels[np.asarray(rows)])


def part_hashes(part):
    return {f"{name}_index_sha256": index_sha256(part[name]) for name in ("fit", "valid", "test")}


def train_config(arm, label, part, settings, view_sha256, labels, models, encoder_meta, gpu):
    """Everything that determines a deep run's training (no test rows): its hash links stage 0 to D423-42."""
    trained = np.concatenate([part["fit"], part["valid"]])
    return dict(kind="deep_train", arm=arm, view=ARM_VIEW[arm], split_id=label, deep_variant=settings.variant,
                settings=settings.describe(), fold_seed=part["seed"], batch_seed=part["seed"],
                fit_index_sha256=index_sha256(part["fit"]), valid_index_sha256=index_sha256(part["valid"]),
                labels_sha256=labels_sha(labels, trained), view_sha256=view_sha256, models=list(models),
                encoder=encoder_meta, amp=settings.amp, gpu=gpu, torch=versions()["torch"],
                transformers=versions()["transformers"], sources=source_hashes())


def run_config(train_hash, test_rows):
    return dict(train_hash=train_hash, test_index_sha256=index_sha256(test_rows),
                prediction="sigmoid of logits; length-sorted eval batches of 8; E06 threshold rule")


def frozen_recipe():
    import train as e06_train  # E06

    return dict(epochs=e06_train.EPOCHS, batch=e06_train.BATCH, head_lr=e06_train.HEAD_LR,
                weight_decay=e06_train.WEIGHT_DECAY, init_seed=e06_train.INITIAL_SEED,
                validation_share=e06_train.VALIDATION_SHARE,
                thresholds=[e06_train.threshold_name(t) for t in e06_train.THRESHOLDS], code="E06 train.fit_arm('A')")


def frozen_feature_rows(parts, n_rows, all_runs):
    """E06 encoded every record (unique inputs in record order); a subset run (smoke) encodes only its rows."""
    if all_runs:
        return np.arange(n_rows)
    return np.unique(np.concatenate([np.concatenate([p["fit"], p["valid"], p["test"]]) for p in parts.values()]))


def frozen_features_config(view, built, rows, amp, gpu, encoder_meta):
    return dict(kind="frozen_features", view=view, view_sha256=built["view_sha256"], rows=index_sha256(rows),
                amp=amp, gpu=gpu, encoder=encoder_meta, sources=source_hashes(), torch=versions()["torch"],
                transformers=versions()["transformers"])


def frozen_run_config(arm, label, part, feature_info, labels, amp, gpu):
    rows = np.concatenate([part["fit"], part["valid"], part["test"]])
    return dict(kind="frozen", arm=arm, view=ARM_VIEW[arm], split_id=label, fold_seed=part["seed"],
                features_config_hash=feature_info["config_hash"], features_sha256=feature_info["cache_sha256"],
                **part_hashes(part), labels_sha256=labels_sha(labels, rows), recipe=frozen_recipe(), amp=amp,
                gpu=gpu, sources=source_hashes())


# --------------------------------------------------------------------------------------------- frozen arms

def extract_frozen(encoder, built, rows, n_rows, pad_id, amp, log):
    from frozen_arms import extract_pooled

    return extract_pooled(encoder, built["inputs"], built["views"], rows, n_rows, pad_id, amp, log)


def train_frozen(pooled, part, labels):
    """E06-A head on frozen features; returns model, validation/test probabilities, threshold, fallback model."""
    from frozen_arms import train_frozen_arm

    return train_frozen_arm(pooled, part, labels, torch.device("cuda"))


def frozen_checkpoint_payload(model, arm, label, view, models, threshold, best, epoch, run_hash, encoder_meta):
    return dict(arm=arm, split_id=label, view=view, models=list(models), threshold=threshold, best_model_index=best,
                epoch=epoch, run_hash=run_hash, encoder=encoder_meta,
                state_dict={k: v.detach().cpu() for k, v in model.state_dict().items()})


# --------------------------------------------------------------------------------------------- deep arms

class DeepModel:
    """The prepared encoder (one per process) and a fresh router per run."""

    def __init__(self, encoder, variant, n_outputs):
        from deep_model import enable_dynamic_checkpointing, prepare_encoder

        self.variant, self.n_outputs = variant, n_outputs
        self.encoder = prepare_encoder(encoder, variant)
        enable_dynamic_checkpointing(self.encoder)

    def fresh_router(self, settings):
        """Full fine-tuning restarts from the checkpoint file's weights; LoRA re-initializes A/B; new E06 head."""
        from deep_model import build_router, count_parameters, restore_pretrained

        if settings.variant != self.variant:
            raise ValueError("Settings variant differs from the prepared encoder")
        gc.collect()
        torch.cuda.empty_cache()
        if self.variant == "full":
            restore_pretrained(self.encoder)
        router = build_router(self.encoder, self.n_outputs, self.variant, settings.amp, settings.init_seed, "cuda")
        return router, count_parameters(router)


def run_data(built, labels, pad_id, allowed=None):
    from deep_train import RunData

    return RunData(built["inputs"], built["lengths"], labels, pad_id, "cuda", allowed=allowed)


def train_run(router, data, part, settings, log):
    from deep_train import train_deep

    return train_deep(router, data, part["fit"], part["valid"], settings, batch_seed=part["seed"], log=log)


def mask_outside(labels, fit, valid):
    """Outcomes of fit + validation rows only; every other row becomes NaN (stage 0)."""
    allowed = np.zeros(len(labels), dtype=bool)
    allowed[np.asarray(fit)] = True
    allowed[np.asarray(valid)] = True
    masked = np.full(labels.shape, np.nan, dtype=np.float32)
    masked[allowed] = labels[allowed]
    return masked, allowed


def run_lr_selection(labels, part, train_one, grid):
    """Stage 0 core: train each lr on the fit/validation partition only and pick the lowest best-epoch validation
    BCE (ties: smaller lr). ``train_one(lr, fit, valid, masked_labels, allowed)`` never receives test rows: labels
    outside fit + validation are NaN and ``allowed`` marks fit + validation only."""
    fit, valid, test = (np.asarray(part[k]) for k in ("fit", "valid", "test"))
    if set(fit) & set(valid):
        raise RuntimeError("Stage 0 fit and validation rows overlap")
    masked, allowed = mask_outside(labels, fit, valid)
    if allowed[test].any():
        raise RuntimeError("Stage 0 partition overlaps the test rows")
    results = {float(lr): train_one(float(lr), fit, valid, masked, allowed) for lr in grid}
    return select_lr(results), results


def select_lr(results):
    """``results``: lr -> record with ``min_val_bce``. Lowest wins; exact ties go to the smaller lr."""
    return min(results, key=lambda lr: (results[lr]["min_val_bce"], lr))


def sigmoid(logits):
    return 1 / (1 + np.exp(-np.asarray(logits, dtype=np.float64)))


def finish_predictions(val_logits, test_logits, labels, fit, valid):
    """Probabilities, the fit-set Best Single (fallback) and E06's gated threshold chosen on validation."""
    from train import select_threshold, threshold_name  # E06

    val_p, test_p = sigmoid(val_logits), sigmoid(test_logits)
    best = int(labels[np.asarray(fit)].mean(axis=0).argmax())
    threshold, wins = select_threshold(val_p, labels[np.asarray(valid)], best)
    return dict(val_p=val_p, test_p=test_p, best=best, threshold=threshold, threshold_name=threshold_name(threshold),
                val_successes_by_threshold=wins)


def predict(router, data, rows, settings):
    from deep_train import predict_logits

    return predict_logits(router, data, rows, settings.eval_batch)


# --------------------------------------------------------------------------------------------- checkpoints

CHECKPOINT_FORMATS = {"lora": "torch .pt: LoRA A/B + head, fp32",
                      "full": "safetensors fp32: encoder (canonical ModernBERT names) + head"}


def checkpoint_suffix(variant):
    return ".pt" if variant == "lora" else ".safetensors"


def save_checkpoint(path, router, meta):
    """Write the trained state (fp32), reload it from disk and return the reloaded state."""
    from deep_train import checkpoint_payload, load_full_checkpoint, save_full_checkpoint
    from pipeline import torch_save

    if router.variant == "lora":
        torch_save(path, checkpoint_payload(router, meta))
        return torch.load(path, map_location="cpu", weights_only=True)["state"]
    save_full_checkpoint(path, router, meta)
    return load_full_checkpoint(path)


def save_and_verify_checkpoint(path, router, meta, data, valid, val_logits, settings):
    """Save, reload into the model and recompute the validation logits: the difference must be 0 or tiny."""
    from deep_model import load_trainable_state

    clock = perf_counter()
    state = save_checkpoint(path, router, meta)
    load_trainable_state(router, state)
    check = predict(router, data, valid, settings)
    diff = float(np.abs(check - val_logits).max())
    if diff > 1e-4:
        raise RuntimeError(f"Reloaded checkpoint {path} changes validation logits by {diff}")
    entry = dict(path=None, sha256=file_sha256(path), bytes=path.stat().st_size,
                 format=CHECKPOINT_FORMATS[router.variant], reload_check_max_abs_logit_diff=diff,
                 reload_check_seconds=perf_counter() - clock)
    return entry


def checkpoint_wanted(variant, arm, label, save_for):
    """LoRA and frozen heads: always. Full fine-tuning (about 1.6 GB fp32): only runs named in --save-checkpoint-for."""
    if variant == "lora":
        return True
    wanted = {w.strip() for w in (save_for or "").split(",") if w.strip()}
    return label in wanted or f"{arm}:{label}" in wanted


def reusable_stage0(selection, lr_record, train_hash, variant, root):
    """The chosen stage-0 run is reused for D423-42 only for LoRA, only if its full training hash is identical and
    its checkpoint is present and unchanged. Full fine-tuning stage-0 runs keep no checkpoint and are retrained."""
    if variant != "lora" or selection is None or lr_record is None:
        return None
    if selection["chosen_train_hash"] != train_hash or lr_record["train_hash"] != train_hash:
        return None
    ckpt = lr_record.get("checkpoint")
    if not ckpt or not ckpt["path"].endswith(".pt") or not (root / ckpt["path"]).exists():
        return None
    if file_sha256(root / ckpt["path"]) != ckpt["sha256"]:
        return None
    return lr_record


def load_stage0(router, lr_record, root, data, valid, settings):
    """Load the stage-0 LoRA checkpoint and require it to reproduce the stage-0 validation logits."""
    from deep_model import load_trainable_state

    payload = torch.load(root / lr_record["checkpoint"]["path"], map_location="cpu", weights_only=True)
    load_trainable_state(router, payload["state"])
    with np.load(root / lr_record["outputs"]["path"]) as arrays:
        if not np.array_equal(arrays["valid_rows"], valid):
            raise ValueError("Stage-0 validation rows differ")
        val_logits = arrays["valid_logits"]
    check = predict(router, data, valid, settings)
    diff = float(np.abs(check - val_logits).max())
    if diff > 1e-4:
        raise RuntimeError(f"Reused stage-0 checkpoint does not reproduce its validation logits ({diff})")
    keys = ("best_epoch", "min_val_bce", "epochs_run", "stopped_early", "history", "planned_steps", "warmup_steps",
            "optimizer_steps", "optimizer_groups")
    result = {k: lr_record[k] for k in keys}
    result.update(reuse_check_max_abs_logit_diff=diff)
    return result, val_logits


def compare_with_stage0(lr_record, lr_logits, result, val_logits):
    """Full fine-tuning retrains D423-42: compare it with its stage-0 twin (reported, never fatal; flash-attention
    backward on some GPUs is not deterministic)."""
    p_now, p_then = sigmoid(val_logits), sigmoid(lr_logits)
    out = dict(stage0_record_train_hash=lr_record["train_hash"], stage0_min_val_bce=lr_record["min_val_bce"],
               min_val_bce=result["min_val_bce"], val_bce_diff=float(result["min_val_bce"] - lr_record["min_val_bce"]),
               stage0_best_epoch=lr_record["best_epoch"], best_epoch=result["best_epoch"],
               max_abs_val_prob_diff=float(np.abs(p_now - p_then).max()))
    out["identical"] = out["val_bce_diff"] == 0 and out["best_epoch"] == out["stage0_best_epoch"] and \
        out["max_abs_val_prob_diff"] == 0
    return out
