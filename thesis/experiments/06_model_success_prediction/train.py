"""Fit two supervised Laya routers and choose a Best Single fallback on validation."""

import copy
from datetime import datetime, timezone
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from urllib.parse import urlsplit
from urllib.request import url2pathname

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import pandas as pd
import torch
from torch import nn

from data import EXPERIMENT, KEY, candidate_models, load_data
from model import ALPHA, DROPOUT, HEAD_WIDTH, RANK, LastProjectionRouter, SuccessHead
from provenance import git_state, loaded_sources

FEATURES = EXPERIMENT / ".cache/features_headtail.npz"
# .cache is not tracked by git; every checkpoint is also copied here, byte for byte, at the end of a run.
VERSIONED_CHECKPOINTS = EXPERIMENT / "artifacts/checkpoints"
EPOCHS = 16
BATCH = 128
WEIGHT_DECAY = 0.01
INITIAL_SEED = 42
VALIDATION_SHARE = 0.15
HEAD_LR = 0.001
ADAPTER_LR = 0.0003
THRESHOLDS = (np.inf, 0.20, 0.10, 0.05, 0.025, 0.01, 0.0)
LAYA_PACKAGE_COMMIT = "d1282e791d71e92f24f816ff3836e4fd1c2ded4a"
LAYA_PACKAGE_VERSION = "0.4.37"


def file_hash(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def index_hash(indices):
    return hashlib.sha256(np.asarray(indices, dtype="<i8").tobytes()).hexdigest()


def laya_provenance():
    import laya

    distro = metadata.distribution("laya")
    if laya.__version__ != LAYA_PACKAGE_VERSION or distro.version != LAYA_PACKAGE_VERSION:
        raise RuntimeError(f"E06 requires Laya {LAYA_PACKAGE_VERSION} from the recorded GitHub revision")
    origin = json.loads(distro.read_text("direct_url.json") or "{}")
    commit = origin.get("vcs_info", {}).get("commit_id")
    location = urlsplit(origin.get("url", ""))
    if commit is None and location.scheme == "file":
        source = Path(url2pathname(location.path))
        if (source / ".git").exists():
            commit = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    if commit is not None and commit != LAYA_PACKAGE_COMMIT:
        raise ValueError(f"Installed Laya source commit differs: {commit}")
    return dict(version=distro.version, protocol_commit=LAYA_PACKAGE_COMMIT, detected_source_commit=commit)


def inner_partition(train, prompts, seed):
    """Split shuffled unique full prompts; all repeated text stays on the same side."""
    codes, groups = pd.factorize(prompts[train], sort=False)
    if (codes < 0).any() or len(groups) < 2:
        raise ValueError("Missing prompt or insufficient unique training queries")
    rng = np.random.default_rng(seed)
    n_valid = max(1, min(len(groups) - 1, int(round(VALIDATION_SHARE * len(groups)))))
    validation = np.isin(codes, rng.permutation(len(groups))[:n_valid])
    return train[~validation], train[validation]


def routing_choices(probabilities, best, threshold):
    raw = probabilities.argmax(axis=1)
    gains = probabilities[np.arange(len(raw)), raw] - probabilities[:, best]
    fallback = gains < threshold
    return raw, np.where(fallback, best, raw), fallback


def select_threshold(probabilities, labels, best):
    """Maximize realized validation success; ties favor the more conservative policy."""
    totals = []
    for threshold in THRESHOLDS:
        _, gated, _ = routing_choices(probabilities, best, threshold)
        totals.append(int(labels[np.arange(len(gated)), gated].sum()))
    return THRESHOLDS[np.argmax(totals)], totals


def threshold_name(value):
    return "always_fallback" if np.isinf(value) else str(value)


def verify_features(cache, frame):
    for column in KEY:
        if not np.array_equal(cache[column], frame[column].to_numpy()):
            raise ValueError(f"Feature keys disagree for {column}")
    pooled, residual = cache["pooled"], cache["residual"]
    if pooled.shape != residual.shape or pooled.ndim != 2 or len(pooled) != len(frame):
        raise ValueError("Invalid frozen Laya feature dimensions")
    if not np.isfinite(pooled).all() or not np.isfinite(residual).all():
        raise ValueError("Nonfinite encoder input")
    return pooled, residual


@torch.no_grad()
def prepare_features(frame, device):
    from encoder import load_final_mlp

    with np.load(FEATURES, allow_pickle=False) as cache:
        pooled, residual = verify_features(cache, frame)
    final = load_final_mlp(device=device).eval().requires_grad_(False)
    pre_norm_chunks, intermediate_chunks = [], []
    for start in range(0, len(residual), BATCH):
        batch = torch.as_tensor(residual[start:start + BATCH], device=device, dtype=torch.float32)
        pre_norm, intermediate = final.forward_parts(batch)
        pre_norm_chunks.append(pre_norm)
        intermediate_chunks.append(intermediate)
    pre_norm = torch.cat(pre_norm_chunks)
    intermediate = torch.cat(intermediate_chunks)
    frozen = torch.from_numpy(pooled).to(device=device, dtype=torch.float32)
    replay = final.final_norm(pre_norm)
    if not torch.allclose(frozen, replay, atol=2e-4, rtol=2e-4):
        raise ValueError(f"Frozen tail replay differs: max abs = {(frozen - replay).abs().max().item():.6g}")
    error = (frozen - replay).abs().max().item()
    return {"A": (frozen,), "B": (pre_norm, intermediate)}, final.final_norm, error


@torch.no_grad()
def logits_for(model, features, indices):
    model.eval()
    return torch.cat([model(*(part[rows] for part in features)) for rows in indices.split(512)])


def fit_arm(arm, features, norm, fit, valid, fit_y, valid_y, seed):
    device = features[0].device
    torch.manual_seed(INITIAL_SEED)
    head = SuccessHead(features[0].shape[1], fit_y.shape[1])
    if arm == "A":
        model = head.to(device)
        params = [{"params": head.parameters(), "lr": HEAD_LR}]
    else:
        model = LastProjectionRouter(head, copy.deepcopy(norm), features[1].shape[1], features[0].shape[1]).to(device)
        params = [{"params": head.parameters(), "lr": HEAD_LR},
                  {"params": [*model.adapter_down.parameters(), *model.adapter_up.parameters()], "lr": ADAPTER_LR}]
    optimizer = torch.optim.AdamW(params, weight_decay=WEIGHT_DECAY, foreach=False)
    fit_rows = torch.as_tensor(fit, dtype=torch.long, device=device)
    valid_rows = torch.as_tensor(valid, dtype=torch.long, device=device)
    fit_labels = torch.as_tensor(fit_y, device=device, dtype=torch.float32)
    valid_labels = torch.as_tensor(valid_y, device=device, dtype=torch.float32)
    batch_rng = np.random.default_rng(seed)
    torch.manual_seed(INITIAL_SEED)  # Same dropout sequence and mini-batch schedule in A and B.
    loss_fn = nn.BCEWithLogitsLoss()
    history, best_loss, state, best_epoch = [], float("inf"), None, 0
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total = torch.zeros((), dtype=torch.float32, device=device)
        permutation = torch.from_numpy(batch_rng.permutation(len(fit))).to(device)
        for ids in permutation.split(BATCH):
            rows = fit_rows[ids]
            prediction = model(*(part[rows] for part in features))
            loss = loss_fn(prediction, fit_labels[ids])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += loss.detach() * len(ids)
        valid_logits = logits_for(model, features, valid_rows)
        valid_loss = float(loss_fn(valid_logits, valid_labels).item())
        if not np.isfinite(valid_loss):
            raise ValueError(f"Nonfinite validation loss in arm {arm} at epoch {epoch}")
        history.append({"epoch": epoch, "train_bce": float(total.item() / len(fit)), "val_bce": valid_loss})
        if valid_loss < best_loss:
            best_loss, best_epoch = valid_loss, epoch
            state = {k: value.detach().cpu().clone() for k, value in model.state_dict().items()}
    model.load_state_dict(state)
    val_p = torch.sigmoid(logits_for(model, features, valid_rows)).cpu().numpy()
    return model, val_p, dict(best_epoch=best_epoch, min_val_bce=best_loss, history=history,
                              trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad))


def main():
    started = datetime.now(timezone.utc).isoformat()
    git = git_state()
    wall = perf_counter()
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_names = np.asarray(candidate_models())
    from encoder import REVISION

    feature_info_file = EXPERIMENT / "results/features_info.json"
    feature_info = json.loads(feature_info_file.read_text(encoding="utf-8"))
    feature_hash = file_hash(FEATURES)
    if feature_info["revision"] != REVISION or feature_info["cache_sha256"] != feature_hash:
        raise ValueError("Cached CLS features do not match the pinned encoder or extraction manifest")
    package = laya_provenance()
    if feature_info["laya_version"] != package["version"]:
        raise ValueError("Features were extracted with a different Laya package")
    frame, splits = load_data()
    features, norm, replay_error = prepare_features(frame, device)
    labels = frame[model_names].to_numpy(dtype=np.float32)
    prompts = frame.prompt.to_numpy()
    ckpts = EXPERIMENT / ".cache/checkpoints"
    ckpts.mkdir(exist_ok=True, parents=True)
    results = EXPERIMENT / "results"
    artifacts = EXPERIMENT / "artifacts"
    for folder in [results, artifacts]:
        folder.mkdir(exist_ok=True)
    all_routes, all_probabilities = [], {arm: [] for arm in features}
    per_split = {}
    code = ["train.py", "model.py", "data.py", "encoder.py"]
    manifest = dict(started_utc=started, git=git, python=sys.version.split()[0], python_executable=sys.executable,
                    torch=torch.__version__, device=str(device),
                    device_name=torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
                    source_sha256={name: file_hash(EXPERIMENT / name) for name in code},
                    loaded_source_sha256=loaded_sources(),
                    laya_package=package,
                    laya_model_revision=REVISION, weights_sha256=feature_info["weights_sha256"],
                    feature_info_sha256=file_hash(feature_info_file), feature_sha256=feature_hash,
                    score_matrix_sha256=hashlib.sha256(labels.tobytes()).hexdigest(),
                    frozen_pooled_replay_max_abs=replay_error, feature_rows=len(frame), models=model_names.tolist(),
                    settings=dict(view="headtail", pooling="CLS", head_width=HEAD_WIDTH, dropout=DROPOUT,
                                  head_lr=HEAD_LR, adapter_lr=ADAPTER_LR, last_mlp_Wo_rank=RANK, alpha=ALPHA,
                                  epochs=EPOCHS, batch=BATCH, weight_decay=WEIGHT_DECAY, init_dropout_seed=INITIAL_SEED,
                                  validation_share=VALIDATION_SHARE, threshold_grid=list(map(threshold_name, THRESHOLDS)),
                                  epoch_selection="lowest validation multi-label BCE, earliest tie",
                                  threshold_selection="highest validation routed accuracy, highest threshold tie",
                                  best_single_reference="inner fit score mean, first model on tie"))
    for label, (train, test) in splits.items():
        seed = int(label) if label.isdigit() else INITIAL_SEED
        fit, valid = inner_partition(train, prompts, seed)
        fit_y, valid_y = labels[fit], labels[valid]
        best = int(fit_y.mean(axis=0).argmax())
        outer_best = int(labels[train].mean(axis=0).argmax())
        record = dict(fold_seed=seed, outer_train=len(train), fit=len(fit), validation=len(valid), test=len(test),
                      fit_index_sha256=index_hash(fit), validation_index_sha256=index_hash(valid), test_index_sha256=index_hash(test),
                      fit_best_model=str(model_names[best]), outer_train_best_model=str(model_names[outer_best]), arms={})
        routes = frame.iloc[test][KEY].copy()
        routes.insert(0, "split_id", label)
        routes["best_model"] = str(model_names[best])
        routes["best_score"] = labels[test, best].astype(int)
        for arm, inputs in features.items():
            clock = perf_counter()
            model, val_p, training = fit_arm(arm, inputs, norm, fit, valid, fit_y, valid_y, seed)
            threshold, gate_wins = select_threshold(val_p, valid_y, best)
            test_rows = torch.as_tensor(test, dtype=torch.long, device=device)
            p = torch.sigmoid(logits_for(model, inputs, test_rows)).cpu().numpy()
            if p.shape != (len(test), len(model_names)) or not np.isfinite(p).all():
                raise ValueError("Invalid test probabilities")
            raw, gated, fallback = routing_choices(p, best, threshold)
            routes[f"{arm}_fallback"] = fallback
            for name, choices in [("raw", raw), ("gate", gated)]:
                routes[f"{arm}_{name}_model"] = model_names[choices]
                routes[f"{arm}_{name}_score"] = labels[test, choices].astype(int)
            checkpoint = ckpts / f"{label}_{arm}.pt"
            payload = dict(arm=arm, split_id=label, models=model_names.tolist(), threshold=threshold,
                           best_model_index=best, epoch=training["best_epoch"],
                           laya_package=package, laya_model_revision=REVISION,
                           encoder_weights_sha256=feature_info["weights_sha256"], input_view="headtail",
                           state_dict={k: v.detach().cpu() for k, v in model.state_dict().items()})
            pending = checkpoint.with_suffix(".tmp")
            torch.save(payload, pending)
            os.replace(pending, checkpoint)
            training.update(threshold=threshold_name(threshold), val_successes_by_threshold=gate_wins,
                            checkpoint=checkpoint.relative_to(EXPERIMENT).as_posix(), checkpoint_sha256=file_hash(checkpoint),
                            versioned_checkpoint=(VERSIONED_CHECKPOINTS / checkpoint.name).relative_to(EXPERIMENT).as_posix(),
                            seconds=round(perf_counter() - clock, 3))
            record["arms"][arm] = training
            all_probabilities[arm].append(p)
            print(f"{label} {arm}: epoch={training['best_epoch']}, val BCE={training['min_val_bce']:.4f}, "
                  f"threshold={training['threshold']}, seconds={training['seconds']}", flush=True)
        per_split[label] = record
        all_routes.append(routes)
    rows = pd.concat(all_routes, ignore_index=True)
    if rows.duplicated(["split_id", *KEY]).any():
        raise ValueError("Duplicate E06 test routes")
    with TemporaryDirectory(dir=EXPERIMENT, prefix=".train-") as staging:
        stage = Path(staging)
        rows.to_csv(stage / "e06_routes.csv.gz", index=False, compression={"method": "gzip", "mtime": 0}, lineterminator="\n")
        np.savez_compressed(stage / "e06_probabilities.npz", **{arm: np.concatenate(values) for arm, values in all_probabilities.items()},
                            model_names=model_names, split_id=rows.split_id.to_numpy(dtype=str),
                            dataset_id=rows.dataset_id.to_numpy(dtype=str), split=rows.split.to_numpy(dtype=str),
                            record_index=rows.record_index.to_numpy(dtype=np.int64))
        manifest.update(per_split=per_split, finished_utc=datetime.now(timezone.utc).isoformat(),
                        elapsed_seconds=round(perf_counter() - wall, 2))
        manifest["outputs_sha256"] = {name: file_hash(stage / name) for name in ["e06_routes.csv.gz", "e06_probabilities.npz"]}
        (stage / "training_info.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        for name in ["e06_routes.csv.gz", "e06_probabilities.npz", "training_info.json"]:
            os.replace(stage / name, (results if name.endswith("json") else artifacts) / name)
    VERSIONED_CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    for record in per_split.values():
        for training in record["arms"].values():
            target = EXPERIMENT / training["versioned_checkpoint"]
            pending = target.with_suffix(".tmp")
            shutil.copyfile(EXPERIMENT / training["checkpoint"], pending)
            os.replace(pending, target)
            if file_hash(target) != training["checkpoint_sha256"]:
                raise ValueError(f"Versioned checkpoint differs from the trained one: {target}")
    print(f"Copied {sum(len(r['arms']) for r in per_split.values())} checkpoints to {VERSIONED_CHECKPOINTS}", flush=True)


if __name__ == "__main__":
    main()
