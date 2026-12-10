"""E07 deep training (LoRA or full fine-tuning), validation-based epoch selection, prediction and checkpoints.

Recipe (README, "Derin kollar"): AdamW, head lr 1e-3, encoder lr from stage 0, weight decay 0.01, global gradient
norm clip 1.0, linear warmup over 6% of the steps planned for 5 epochs and linear decay to 0 at the end of epoch 5,
logical batch 16 from chunked length bucketing, micro-batches of at most 2,048 padded tokens with gradient
accumulation, gradient checkpointing only for micro-batches above a token threshold, at most 5 epochs, validation
BCE after every epoch (length-sorted batches of 8), early stop after 2 epochs without improvement, best state
restored (lowest validation BCE, earliest epoch on ties).
"""

import math
from dataclasses import asdict, dataclass
from functools import partial
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F

from bucketing import eval_batches, logical_batches, micro_batches, padded_tokens, steps_per_epoch
from deep_model import (ALPHA, LORA_DROPOUT, RANK, TARGETS, encoder_trainable, load_trainable_state,
                        no_decay_parameter_ids, set_checkpointing, trainable_state)

LR_GRIDS = {"lora": (1e-4, 2e-4, 5e-4), "full": (1e-5, 2e-5, 5e-5)}
MAX_SKIPPED_FRACTION = 0.01  # fp16: abort when GradScaler skips more than 1% of an epoch's steps ...
MAX_SKIPPED_IN_A_ROW = 20  # ... or more than 20 steps in a row


@dataclass(frozen=True)
class DeepSettings:
    variant: str
    encoder_lr: float
    amp: str = "bf16"
    head_lr: float = 1e-3
    weight_decay: float = 0.01
    rank: int = RANK
    alpha: int = ALPHA
    lora_dropout: float = LORA_DROPOUT
    clip: float = 1.0
    warmup_fraction: float = 0.06
    max_epochs: int = 5
    patience: int = 2
    logical_batch: int = 16
    chunk: int = 1024
    micro_token_cap: int = 2048
    gc_token_threshold: int = 2048
    eval_batch: int = 8
    init_seed: int = 42

    def describe(self):
        out = asdict(self)
        out.update(
            optimizer="torch.optim.AdamW(betas=(0.9, 0.999), eps=1e-8, foreach=False)",
            weight_decay_rule=("all trainable parameters (head and LoRA), as E06" if self.variant == "lora" else
                               "head: all parameters (E06 convention); encoder: all except LayerNorm weights "
                               "and biases (encoder has no biases)"),
            schedule="multiplier (s+1)/W for optimizer step s < W, else (T-s)/(T-W); T = 5 epochs of steps, "
                     "W = ceil(0.06 T)",
            loss="sum of BCE-with-logits over a micro-batch / (rows in the logical batch x 20)",
            encoder_precision=f"fp32 weights, {self.amp} autocast; layer-27 MLP fp32 at CLS only",
            head_precision="fp32",
            lora_targets=list(TARGETS) if self.variant == "lora" else None,
            lora_init="A Kaiming-uniform (a=sqrt 5) from CPU generator seeded init_seed; B zeros",
            head_init="torch.manual_seed(init_seed); E06 SuccessHead (same as E06 fit_arm)",
            dropout_seed="torch.manual_seed(init_seed) before the first epoch",
            grad_scaler=f"torch.amp.GradScaler (fp16 only); abort if more than {MAX_SKIPPED_FRACTION:.0%} of an "
                        f"epoch's steps or {MAX_SKIPPED_IN_A_ROW} steps in a row are skipped",
            nonfinite_loss="raise (fp16: per micro-batch; every precision: per optimizer step)",
            epoch_selection="lowest validation BCE, earliest epoch on ties; stop after `patience` epochs without "
                            "improvement; best state restored",
        )
        return out


class EarlyStopping:
    def __init__(self, patience):
        self.patience = patience
        self.best = math.inf
        self.best_epoch = 0
        self.bad_epochs = 0

    def update(self, epoch, value):
        """Return True when ``value`` is a strict improvement (ties keep the earlier epoch)."""
        if not np.isfinite(value):
            raise ValueError(f"Nonfinite validation loss at epoch {epoch}")
        if value < self.best:
            self.best, self.best_epoch, self.bad_epochs = value, epoch, 0
            return True
        self.bad_epochs += 1
        return False

    @property
    def stop(self):
        return self.bad_epochs >= self.patience


def lr_factor(step, warmup, total):
    if step < warmup:
        return (step + 1) / warmup
    return max(0.0, (total - step) / max(1, total - warmup))


def planned_steps(n_fit, settings):
    total = settings.max_epochs * steps_per_epoch(n_fit, settings.logical_batch, settings.chunk)
    return total, math.ceil(settings.warmup_fraction * total)


def optimizer_groups(router, settings):
    head = list(router.head.parameters())
    encoder = [p for _, p in encoder_trainable(router.encoder, settings.variant)]
    groups = [{"name": "head", "params": head, "lr": settings.head_lr, "weight_decay": settings.weight_decay}]
    if settings.variant == "lora":
        groups.append({"name": "lora", "params": encoder, "lr": settings.encoder_lr,
                       "weight_decay": settings.weight_decay})
    elif settings.variant == "full":
        skip = no_decay_parameter_ids(router.encoder)
        groups.append({"name": "encoder_decay", "params": [p for p in encoder if id(p) not in skip],
                       "lr": settings.encoder_lr, "weight_decay": settings.weight_decay})
        groups.append({"name": "encoder_no_decay", "params": [p for p in encoder if id(p) in skip],
                       "lr": settings.encoder_lr, "weight_decay": 0.0})
    else:
        raise ValueError(settings.variant)
    return groups


class RunData:
    """Encoder inputs (``[CLS] view [SEP]`` per row), their lengths, labels and an optional row guard."""

    def __init__(self, inputs, lengths, labels, pad_id, device, allowed=None):
        self.inputs, self.lengths, self.labels = inputs, np.asarray(lengths), labels
        self.pad_id, self.device, self.allowed = pad_id, torch.device(device), allowed

    def check(self, rows):
        if self.allowed is not None and not self.allowed[rows].all():
            raise RuntimeError("Row guard: a row outside the allowed set (fit + validation) was requested")

    def batch(self, rows):
        self.check(rows)
        width = int(self.lengths[rows].max())
        ids = torch.full((len(rows), width), self.pad_id, dtype=torch.long)
        mask = torch.zeros((len(rows), width), dtype=torch.long)
        for k, row in enumerate(rows):
            seq = torch.as_tensor(self.inputs[row])
            ids[k, :len(seq)] = seq
            mask[k, :len(seq)] = 1
        return ids.to(self.device, non_blocking=True), mask.to(self.device, non_blocking=True)

    def targets(self, rows):
        self.check(rows)
        y = self.labels[rows]
        if not np.isfinite(y).all():
            raise RuntimeError("Missing labels requested (masked rows)")
        return torch.as_tensor(y, dtype=torch.float32, device=self.device)


def bce_mean(logits, labels):
    return float(F.binary_cross_entropy_with_logits(torch.as_tensor(logits, dtype=torch.float64),
                                                    torch.as_tensor(labels, dtype=torch.float64)).item())


@torch.no_grad()
def predict_logits(router, data, rows, batch=8):
    """Logits in the order of ``rows``; computed in length-sorted batches of ``batch`` with the model in eval mode."""
    rows = np.asarray(rows)
    router.eval()
    out = None
    for positions in eval_batches(rows, data.lengths, batch):
        ids, mask = data.batch(rows[positions])
        logits = router(ids, mask).float().cpu().numpy()
        if out is None:
            out = np.empty((len(rows), logits.shape[1]), dtype=np.float32)
        out[positions] = logits
    if out is None or not np.isfinite(out).all():
        raise ValueError("Nonfinite or missing predictions")
    return out


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _peak(device):
    if device.type != "cuda":
        return {}
    return dict(peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                peak_reserved_bytes=torch.cuda.max_memory_reserved(device))


def train_deep(router, data, fit, valid, settings, batch_seed, log=print):
    """Train ``router`` in place on ``fit``; select the epoch on ``valid``. Returns (record, best validation logits)."""
    fit, valid = np.asarray(fit), np.asarray(valid)
    device = data.device
    data.check(fit)
    data.check(valid)
    groups = optimizer_groups(router, settings)
    params = [p for group in groups for p in group["params"]]
    if any(not p.requires_grad for p in params) or len({id(p) for p in params}) != len(params):
        raise ValueError("Optimizer parameters must be unique and trainable")
    if sum(p.numel() for p in params) != sum(p.numel() for p in router.parameters() if p.requires_grad):
        raise ValueError("Some trainable parameters are not in the optimizer")
    optimizer = torch.optim.AdamW([{k: v for k, v in g.items() if k != "name"} for g in groups],
                                  weight_decay=settings.weight_decay, foreach=False)
    total, warmup = planned_steps(len(fit), settings)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, partial(lr_factor, warmup=warmup, total=total))
    fp16 = settings.amp == "fp16"
    scaler = torch.amp.GradScaler(device.type, enabled=fp16)
    n_out = data.labels.shape[1]
    rng = np.random.default_rng(batch_seed)
    torch.manual_seed(settings.init_seed)
    stopper = EarlyStopping(settings.patience)
    history, best_state, best_logits, step, skipped_in_a_row = [], None, None, 0, 0
    per_epoch = steps_per_epoch(len(fit), settings.logical_batch, settings.chunk)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = perf_counter()
    for epoch in range(1, settings.max_epochs + 1):
        router.train()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        clock = perf_counter()
        loss_sum = torch.zeros((), dtype=torch.float64, device=device)
        counts = dict(steps=0, micro_batches=0, checkpointed_micro_batches=0, padded_tokens=0, real_tokens=0,
                      skipped_steps=0)
        norms = []
        for batch in logical_batches(fit, data.lengths, rng, settings.logical_batch, settings.chunk):
            n_logical = len(batch)
            batch_loss = torch.zeros((), dtype=torch.float64, device=device)
            for micro in micro_batches(batch, data.lengths, settings.micro_token_cap):
                tokens = padded_tokens(micro, data.lengths)
                checkpoint = tokens > settings.gc_token_threshold
                set_checkpointing(router.encoder, checkpoint)
                ids, mask = data.batch(micro)
                logits = router(ids, mask)
                loss = F.binary_cross_entropy_with_logits(logits, data.targets(micro), reduction="sum")
                loss = loss / (n_logical * n_out)
                if fp16 and not torch.isfinite(loss):
                    raise FloatingPointError(f"Nonfinite fp16 training loss at epoch {epoch}, step {step}")
                scaler.scale(loss).backward()
                batch_loss += loss.detach().double()
                counts["micro_batches"] += 1
                counts["checkpointed_micro_batches"] += int(checkpoint)
                counts["padded_tokens"] += tokens
                counts["real_tokens"] += int(data.lengths[micro].sum())
            set_checkpointing(router.encoder, False)
            if not torch.isfinite(batch_loss):
                raise FloatingPointError(f"Nonfinite training loss at epoch {epoch}, step {step}")
            loss_sum += batch_loss * n_logical
            scaler.unscale_(optimizer)
            norm = torch.nn.utils.clip_grad_norm_(params, settings.clip, error_if_nonfinite=not fp16)
            norms.append(norm.detach())
            scale = scaler.get_scale() if fp16 else None
            scaler.step(optimizer)
            scaler.update()
            if fp16 and scaler.get_scale() < scale:
                counts["skipped_steps"] += 1
                skipped_in_a_row += 1
                if skipped_in_a_row > MAX_SKIPPED_IN_A_ROW or counts["skipped_steps"] > MAX_SKIPPED_FRACTION * per_epoch:
                    raise FloatingPointError(f"GradScaler skipped {counts['skipped_steps']} steps in epoch {epoch} "
                                             f"({skipped_in_a_row} in a row; {per_epoch} steps per epoch)")
            else:
                skipped_in_a_row = 0
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            counts["steps"] += 1
        _sync(device)
        train_seconds = perf_counter() - clock
        clock = perf_counter()
        logits = predict_logits(router, data, valid, settings.eval_batch)
        _sync(device)
        eval_seconds = perf_counter() - clock
        val_bce = bce_mean(logits, data.labels[valid])
        improved = stopper.update(epoch, val_bce)
        if improved:
            best_state, best_logits = trainable_state(router), logits
        norms = torch.stack(norms).float().cpu().numpy()
        finite = norms[np.isfinite(norms)]
        row = dict(epoch=epoch, train_bce=float(loss_sum.item() / len(fit)), val_bce=val_bce, improved=improved,
                   lr_head_last=optimizer.param_groups[0]["lr"], lr_encoder_last=optimizer.param_groups[1]["lr"],
                   grad_norm_mean=float(finite.mean()) if len(finite) else None,
                   grad_norm_max=float(finite.max()) if len(finite) else None,
                   nonfinite_grad_norms=int(len(norms) - len(finite)),
                   train_seconds=train_seconds, eval_seconds=eval_seconds,
                   train_samples_per_s=len(fit) / train_seconds, eval_samples_per_s=len(valid) / eval_seconds,
                   **counts, **_peak(device))
        history.append(row)
        log(f"  epoch {epoch}: train BCE {row['train_bce']:.4f}, val BCE {val_bce:.5f}"
            f"{' *' if improved else ''}, {row['train_samples_per_s']:.1f} fit/s, {row['eval_samples_per_s']:.1f} "
            f"val/s, micro {counts['micro_batches']} (GC {counts['checkpointed_micro_batches']}), "
            f"peak {row.get('peak_allocated_bytes', 0) / 2**30:.2f} GiB")
        if stopper.stop:
            break
    load_trainable_state(router, best_state)
    check = predict_logits(router, data, valid, settings.eval_batch)
    restore_diff = float(np.abs(check - best_logits).max())
    if restore_diff > 1e-4:
        raise RuntimeError(f"Restored best state does not reproduce its validation logits ({restore_diff})")
    record = dict(best_epoch=stopper.best_epoch, min_val_bce=stopper.best, epochs_run=len(history),
                  stopped_early=len(history) < settings.max_epochs, planned_steps=total, warmup_steps=warmup,
                  optimizer_steps=step, restore_check_max_abs_logit_diff=restore_diff,
                  restore_check_val_bce=bce_mean(check, data.labels[valid]), history=history,
                  train_seconds_total=perf_counter() - started,
                  optimizer_groups=[dict(name=g["name"], lr=g["lr"], weight_decay=g["weight_decay"],
                                         parameters=int(sum(p.numel() for p in g["params"]))) for g in groups])
    return record, best_logits


def checkpoint_payload(router, meta):
    return dict(meta, state=trainable_state(router))


def save_full_checkpoint(path, router, meta):
    """Full fine-tuning checkpoint: encoder (canonical ModernBERT names) + head, fp32 safetensors (about 1.6 GB)."""
    import json

    from safetensors.torch import save_file

    from pipeline import _atomic

    state = trainable_state(router)
    tensors = {f"encoder.{k}": v.contiguous() for k, v in state["encoder"].items()}
    tensors.update({f"head.{k}": v.contiguous() for k, v in state["head"].items()})
    if any(t.dtype != torch.float32 for t in tensors.values()):
        raise ValueError("Full fine-tuning checkpoints are saved in fp32")
    metadata = {"e07": json.dumps(meta, sort_keys=True, default=str), "variant": "full"}
    _atomic(path, lambda tmp: save_file(tensors, str(tmp), metadata=metadata))


def load_full_checkpoint(path):
    """Read a full fine-tuning checkpoint back into the ``trainable_state`` layout."""
    from safetensors.torch import load_file

    tensors = load_file(str(path), device="cpu")
    state = {"variant": "full", "encoder": {}, "head": {}}
    for key, value in tensors.items():
        group, name = key.split(".", 1)
        state[group][name] = value
    return state
