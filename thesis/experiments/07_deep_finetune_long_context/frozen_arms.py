"""Frozen arms F423 and Ffull: E06's feature extraction and E06-A's head recipe, for either input view.

Extraction mirrors E06 ``extract.py`` step by step: equal encoder inputs are encoded once (first-appearance order),
unique inputs are sorted by length (stable) and encoded in batches of 8 with autocast; the last MLP runs in fp32;
the CLS residual entering the last MLP is captured and replayed in fp32 through E06 ``encoder.load_final_mlp``
(MLP + ``final_norm``); the replay is the pooled feature, and it is checked against the encoder's own output with
E06's thresholds. With the 423 view, on E06's GPU and precision, this reproduces E06's features bit for bit.

The head is trained by E06 ``train.fit_arm("A", ...)`` unchanged (16 epochs, batch 128, AdamW lr 1e-3, wd 0.01,
seed 42, lowest validation BCE with earliest tie), with E06's gated fallback threshold selection.
"""

from time import perf_counter

import numpy as np
import torch
from torch import nn

from deep_model import AMP_DTYPES

E06_BATCH = 8


class FP32MLP(nn.Module):
    """Identical to E06 extract.FP32MLP. Not imported from there: extract.py puts the E05 folder first on sys.path
    at import time, which would make a later ``import evaluate`` load E05's evaluate.py instead of E06's."""

    def __init__(self, mlp):
        super().__init__()
        self.mlp = mlp

    def forward(self, hidden_states):
        with torch.autocast("cuda", enabled=False):
            return self.mlp(hidden_states.float())


@torch.inference_mode()
def extract_pooled(encoder, inputs, views, rows, n_rows, pad_id, amp="bf16", log=print):
    """Pooled CLS features (fp32) for ``rows``; other rows are NaN.

    ``inputs[i]`` is the encoder input ``[CLS] view [SEP]`` of row ``i`` and ``views[i]`` its content view
    (the deduplication key, as in E06).
    """
    from encoder import load_final_mlp  # E06

    device = next(encoder.parameters()).device
    last = encoder.layers[-1]
    original_mlp = last.mlp
    last.mlp = FP32MLP(original_mlp).eval()
    replay = load_final_mlp(str(device)).eval()
    states, inverse, by_state = [], [], {}
    for row in rows:
        position = by_state.get(views[row])
        if position is None:
            position = len(states)
            by_state[views[row]] = position
            states.append(inputs[row])
        inverse.append(position)
    ordered = sorted(range(len(states)), key=lambda i: len(states[i]))
    hidden = encoder.config.hidden_size
    pooled = np.empty((len(states), hidden), dtype=np.float32)
    captures = []

    def capture_cls(module, args):
        captures.append(args[0][:, 0].float().contiguous())

    handle = last.mlp_norm.register_forward_pre_hook(capture_cls)
    max_abs, sum_abs, min_cos = 0.0, 0.0, 1.0
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    clock = perf_counter()
    try:
        for start in range(0, len(ordered), E06_BATCH):
            positions = ordered[start:start + E06_BATCH]
            width = max(len(states[i]) for i in positions)
            ids = np.full((len(positions), width), pad_id, dtype=np.int64)
            valid = np.zeros(ids.shape, dtype=np.int64)
            for k, i in enumerate(positions):
                ids[k, :len(states[i])] = states[i]
                valid[k, :len(states[i])] = 1
            with torch.autocast("cuda", dtype=AMP_DTYPES[amp]):
                stock = encoder(input_ids=torch.from_numpy(ids).to(device),
                                attention_mask=torch.from_numpy(valid).to(device)).last_hidden_state[:, 0]
            if len(captures) != 1:
                raise RuntimeError("Expected a single final-layer pre-MLP residual")
            residual = captures.pop()
            replayed = replay(residual)
            error = (stock - replayed).abs()
            max_abs = max(max_abs, error.max().item())
            sum_abs += error.double().sum().item()
            min_cos = min(min_cos, torch.nn.functional.cosine_similarity(stock, replayed).min().item())
            if not torch.isfinite(replayed).all() or not torch.isfinite(stock).all():
                raise RuntimeError("Nonfinite CLS representation")
            pooled[positions] = replayed.cpu().numpy()
            if (start // E06_BATCH + 1) % 256 == 0:
                log(f"  encoded {start + len(positions)}/{len(ordered)} unique inputs in {perf_counter() - clock:.1f}s")
    finally:
        handle.remove()
        last.mlp = original_mlp
    seconds = perf_counter() - clock
    mean_abs = sum_abs / max(1, pooled.size)
    if max_abs > 3e-4 or mean_abs > 1e-5 or min_cos < 0.99999:  # E06 extract.py thresholds
        raise RuntimeError(f"Encoder vs fp32 replay parity failed: {max_abs}, {mean_abs}, {min_cos}")
    out = np.full((n_rows, hidden), np.nan, dtype=np.float32)
    out[np.asarray(rows)] = pooled[np.asarray(inverse)]
    peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
    info = dict(encoded_rows=len(rows), unique_inputs=len(states), batch_size=E06_BATCH, amp=amp,
                forward_seconds=seconds, inputs_per_s=len(states) / seconds, cuda_peak_allocated_bytes=peak,
                replay_vs_encoder_max_abs=max_abs, replay_vs_encoder_mean_abs=mean_abs,
                replay_vs_encoder_min_cosine=min_cos,
                unique_order_note="unique inputs in first-appearance order over the requested rows, sorted by length")
    return out, info


def train_frozen_arm(pooled, part, labels, device):
    """E06-A recipe on pooled features: returns head, validation/test probabilities and E06's training record."""
    import train as e06_train  # E06

    fit, valid, test = part["fit"], part["valid"], part["test"]
    for rows in (fit, valid, test):
        if not np.isfinite(pooled[rows]).all():
            raise ValueError("Missing frozen features for requested rows")
    features = (torch.as_tensor(pooled, device=device, dtype=torch.float32),)
    clock = perf_counter()
    model, val_p, training = e06_train.fit_arm("A", features, None, fit, valid, labels[fit], labels[valid],
                                               part["seed"])
    best = int(labels[fit].mean(axis=0).argmax())
    threshold, wins = e06_train.select_threshold(val_p, labels[valid], best)
    test_rows = torch.as_tensor(test, dtype=torch.long, device=device)
    test_p = torch.sigmoid(e06_train.logits_for(model, features, test_rows)).cpu().numpy()
    if test_p.shape != (len(test), labels.shape[1]) or not np.isfinite(test_p).all():
        raise ValueError("Invalid test probabilities")
    training.update(threshold=e06_train.threshold_name(threshold), val_successes_by_threshold=wins,
                    seconds=perf_counter() - clock)
    return model, val_p.astype(np.float32), test_p.astype(np.float32), threshold, best, training
