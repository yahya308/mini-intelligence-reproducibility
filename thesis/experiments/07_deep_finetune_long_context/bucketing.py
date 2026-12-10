"""Length bucketing for the deep runs.

Training epoch: shuffle the fit rows with the split's RNG, cut the permutation into chunks of 1,024, sort each chunk by
encoder input length (stable), cut it into logical batches of 16, then shuffle the order of all logical batches with
the same RNG. Every logical batch is split into micro-batches of at most 2,048 padded tokens (a longer single
sequence is its own micro-batch); gradients are accumulated over the micro-batches of a logical batch.

Evaluation: rows sorted by input length (stable), batches of 8.
"""

import math

import numpy as np

LOGICAL_BATCH = 16
CHUNK = 1024
MICRO_TOKEN_CAP = 2048
EVAL_BATCH = 8


def logical_batches(rows, lengths, rng, logical=LOGICAL_BATCH, chunk=CHUNK):
    rows = np.asarray(rows)
    shuffled = rows[rng.permutation(len(rows))]
    batches = []
    for start in range(0, len(shuffled), chunk):
        part = shuffled[start:start + chunk]
        part = part[np.argsort(lengths[part], kind="stable")]
        batches.extend(part[k:k + logical] for k in range(0, len(part), logical))
    order = rng.permutation(len(batches))
    return [batches[i] for i in order]


def steps_per_epoch(n_rows, logical=LOGICAL_BATCH, chunk=CHUNK):
    full, rest = divmod(n_rows, chunk)
    return full * math.ceil(chunk / logical) + math.ceil(rest / logical)


def micro_batches(batch, lengths, cap=MICRO_TOKEN_CAP):
    """Greedy packing in ascending length; a micro-batch's padded size is rows x longest row."""
    batch = np.asarray(batch)
    batch = batch[np.argsort(lengths[batch], kind="stable")]
    micro, current, width = [], [], 0
    for row in batch:
        new_width = max(width, int(lengths[row]))
        if current and (len(current) + 1) * new_width > cap:
            micro.append(np.asarray(current))
            current, new_width = [], int(lengths[row])
        current.append(row)
        width = new_width
    micro.append(np.asarray(current))
    return micro


def padded_tokens(rows, lengths):
    return len(rows) * int(np.max(lengths[rows]))


def eval_batches(rows, lengths, batch=EVAL_BATCH):
    """Positions into ``rows`` (not row ids), length-sorted, in batches of ``batch``."""
    positions = np.argsort(lengths[np.asarray(rows)], kind="stable")
    return [positions[k:k + batch] for k in range(0, len(positions), batch)]
