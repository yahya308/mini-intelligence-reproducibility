"""Shared fixtures for the E08 tests: the E07 input context (private file; tests skip without it), a small subset of
records (``run_e08.smoke_parts``), stand-in embeddings and an ``Env`` writing into a temp folder. CPU only."""

import functools
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
sys.dont_write_bytecode = True

import numpy as np  # noqa: E402

import e08_common as C  # noqa: E402
import embeddings as E  # noqa: E402


@functools.lru_cache(maxsize=1)
def context():
    path = Path(os.environ.get("E08_INPUTS", str(C.INPUTS)))
    if not path.exists():
        raise unittest.SkipTest(f"private input file missing: {path}")
    return C.load_inputs(path)


def small_parts(ctx=None):
    import run_e08

    return run_e08.smoke_parts(ctx or context())


def all_rows(parts):
    return np.unique(np.concatenate([np.concatenate([p["fit"], p["valid"], p["test"]]) for p in parts.values()]))


def standin(ctx, rows, dim=C.EMBED_DIM, seed=0):
    descriptions = E.load_descriptions(models=ctx.models, datasets=sorted(set(ctx.frame.dataset_id)))
    entries = E.build_texts(ctx.frame, ctx.models, descriptions)
    keep = set(ctx.frame.prompt.iloc[np.asarray(rows)])
    entries = [e for e in entries if e["kind"] != "prompt" or e["text"] in keep]
    return E.standin_table(entries, dim=dim, seed=seed)


def make_env(ctx, parts, table, root=None, settings=None, costs=None, frame=None):
    """An Env on a temp output root; ``frame`` may replace the context frame (e.g. with scrambled test outcomes)."""
    import run_e08

    root = Path(root or tempfile.mkdtemp(prefix="e08_test_"))
    args = SimpleNamespace(device="cpu", splits=None, no_repeat=True, router=None, embeddings="standin")
    record = dict(git=dict(commit="test", dirty=None))
    if frame is not None:
        ctx = SimpleNamespace(frame=frame, models=ctx.models, parts=ctx.parts, source=ctx.source,
                              labels=frame[ctx.models].to_numpy(dtype=np.float32))
    env = run_e08.Env(args, C.Paths(root), record, settings or run_e08.smoke_settings(), ctx, None, parts)
    env.table = table
    rows = all_rows(parts)
    emb = np.zeros((len(ctx.frame), table.dim), dtype=np.float32)
    emb[rows] = table.for_texts(ctx.frame.prompt.iloc[rows].tolist())
    env.record_emb = emb
    env.costs = costs if costs is not None else np.random.default_rng(1).uniform(0, 1e-3, (len(ctx.frame),
                                                                                           len(ctx.models)))
    env.costs_id = "test-costs"
    return env


def scrambled_test_frame(ctx, parts, seed=7, label="42"):
    """A frame copy whose test-row outcomes are scrambled (and test prompts kept): what selection must not see."""
    frame = ctx.frame.copy()
    test = parts[label]["test"]
    rng = np.random.default_rng(seed)
    frame.loc[frame.index[test], ctx.models] = rng.integers(0, 2, size=(len(test), len(ctx.models))).astype(float)
    return frame
