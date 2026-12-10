"""The numpy port of the paired bootstrap reproduces the stored intervals and the original experiment function."""
import importlib
import importlib.util
import sys

import numpy as np
import pytest

from mirepro import data as D
from mirepro import records as R
from mirepro.bootstrap import paired_ci


def test_stored_c1_interval_reproduced_exactly():
    """E07 C1 (D423 - F423), split 42: interval bounds equal bit for bit; mean differences to the last ulp
    (numpy's mean of one column vs of a multi-column block may round the last bit differently)."""
    stored = R.summary("e07")["per_split"]["42"]["paired"]["C1_raw"]
    va, d = D.scores("D423_raw", "42")
    vb, _ = D.scores("F423_raw", "42")
    got = paired_ci({"a": va, "b": vb}, d, {"x": ("a", "b")})["x"]
    assert got["sample_ci95"] == stored["sample_ci95"]
    assert got["dataset_ci95"] == stored["dataset_ci95"]
    assert got["sample_diff"] == pytest.approx(stored["sample_diff"], abs=1e-15)
    assert got["dataset_diff"] == pytest.approx(stored["dataset_diff"], abs=1e-15)


def test_joint_equals_single():
    rng = np.random.default_rng(1)
    a, b, c = (rng.integers(0, 2, 300).astype(float) for _ in range(3))
    ds = np.repeat(["p", "q", "r"], 100)
    joint = paired_ci({"a": a, "b": b, "c": c}, ds, {"ab": ("a", "b"), "ac": ("a", "c")})
    single = paired_ci({"a": a, "c": c}, ds, {"ac": ("a", "c")})
    assert joint["ac"] == single["ac"]


def test_port_matches_original_when_importable():
    """Compare with thesis/experiments/07_deep_finetune_long_context/scoring.py::paired_ci (needs its dependencies)."""
    for mod in ("torch", "sklearn", "tokenizers", "huggingface_hub", "yaml"):
        if importlib.util.find_spec(mod) is None:
            pytest.skip(f"the original scoring module needs {mod}")
    sys.path[:0] = [str(R.E07), str(R.THESIS)]
    try:
        scoring = importlib.import_module("scoring")
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"original module not importable here: {exc}")
    rng = np.random.default_rng(2)
    vals = {"a": rng.integers(0, 2, 500).astype(float), "b": rng.integers(0, 2, 500).astype(float)}
    ds = np.repeat(["x", "y", "z", "w", "v"], 100)
    assert scoring.paired_ci(vals, ds, {"p": ("a", "b")}) == paired_ci(vals, ds, {"p": ("a", "b")})
