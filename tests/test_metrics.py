"""Unit tests of the metric definitions (paper, section 'Task, Benchmark and Metrics')."""
import numpy as np
import pytest

from mirepro.metrics import dataset_avg, gain_at_b, gap_at_o, mean_sd, robust


def test_dataset_avg_weights_datasets_equally():
    scores = [1, 1, 1, 0]           # dataset a: 3/3, dataset b: 0/1
    assert dataset_avg(scores, ["a", "a", "a", "b"]) == pytest.approx(0.5)
    assert np.mean(scores) == pytest.approx(0.75)


def test_population_sd():
    m, sd = mean_sd([0.70, 0.72, 0.74])
    assert m == pytest.approx(0.72)
    assert sd == pytest.approx(np.std([0.70, 0.72, 0.74], ddof=0))


def test_gain_and_gap():
    r, b, o = {"x": 0.8, "y": 0.5}, {"x": 0.4, "y": 0.5}, {"x": 1.0, "y": 1.0}
    assert gain_at_b(r, b, ["x", "y"]) == pytest.approx(0.5)
    assert gap_at_o(r, o, ["x", "y"]) == pytest.approx(0.35)


def test_robustness_rule():
    assert robust(3, 0) == "positive"
    assert robust(0, 3) == "negative"
    assert robust(2, 2) == "no"
