"""Evaluation helpers: the "input differs" subset metric (protocol test 8), E06-identical paired bootstrap,
contrast definitions, the decision rule, gated routing and the release-candidate rule."""

import unittest

import numpy as np

import pipeline  # noqa: F401
import scoring
from scoring import (CONTRASTS, contrast_pairs, paired_ci, release_candidate, route_arm, subset_accuracy,
                     summarize_pairs)


class SubsetTests(unittest.TestCase):
    def test_input_differs_subset_on_a_toy_example(self):
        content = np.array([10, 500, 423, 424, 2600, 50])
        scores = np.array([1, 0, 1, 1, 1, 0])
        mask = content > 423
        result = subset_accuracy(scores, mask)
        self.assertEqual(result["n_subset"], 3)  # 500, 424, 2600 (423 itself is not cut)
        self.assertAlmostEqual(result["subset"], 2 / 3)
        self.assertEqual(result["n_complement"], 3)
        self.assertAlmostEqual(result["complement"], 2 / 3)  # 10, 423, 50
        result = subset_accuracy([1, 1, 0], [False, False, False])
        self.assertIsNone(result["subset"])
        self.assertAlmostEqual(result["complement"], 2 / 3)


class BootstrapTests(unittest.TestCase):
    def test_paired_ci_reproduces_e06_paired_comparisons(self):
        import evaluate as e06_evaluate  # E06

        rng = np.random.default_rng(5)
        n = 300
        datasets = rng.choice(["a", "b", "c"], size=n)
        values = {name: rng.integers(0, 2, size=n).astype(float)
                  for name in [*e06_evaluate.ARMS, *e06_evaluate.REFERENCES]}
        theirs = e06_evaluate.paired_comparisons(values, datasets)
        pairs = {name: tuple(name.split("-")) for name in theirs}
        ours = paired_ci(values, datasets, pairs)
        self.assertEqual(set(ours), set(theirs))
        for name in theirs:
            for key in ("sample_diff", "sample_ci95", "dataset_diff", "dataset_ci95"):
                np.testing.assert_allclose(ours[name][key], theirs[name][key], rtol=0, atol=1e-15)

    def test_contrasts_are_the_preregistered_ones(self):
        self.assertEqual(CONTRASTS, {"C1": ("D423", "F423"), "C2": ("Ffull", "F423"), "C3": ("Dfull", "D423"),
                                     "C4": ("Dfull", "E06_B"), "C5": ("Dfull", "F423")})
        self.assertEqual(contrast_pairs("raw")["C4_raw"], ("Dfull_raw", "E06_B_raw"))
        self.assertEqual(contrast_pairs("gate")["C1_gate"], ("D423_gate", "F423_gate"))

    def test_decision_rule_needs_three_splits_in_one_direction(self):
        def split(lo, hi):
            return {"paired": {"C1_raw": {"sample_diff": (lo + hi) / 2, "sample_ci95": [lo, hi],
                                          "dataset_diff": 0.0, "dataset_ci95": [-1, 1]}}}

        per_split = {"a": split(0.1, 0.2), "b": split(0.05, 0.3), "c": split(0.01, 0.02), "d": split(-0.1, 0.1),
                     "e": split(-0.3, -0.1)}
        out = summarize_pairs(per_split, list(per_split))["C1_raw"]
        self.assertEqual(out["sample"]["ci_pos"], ["a", "b", "c"])
        self.assertEqual(out["sample"]["ci_neg"], ["e"])
        self.assertEqual(out["sample"]["robust"], "positive")
        per_split["c"] = split(-0.01, 0.02)
        self.assertEqual(summarize_pairs(per_split, list(per_split))["C1_raw"]["sample"]["robust"], "no")


class RoutingTests(unittest.TestCase):
    def test_gated_routing_is_e06s_rule(self):
        p = np.array([[.50, .55], [.40, .80], [.60, .45]])
        matrix = np.array([[1, 0], [0, 1], [1, 1]])
        routed = route_arm(p, matrix, best=0, threshold=0.2)
        np.testing.assert_array_equal(routed["raw"], [1, 1, 0])
        np.testing.assert_array_equal(routed["gate"], [0, 1, 0])
        np.testing.assert_array_equal(routed["fallback"], [True, False, True])
        np.testing.assert_array_equal(routed["raw_score"], [0, 1, 1])
        np.testing.assert_array_equal(routed["gate_score"], [1, 1, 1])
        self.assertTrue(np.all(route_arm(p, matrix, 0, np.inf)["gate"] == 0))
        self.assertEqual(scoring.threshold_value("always_fallback"), np.inf)

    def test_release_candidate_is_lowest_mean_validation_bce(self):
        records = {"F423": {s: {"min_val_bce": 0.58} for s in "abcde"},
                   "D423": {s: {"min_val_bce": 0.57 + 0.001 * i} for i, s in enumerate("abcde")}}
        result = release_candidate(records, list("abcde"))
        self.assertEqual(result["arm"], "D423")
        self.assertAlmostEqual(result["mean_val_bce"]["D423"], 0.572)


if __name__ == "__main__":
    unittest.main()
