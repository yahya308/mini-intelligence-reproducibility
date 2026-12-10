"""Regression checks for E06 split isolation, route validation and paired metrics."""

import unittest

import numpy as np
import pandas as pd

from data import KEY, build_splits
from evaluate import align_rows, checked_outcomes, gating_effect, paired_comparisons, probability_metrics


class EvaluationTests(unittest.TestCase):
    def test_transfer_excludes_matching_training_text_and_other_transfer_targets(self):
        base = pd.DataFrame({"dataset_id": ["code", "math", "livecodebench", "math"],
                             "prompt": ["same", "other", "same", "arc duplicate"]})
        frame = pd.concat([base, pd.DataFrame({"dataset_id": ["arcc"], "prompt": ["arc duplicate"]})],
                          ignore_index=True)
        splits = build_splits(base, frame, {42: np.array([True, False, True, False])})
        np.testing.assert_array_equal(splits["livecodebench"][0], [1, 3])
        np.testing.assert_array_equal(splits["arcc"][0], [0, 1, 2])
        self.assertEqual(splits["42"][1].tolist(), [0, 2])
        with self.assertRaisesRegex(ValueError, "Identical full prompts"):
            build_splits(base, frame, {42: np.array([True, False, False, False])})

    def test_reordered_and_invalid_routes(self):
        keys = pd.DataFrame([["math", "test", 1], ["math", "test", 2]], columns=KEY)
        rows = keys.assign(score=[0, 1]).iloc[::-1]
        self.assertEqual(align_rows(rows, keys).score.tolist(), [0, 1])
        with self.assertRaises(ValueError):
            align_rows(pd.concat([rows.iloc[:1]]*2), keys)
        matrix = np.eye(2)
        np.testing.assert_array_equal(checked_outcomes(matrix, ["x","y"], ["x","x"]), [1,0])
        with self.assertRaises(ValueError):
            checked_outcomes(matrix, ["x","y"], ["other","x"])
        with self.assertRaises(ValueError):
            checked_outcomes(matrix, ["x","y"], ["x","x"], expected=[0,1])

    def test_bootstrap_uses_paired_rows_and_equal_dataset_weights(self):
        raw = np.array([0., 0., 0., 1.])
        gated = 1. - raw
        labels = {"A_raw": raw, "B_raw": gated, "A_gate": raw, "B_gate": gated}
        stats = paired_comparisons(labels, np.array(["large"]*3 + ["small"]))
        self.assertEqual(stats["B_raw-A_raw"]["sample_diff"], .5)
        self.assertEqual(stats["B_raw-A_raw"]["dataset_ci95"], [0., 0.])
        self.assertEqual(stats["A_gate-A_raw"]["sample_ci95"], [0., 0.])

    def test_fallback_effect_distinguishes_trigger_from_changed_choice(self):
        routes = pd.DataFrame({"A_raw_model":["x","y","x"], "A_gate_model":["x","x","x"],
                               "best_model":["x"]*3, "A_fallback":[True,True,False]})
        outcome = gating_effect(routes, "A", {"A_gate": np.array([0,1,1]), "A_raw": np.array([0,0,1])})
        self.assertEqual((outcome["triggered"],outcome["changed_model"],outcome["gained"]), (2,1,1))
        routes.loc[1, "best_model"] = "y"
        with self.assertRaises(ValueError):
            gating_effect(routes, "A", {"A_raw": np.zeros(3), "A_gate": np.zeros(3)})

    def test_probabilities_are_paired_to_twenty_binary_outcomes(self):
        y = np.array([[0.,1.]])
        self.assertEqual(probability_metrics(y,y)["brier"], 0)
        with self.assertRaises(ValueError):
            probability_metrics(np.array([[0.,np.nan]]),y)


if __name__ == "__main__":
    unittest.main()
