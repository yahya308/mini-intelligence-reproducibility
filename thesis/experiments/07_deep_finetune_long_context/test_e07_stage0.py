"""Stage 0 (learning-rate selection) never touches test rows (protocol test 7), and its selection rule."""

import unittest

import numpy as np

import pipeline  # noqa: F401
from deep_train import RunData
from recipe import run_lr_selection, select_lr


class StageZeroTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.labels = rng.integers(0, 2, size=(100, 20)).astype(np.float32)
        order = rng.permutation(100)
        self.part = dict(seed=42, fit=np.sort(order[:50]), valid=np.sort(order[50:65]), test=np.sort(order[65:90]),
                         train=np.sort(order[:65]))
        self.other = np.sort(order[90:])  # rows of neither the outer train nor the test set (e.g. ARC)

    def test_training_function_sees_only_fit_and_validation(self):
        seen = []

        def fake_train(lr, fit, valid, masked, allowed):
            seen.append(lr)
            np.testing.assert_array_equal(fit, self.part["fit"])
            np.testing.assert_array_equal(valid, self.part["valid"])
            self.assertTrue(np.isnan(masked[self.part["test"]]).all())
            self.assertTrue(np.isnan(masked[self.other]).all())
            np.testing.assert_array_equal(masked[fit], self.labels[fit])
            np.testing.assert_array_equal(masked[valid], self.labels[valid])
            self.assertFalse(allowed[self.part["test"]].any())
            self.assertEqual(int(allowed.sum()), len(fit) + len(valid))
            # The guarded data object refuses test rows for inputs and for labels.
            data = RunData([np.ones(3, dtype=np.int64)] * 100, np.full(100, 3), masked, 0, "cpu", allowed=allowed)
            data.batch(np.concatenate([fit[:3], valid[:3]]))
            with self.assertRaises(RuntimeError):
                data.batch(self.part["test"][:2])
            with self.assertRaises(RuntimeError):
                data.targets(self.part["test"][:2])
            unguarded = RunData([np.ones(3, dtype=np.int64)] * 100, np.full(100, 3), masked, 0, "cpu")
            with self.assertRaises(RuntimeError):
                unguarded.targets(self.part["test"][:2])  # masked labels: test outcomes are NaN
            return {"min_val_bce": {1e-4: 0.60, 2e-4: 0.58, 5e-4: 0.59}[lr]}

        chosen, results = run_lr_selection(self.labels, self.part, fake_train, (1e-4, 2e-4, 5e-4))
        self.assertEqual(seen, [1e-4, 2e-4, 5e-4])
        self.assertEqual(chosen, 2e-4)
        self.assertEqual(set(results), {1e-4, 2e-4, 5e-4})

    def test_overlapping_partition_is_refused(self):
        part = dict(self.part, test=np.concatenate([self.part["test"], self.part["fit"][:1]]))
        with self.assertRaises(RuntimeError):
            run_lr_selection(self.labels, part, lambda *a: {"min_val_bce": 0.5}, (1e-4,))

    def test_selection_rule_lowest_bce_ties_to_smaller_lr(self):
        self.assertEqual(select_lr({1e-4: {"min_val_bce": 0.5}, 2e-4: {"min_val_bce": 0.4},
                                    5e-4: {"min_val_bce": 0.4}}), 2e-4)
        self.assertEqual(select_lr({5e-5: {"min_val_bce": 0.3}, 1e-5: {"min_val_bce": 0.3}}), 1e-5)
        self.assertEqual(select_lr({1e-4: {"min_val_bce": 0.2}, 2e-4: {"min_val_bce": 0.4}}), 1e-4)

    def test_stage_zero_code_has_no_test_prediction(self):
        """The stage-0 function only calls train_deep (fit + validation); it never calls predict on test rows."""
        import inspect

        import run

        source = inspect.getsource(run.stage_lr)
        self.assertNotIn("predict", source)
        self.assertNotIn('part["test"]', source)
        self.assertIn("allowed=allowed", source)


if __name__ == "__main__":
    unittest.main()
