"""Regression tests for the train/test boundary, support fallback, E05 arm comparisons and kNN mixtures."""

import unittest

import numpy as np
import pandas as pd

from evaluate import aligned, checked_models, evaluate_view
from evaluate_secondary import HYBRIDS, KNN_WEIGHTS, break_ties, combined_choices, validate_weights
from routing import FOLDS, LEVELS, STRENGTHS, TYPES, choose, fit_cells, grouped_folds, model_choices, score_table, select_strength


class E05RoutingTests(unittest.TestCase):
    def setUp(self):
        # Category zero usually favors model zero, but its 30 hard examples favor model one.
        self.diffs = np.repeat([0, 1, 2], [100, 29, 30])
        self.cats = np.zeros_like(self.diffs)
        self.scores = np.column_stack([self.diffs == 0, self.diffs != 0]).astype(float)
        self.fit = fit_cells(self.scores, self.cats, self.diffs)

    def test_support_cutoff_and_empty_category(self):
        result = model_choices(self.fit, 0)
        self.assertEqual(result[0].tolist(), [0, 0, 1])
        self.assertEqual(result[1].tolist(), [0, 0, 0])
        np.testing.assert_allclose(score_table(self.fit, 30)[0, 2],
                                   (self.scores[self.diffs == 2].mean(axis=0) + self.scores.mean(axis=0)) / 2)
        expected = np.broadcast_to(self.scores.mean(axis=0), (len(TYPES), len(LEVELS), 2))
        np.testing.assert_allclose(score_table(self.fit, np.inf), expected)

    def test_category_tie_prefers_train_best_single(self):
        scores = np.array([[1, 0], [0, 1], [0, 1]])
        fit = fit_cells(scores, np.array([0, 0, 1]), np.array([0, 1, 2]))
        self.assertTrue((model_choices(fit, 30) == 1).all())

    def test_duplicate_prompts_stay_together_and_ties_use_category(self):
        prompts = np.array([f"prompt {i // 2}" for i in range(120)])
        folds = grouped_folds(prompts, seed=42)
        np.testing.assert_array_equal(folds[::2], folds[1::2])
        self.assertEqual(len(set(folds)), FOLDS)
        categories = np.zeros((3, len(folds)), dtype=int)
        scores = np.tile([1., 0.], (len(folds), 1))
        strength, held_out = select_strength(scores, categories, categories, folds)
        self.assertTrue(np.isinf(strength))
        self.assertTrue(all(x == 1 for x in held_out))

    def test_changing_test_scores_never_changes_fit_or_cv(self):
        test = np.arange(len(self.scores)) % 7 == 0
        folds = grouped_folds(np.arange((~test).sum()), seed=42)
        categories = np.tile(self.cats, (3, 1))
        difficulties = np.tile(self.diffs, (3, 1))
        changed = self.scores.copy()
        changed[test] = 1 - changed[test]
        args = (test, categories, difficulties, folds)
        original = evaluate_view("headtail", 42, self.scores, *args)
        alternate = evaluate_view("headtail", 42, changed, *args)
        for arm in ("C", "D"):
            np.testing.assert_array_equal(original[0][arm], alternate[0][arm])
        self.assertEqual(original[1:], alternate[1:])

    def test_alignment_rejects_wrong_key_and_unknown_models(self):
        keys = pd.DataFrame({"dataset": ["a", "b"], "id": [1, 1]})
        table = keys.iloc[::-1].assign(model=["strong", "light"], score=[1, 1])
        rows = aligned(table, keys, list(keys))
        choices = checked_models(rows, "model", "score", np.eye(2), ["light", "strong"])
        np.testing.assert_array_equal(choices, [0, 1])
        with self.assertRaises(ValueError):
            aligned(table.assign(id=[8, 1]), keys, list(keys))
        with self.assertRaises(ValueError):
            checked_models(rows, "model", "score", np.eye(2), ["light", "other"])

    def test_strength_selection_picks_finite_value_when_it_wins(self):
        # Easy questions favour model zero and hard ones model one; every cell keeps at least 30 examples.
        diffs = np.repeat([0, 2], 200)
        scores = np.column_stack([diffs == 0, diffs == 2]).astype(float)
        folds = grouped_folds(np.arange(len(diffs)), seed=42)
        strength, held_out = select_strength(scores, np.zeros((3, len(diffs)), dtype=int), np.tile(diffs, (3, 1)), folds)
        self.assertTrue(np.isfinite(strength))
        self.assertLess(held_out[0], max(held_out))
        # Every finite strength is perfect here, so the exact tie goes to the strongest finite prior.
        self.assertEqual(strength, STRENGTHS[1])


class E05SecondaryTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.knn = rng.random((40, 5))
        self.table = rng.random((3, 40, 5))
        self.prior = rng.random(5)

    def test_break_ties_prefers_higher_train_prior(self):
        values = np.array([[.5, .5, .2], [.1, .4, .4], [.9, .3, .3]])
        prior = np.array([.1, .9, .95])
        np.testing.assert_array_equal(break_ties(values, prior), [1, 2, 0])

    def test_weight_one_is_pure_knn(self):
        expected = np.broadcast_to(break_ties(self.knn, self.prior), (3, len(self.knn)))
        np.testing.assert_array_equal(combined_choices(self.knn, self.table, 1., self.prior), expected)

    def test_weight_zero_is_table_choice_without_ties(self):
        result = combined_choices(self.knn, self.table, 0., self.prior)
        np.testing.assert_array_equal(result, self.table.argmax(axis=-1))
        np.testing.assert_array_equal(result, choose(self.table, int(self.prior.argmax())))

    def test_knn_weight_tie_prefers_more_knn(self):
        # Only model zero is ever correct, so every weight scores the same in inner validation.
        n = 60
        texts = np.array([f"shared words item extra{i % 7} tail{i}" for i in range(n)], dtype=object)
        scores = np.tile([1., 0., 0.], (n, 1))
        labels = np.zeros((3, n), dtype=int)
        folds = grouped_folds(np.array([f"prompt {i}" for i in range(n)]), seed=42)
        weights, curves = validate_weights(scores, labels, labels, texts, np.arange(n), folds)
        self.assertEqual(KNN_WEIGHTS[0], 1.)
        self.assertEqual(weights, {method: 1. for method in HYBRIDS})
        for curve in curves.values():
            self.assertEqual(curve, [1.] * len(KNN_WEIGHTS))


if __name__ == "__main__":
    unittest.main()
