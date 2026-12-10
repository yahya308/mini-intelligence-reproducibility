"""E07-B unit tests (README "E07-A ve E07-B"): w selection and its tie rule, the routing tie rule, the E06 gated
rule on the blend, no kNN neighbour leakage (and the mirror equal to E05's kNN), the w = 1 and w = 0 identities,
row alignment, the agreement analysis on a toy example, and one synthetic end-to-end run of the orchestrator."""

import unittest

import numpy as np
import pandas as pd

import pipeline  # noqa: F401  (E06 on sys.path)
import e07b_blend as eb
import run_e07b
from pipeline import index_sha256

KEY = ["dataset_id", "split", "record_index"]
WORDS = ("alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho sigma tau "
         "upsilon phi chi psi omega").split()


def toy_texts(n, seed=0):
    rng = np.random.default_rng(seed)
    return [" ".join(rng.choice(WORDS, size=rng.integers(4, 9))) for _ in range(n)]


class BlendSelectionTests(unittest.TestCase):
    def setUp(self):
        # q0: A right and confident, kNN mildly wrong; q1: kNN right and certain, A mildly wrong.
        self.p_a = np.array([[0.9, 0.1], [0.6, 0.4]], dtype=np.float32).astype(np.float64)
        self.p_knn = np.array([[0.4, 0.6], [0.0, 1.0]])
        self.labels = np.array([[1, 0], [0, 1]])
        self.prior = np.array([0.3, 0.7])

    def test_highest_validation_successes_and_ties_to_the_larger_w(self):
        p_a = np.array([[0.9, 0.1], [0.6, 0.4]])
        w, totals = eb.select_w(p_a, self.p_knn, self.labels, self.prior)
        # w = 0.2 is an exact tie on q0 (0.5 vs 0.5 within 1e-10) and goes to the prior's model 1 (wrong).
        self.assertEqual(totals, [1, 1, 1, 2, 2, 2, 2, 2, 2, 1, 1])
        self.assertEqual(w, 0.8)
        self.assertEqual(eb.largest_among((0.0, 0.5, 1.0), [3, 3, 3], 3), 1.0)
        self.assertEqual(eb.largest_among((0.0, 0.5, 1.0), [3, 4, 3], 4), 0.5)

    def test_grid_is_tenths(self):
        self.assertEqual(len(eb.W_GRID), 11)
        self.assertEqual(eb.W_GRID[0], 0.0)
        self.assertEqual(eb.W_GRID[-1], 1.0)
        np.testing.assert_allclose(np.diff(eb.W_GRID), 0.1, atol=1e-12)

    def test_bce_selection_lowest_loss_ties_to_the_larger_w(self):
        p = np.array([[0.75, 0.25], [0.25, 0.5]])  # dyadic values: every blend below is exact
        w, losses = eb.select_w_bce(p, p.copy(), self.labels, grid=(0.0, 0.5, 1.0))
        self.assertEqual(len(set(losses)), 1)
        self.assertEqual(w, 1.0)
        p_knn = np.array([[1.0, 0.0], [0.0, 1.0]])  # perfect kNN: w = 0 has the lowest loss
        w, losses = eb.select_w_bce(p, p_knn, self.labels)
        self.assertEqual(w, 0.0)
        self.assertEqual(int(np.argmin(losses)), 0)

    def test_route_tie_rule_is_e05s(self):
        np.testing.assert_array_equal(eb.route([[0.5, 0.5, 0.2]], [0.1, 0.9, 0.5]), [1])
        np.testing.assert_array_equal(eb.route([[0.5, 0.5 + 5e-11, 0.2]], [0.9, 0.1, 0.0]), [0])  # within 1e-10
        np.testing.assert_array_equal(eb.route([[0.5, 0.5 + 1e-9, 0.2]], [0.9, 0.1, 0.0]), [1])  # a real gap
        np.testing.assert_array_equal(eb.route([[0.4, 0.4, 0.4]], [0.2, 0.2, 0.1]), [0])  # prior tie: first

    def test_gated_rule_equals_e06_on_tie_free_probabilities(self):
        from train import routing_choices, select_threshold  # E06

        rng = np.random.default_rng(3)
        p = rng.random((400, 20)).astype(np.float32)
        labels = rng.integers(0, 2, size=(400, 20)).astype(np.float32)
        raw = eb.route(p, np.zeros(20))
        np.testing.assert_array_equal(raw, p.argmax(axis=1))
        ours, our_totals = eb.select_threshold(p, raw, labels, best=7)
        theirs, their_totals = select_threshold(p, labels, 7)
        self.assertEqual(ours, theirs)
        self.assertEqual(our_totals, their_totals)
        for threshold in (np.inf, 0.1, 0.0):
            gated, fallback = eb.gate(p, raw, 7, threshold)
            _, e06_gated, e06_fallback = routing_choices(p, 7, threshold)
            np.testing.assert_array_equal(gated, e06_gated)
            np.testing.assert_array_equal(fallback, e06_fallback)


class LeakageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.texts = toy_texts(80)
        cls.texts[70] = cls.texts[55]  # a test query identical to a validation query
        rng = np.random.default_rng(1)
        cls.labels = rng.integers(0, 2, size=(80, 5)).astype(np.float32)
        cls.fit = np.arange(0, 50)
        cls.valid = np.arange(50, 65)
        cls.queries = np.arange(50, 80)  # validation + test queries
        cls.texts[55] = cls.texts[60]  # two validation rows share text; neither is in the pool

    def test_neighbours_come_only_from_the_fit_rows(self):
        mirror = eb.knn_neighbors(self.texts, self.labels, self.fit, self.queries, ks=(3, 8, 32))
        for k, (neighbors, _) in mirror.items():
            self.assertEqual(neighbors.shape, (len(self.queries), k))
            self.assertTrue(eb.assert_no_leakage(neighbors, self.fit, self.queries))
            self.assertFalse(np.isin(neighbors, self.valid).any())

    def test_mirror_equals_e05_neighbor_scores_bit_for_bit(self):
        import knn_baseline  # E05

        mirror = eb.knn_neighbors(self.texts, self.labels, self.fit, self.queries, ks=(3, 8, 32))
        for k in (3, 8, 32):
            ours = eb.knn_estimates(self.texts, self.labels, self.fit, self.queries, k)
            self.assertTrue(eb.check_knn_mirror(mirror[k][1], ours))
        self.assertEqual(knn_baseline.K, 32)  # restored after the k override

    def test_leakage_and_mirror_violations_raise(self):
        mirror = eb.knn_neighbors(self.texts, self.labels, self.fit, self.queries, ks=(8,))
        neighbors, estimates = mirror[8]
        bad = neighbors.copy()
        bad[3, 0] = 60  # a validation row
        with self.assertRaises(AssertionError):
            eb.assert_no_leakage(bad, self.fit, self.queries)
        leaky = eb.knn_neighbors(self.texts, self.labels, np.arange(80), self.queries, ks=(8,))[8][0]
        with self.assertRaises(AssertionError):  # a pool that wrongly contains the queries finds them
            eb.assert_no_leakage(leaky, np.arange(80), self.queries)
        changed = estimates.copy()
        changed[0, 0] += 1e-12
        with self.assertRaises(AssertionError):
            eb.check_knn_mirror(changed, estimates)


class IdentityTests(unittest.TestCase):
    def test_w1_is_A_and_w0_is_kNN_exactly(self):
        rng = np.random.default_rng(2)
        p_a = rng.random((300, 20)).astype(np.float32)
        p_knn = rng.integers(0, 33, size=(300, 20)) / 32
        np.testing.assert_array_equal(eb.blend(p_a, p_knn, 1.0), p_a.astype(np.float64))
        np.testing.assert_array_equal(eb.blend(p_a, p_knn, 0.0), p_knn)
        prior = rng.random(20)
        np.testing.assert_array_equal(eb.route(eb.blend(p_a, p_knn, 1.0), prior), p_a.argmax(axis=1))
        np.testing.assert_array_equal(eb.route(eb.blend(p_a, p_knn, 0.0), prior), eb.route(p_knn, prior))

    def test_w0_routing_equals_e05_select_models(self):
        texts = toy_texts(120, seed=4)
        labels = np.random.default_rng(5).integers(0, 2, size=(120, 20)).astype(np.float32)
        pool, queries = np.arange(0, 90), np.arange(90, 120)
        p_knn = eb.knn_estimates(texts, labels, pool, queries)
        p_a = np.random.default_rng(6).random((30, 20)).astype(np.float32)
        ours = eb.route(eb.blend(p_a, p_knn, 0.0), eb.pool_prior(labels, pool))
        np.testing.assert_array_equal(ours, eb.knn_select(texts, labels, pool, queries))


class AlignmentTests(unittest.TestCase):
    def test_key_positions(self):
        source = pd.DataFrame({"dataset_id": ["a", "a", "b", "b"], "split": ["t"] * 4, "record_index": [1, 2, 1, 2]})
        wanted = source.iloc[[2, 0, 3]].reset_index(drop=True)
        np.testing.assert_array_equal(eb.key_positions(source, wanted, KEY), [2, 0, 3])
        with self.assertRaises(ValueError):
            eb.key_positions(source, pd.DataFrame({"dataset_id": ["c"], "split": ["t"], "record_index": [1]}), KEY)
        with self.assertRaises(ValueError):
            eb.key_positions(pd.concat([source, source.iloc[:1]]), wanted, KEY)

    def test_cached_rows_must_be_the_reconstructed_partition(self):
        part = dict(fit=np.array([0, 2, 3]), valid=np.array([1, 4]), test=np.array([5, 6, 7]))
        cache = dict(valid_rows=part["valid"].copy(), test_rows=part["test"].copy(),
                     valid_probabilities=np.zeros((2, 20), np.float32), test_probabilities=np.zeros((3, 20), np.float32))
        record = dict(valid_index_sha256=index_sha256(part["valid"]), test_index_sha256=index_sha256(part["test"]),
                      fit_index_sha256=index_sha256(part["fit"]), n_fit=3, n_validation=2, n_test=3)
        self.assertTrue(all(eb.check_cache_rows(cache, part, record).values()))
        shifted = dict(cache, valid_rows=np.array([1, 3]))
        with self.assertRaises(ValueError):
            eb.check_cache_rows(shifted, part, record)
        with self.assertRaises(ValueError):
            eb.check_cache_rows(cache, part, dict(record, n_fit=4))


class AgreementTests(unittest.TestCase):
    def test_agreement_on_a_toy_example(self):
        a = [0, 1, 2, 0, 1]
        k = [0, 2, 2, 1, 0]
        b = [0, 1, 2, 1, 2]
        labels = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 0], [0, 1, 0], [1, 1, 1]])
        r = eb.agreement(a, k, b, labels)
        self.assertEqual((r["n"], r["n_agree"], r["n_disagree"]), (5, 2, 3))
        self.assertAlmostEqual(r["agree_rate"], 0.4)
        self.assertAlmostEqual(r["acc_when_agree"], 0.5)
        self.assertEqual(r["b_same_when_agree"], 2)
        self.assertAlmostEqual(r["acc_a_when_disagree"], 2 / 3)
        self.assertAlmostEqual(r["acc_knn_when_disagree"], 2 / 3)
        self.assertAlmostEqual(r["acc_b_when_disagree"], 1.0)
        self.assertEqual((r["b_follows_a"], r["b_follows_knn"], r["b_other"]), (1, 1, 1))
        self.assertEqual((r["acc_b_follows_a"], r["acc_b_follows_knn"], r["acc_b_other"]), (1.0, 1.0, 1.0))
        self.assertEqual((r["disagree_a_right_knn_wrong"], r["disagree_knn_right_a_wrong"],
                          r["disagree_both_right"], r["disagree_both_wrong"]), (1, 1, 1, 0))


class SyntheticRunTests(unittest.TestCase):
    """The orchestrator's per-run path, summary and report on synthetic data (no bench files)."""

    def test_evaluate_split_summary_and_report(self):
        rng = np.random.default_rng(11)
        n, models = 240, [f"m{i:02d}" for i in range(20)]
        frame = pd.DataFrame({"dataset_id": np.repeat(["d1", "d2", "d3"], n // 3), "split": "test",
                              "record_index": np.arange(n), "prompt": toy_texts(n, seed=12)})
        labels = (rng.random((n, 20)) < np.linspace(0.3, 0.7, 20)).astype(float)
        frame = pd.concat([frame, pd.DataFrame(labels, columns=models)], axis=1)
        order = rng.permutation(n)
        test, train = np.sort(order[:70]), np.sort(order[70:])
        valid, fit = np.sort(train[:25]), np.sort(train[25:])
        part = dict(seed=42, train=train, test=test, fit=fit, valid=valid)
        p_val = rng.random((len(valid), 20)).astype(np.float32)
        p_test = rng.random((len(test), 20)).astype(np.float32)
        cache = dict(valid_rows=valid, test_rows=test, valid_probabilities=p_val, test_probabilities=p_test)
        best = int(labels[fit].astype(np.float32).mean(axis=0).argmax())
        from train import select_threshold, threshold_name  # E06

        thr, totals = select_threshold(p_val, labels[valid].astype(np.float32), best)
        record = dict(valid_index_sha256=index_sha256(valid), test_index_sha256=index_sha256(test),
                      fit_index_sha256=index_sha256(fit), n_fit=len(fit), n_validation=len(valid), n_test=len(test),
                      best_model_index=best, threshold=threshold_name(thr), val_successes_by_threshold=totals)
        texts = frame.prompt.tolist()
        test_frame = frame.iloc[test].reset_index(drop=True)
        artifact = {"probabilities": p_test[::-1].copy(), **{k: test_frame[k].to_numpy()[::-1] for k in KEY}}
        a_raw = p_test.argmax(axis=1)
        a_gate, _ = eb.gate(p_test, a_raw, best, thr)
        knn_fv = eb.knn_select(texts, labels, train, test)
        y = labels[test]
        refs = test_frame[KEY].copy()
        for name in run_e07b.REF_COLUMNS:
            refs[name] = rng.integers(0, 2, size=len(test)).astype(float)
        refs["D423_raw"], refs["D423_gate"] = eb.outcomes(a_raw, y), eb.outcomes(a_gate, y)
        refs["knn_prefix"] = eb.outcomes(knn_fv, y)
        routes = test_frame[KEY].copy()
        routes["D423_raw_model"] = np.asarray(models)[a_raw]
        routes["D423_gate_model"] = np.asarray(models)[a_gate]
        routes["content_tokens"] = rng.integers(10, 900, size=len(test))
        e05_models = np.asarray(models)[knn_fv]
        result, rows, arrays = run_e07b.evaluate_split("42", part, frame, models, texts, cache, record, artifact,
                                                       refs, routes, e05_models, KEY, log=lambda *_: None)
        self.assertTrue(all(result["sanity"].values()), result["sanity"])
        self.assertTrue(result["extra_checks"]["d423_threshold_reproduced"])
        self.assertTrue(result["extra_checks"]["d423_val_successes_by_threshold_reproduced"])
        self.assertFalse(result["rows"]["probs_D423_rows_in_test_order"])  # artifact rows were reversed
        self.assertIn(result["w"], eb.W_GRID)
        self.assertEqual(result["metrics"]["A_raw"]["sample_avg"], float(eb.outcomes(a_raw, y).mean()))
        self.assertEqual(result["test_w_curve"][-1]["sample_avg"], result["metrics"]["A_raw"]["sample_avg"])
        self.assertEqual(result["test_w_curve"][0]["sample_avg"], result["metrics"]["knn"]["sample_avg"])
        self.assertEqual(len(rows), len(test))
        self.assertEqual(arrays["p_b"].shape, (len(test), 20))
        e07_summary = {"per_split": {"42": {"metrics": {"D423_raw": result["metrics"]["A_raw"]}}}}
        S = run_e07b.build_summary({"42": result}, e07_summary)
        self.assertTrue(S["sanity_overall"]["A_metrics_equal_e07_summary"])
        self.assertIn("B_raw-A_raw", S["official_pairs"])
        text = run_e07b.report(S)
        self.assertIn("Birincil kıyas", text)
        # A cached test probability that differs from the artifact stops the run.
        bad = dict(cache, test_probabilities=p_test + np.float32(1e-3))
        with self.assertRaises(ValueError):
            run_e07b.evaluate_split("42", part, frame, models, texts, bad, record, artifact, refs, routes, e05_models,
                                    KEY, log=lambda *_: None)


if __name__ == "__main__":
    unittest.main()
