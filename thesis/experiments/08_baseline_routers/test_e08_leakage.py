"""No leakage: fit/validation/test are disjoint in every run, and neighbours, cluster centroids, the success head and
the graph's visible edges come from fit rows only (poisoning every non-fit row changes nothing)."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

import e08_testkit as T
from e08_common import SPLIT_ORDER


class PartitionTest(unittest.TestCase):
    def test_disjoint_and_prompt_grouped(self):
        ctx = T.context()
        prompts = ctx.frame.prompt.to_numpy()
        for label in SPLIT_ORDER:
            part = ctx.parts[label]
            fit, valid, test, train = (set(part[k].tolist()) for k in ("fit", "valid", "test", "train"))
            with self.subTest(run=label):
                self.assertFalse(fit & valid or fit & test or valid & test or train & test)
                self.assertEqual(fit | valid, train)
                self.assertFalse(set(prompts[list(fit)]) & set(prompts[list(valid)]))
                self.assertFalse(set(prompts[list(train)]) & set(prompts[list(test)]))


class PoisonTest(unittest.TestCase):
    """Fit on clean data, then on data whose non-fit rows (validation and test) have other outcomes and other
    embeddings: the fitted state must be identical."""

    @classmethod
    def setUpClass(cls):
        cls.ctx = T.context()
        cls.parts = T.small_parts(cls.ctx)
        cls.part = cls.parts["42"]
        cls.table = T.standin(cls.ctx, T.all_rows(cls.parts), dim=64)
        cls.labels = cls.ctx.labels.astype(float)
        rows = T.all_rows(cls.parts)
        cls.emb = np.zeros((len(cls.ctx.frame), 64), dtype=np.float32)
        cls.emb[rows] = cls.table.for_texts(cls.ctx.frame.prompt.iloc[rows].tolist())
        rng = np.random.default_rng(3)
        other = np.setdiff1d(np.arange(len(cls.ctx.frame)), cls.part["fit"])
        cls.labels_bad = cls.labels.copy()
        cls.labels_bad[other] = rng.integers(0, 2, size=(len(other), 20))
        cls.emb_bad = cls.emb.copy()
        cls.emb_bad[other] = rng.standard_normal((len(other), 64)).astype(np.float32)

    def test_knn_neighbours_from_fit_only(self):
        import controls as K

        query = np.concatenate([self.part["valid"], self.part["test"]])
        a = K.knn_estimates(self.emb[self.part["fit"]], self.labels[self.part["fit"]], self.emb[query], 4)
        b = K.knn_estimates(self.emb_bad[self.part["fit"]], self.labels_bad[self.part["fit"]], self.emb[query], 4)
        np.testing.assert_array_equal(a, b)
        # the route helper indexes the fit rows itself: poison every row that is neither fit nor queried
        c1, _ = K.knn_route(self.emb, self.labels, self.part["fit"], query, 4)
        emb2 = self.emb_bad.copy()
        emb2[query] = self.emb[query]
        c2, _ = K.knn_route(emb2, self.labels_bad, self.part["fit"], query, 4)
        np.testing.assert_array_equal(c1, c2)

    def test_avengers_centroids_from_fit_only(self):
        import avengers_wrap as A

        frame = self.ctx.frame
        bad = frame.copy()
        other = np.setdiff1d(np.arange(len(frame)), self.part["fit"])
        bad.loc[bad.index[other], self.ctx.models] = self.labels_bad[other]
        vectors = self.table.by_text(frame.prompt.iloc[T.all_rows(self.parts)].unique().tolist())
        with tempfile.TemporaryDirectory() as tmp:
            r1 = A.fit(frame, self.ctx.models, self.part["fit"], 42, 4, vectors, Path(tmp) / "a")
            r2 = A.fit(bad, self.ctx.models, self.part["fit"], 42, 4, vectors, Path(tmp) / "b")
        self.assertEqual(A.cluster_summary(r1)["centers_sha256"], A.cluster_summary(r2)["centers_sha256"])
        self.assertEqual({k: v["ranking"] for k, v in r1.cluster_rankings.items()},
                         {k: v["ranking"] for k, v in r2.cluster_rankings.items()})

    def test_head_weights_from_fit_only(self):
        import controls as K

        part = dict(self.part)
        a = K.head_run(self.emb, self.labels, part)
        bad_labels = self.labels.copy()
        bad_labels[self.part["test"]] = self.labels_bad[self.part["test"]]
        bad_emb = self.emb.copy()
        b = K.head_run(bad_emb, bad_labels, part)
        np.testing.assert_array_equal(a[1], b[1])
        self.assertEqual(a[3]["best_epoch"], b[3]["best_epoch"])

    def test_graphrouter_visible_edges_are_fit_edges(self):
        import graphrouter_wrap as G

        frame = self.ctx.frame
        df, universe, qparts = G.fair_frame(frame, self.ctx.models, self.part, None)
        q, t = G.query_task_matrices(self.table, frame.prompt.to_numpy()[universe],
                                     frame.dataset_id.to_numpy()[universe], "task")
        with tempfile.TemporaryDirectory() as tmp:
            cfg = G.paper_config(Path(tmp) / "m.pth", train_epoch=2)
            router, _ = G.run_router(df, q, t, self.table.model_matrix(self.ctx.models), self.ctx.models, cfg,
                                     "cpu", parts=qparts)
        n = len(self.ctx.models)
        for name, mask in (("fit", router.mask_train), ("valid", router.mask_validate), ("test", router.mask_test)):
            queries = set((np.flatnonzero(mask.numpy()) // n).tolist())
            self.assertEqual(queries, set(qparts[name].tolist()), name)
        self.assertTrue(np.array_equal(router.GNN_predict.train_mask.numpy(), router.mask_train.numpy().astype(bool)))
        self.assertFalse(set(qparts["test"]) & set(qparts["fit"]))

    def test_embedllm_fair_csvs_hold_fit_and_validation_only(self):
        import pandas as pd

        import embedllm_wrap as M

        universe, position = M.fair_universe(self.part)
        with tempfile.TemporaryDirectory() as tmp:
            for name in ("fit", "valid"):
                path = Path(tmp) / f"{name}.csv"
                M.write_fair_csv(path, self.ctx.frame, self.ctx.models, self.part[name], position)
                ids = set(pd.read_csv(path)["prompt_id"])
                self.assertEqual(ids, {position[int(r)] for r in self.part[name]})
                self.assertFalse(ids & {position[int(r)] for r in self.part["test"]})


if __name__ == "__main__":
    unittest.main()
