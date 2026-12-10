"""The GraphRouter array wrapper equals the original data path on a small subset (CPU, real code path):

original: GraphRouterAdaptor._generate_router_data_csv (CSV + Parquet with embedding strings, the adaptor's own
split_by_dataset_then_prompt) + _generate_llm_embeddings + _generate_llm_descriptions_json, then the unmodified
``graph_router_prediction`` reading those files and training;
wrapper: ``replication_frame`` + embedding arrays + ``ArrayGraphRouter`` (with the vectorized evaluation helpers).
Compared: the data frame, the parsed embedding arrays, effect/cost arrays, masks, labels, the best/last metrics and
every weight of the trained model and of the saved best checkpoint. Stand-in 16-dimensional embeddings keep the
original CSV small."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

import bench_bridge as B
import e08_testkit as T
import graphrouter_wrap as G


def subset_rows(ctx, datasets=("finqa", "gpqa", "humaneval"), per_dataset=17, seed=0):
    """About 50 queries: whole prompt groups of three datasets (finqa has repeated prompts)."""
    rng = np.random.default_rng(seed)
    frame = ctx.frame
    rows = []
    for dataset in datasets:
        groups = frame[frame.dataset_id == dataset].groupby("prompt").indices
        keys = sorted(groups)
        dup = [k for k in keys if len(groups[k]) > 1][:1]
        pick = dup + [keys[int(i)] for i in rng.choice(len(keys), size=per_dataset, replace=False) if keys[int(i)] not in dup]
        for key in pick[:per_dataset]:
            rows.extend(frame.index[frame.dataset_id == dataset][groups[key]].tolist())
    return np.sort(np.asarray(rows, dtype=np.int64))


class GraphRouterEquivalenceTest(unittest.TestCase):
    EPOCHS = 12

    @classmethod
    def setUpClass(cls):
        from baselines.adaptors.common import get_unique_models
        from baselines.adaptors.graphrouter_adaptor import GraphRouterAdaptor
        from baselines.data_loader import BaselineDataLoader

        ctx = cls.ctx = T.context()
        models = ctx.models
        rows = cls.rows = subset_rows(ctx)
        costs = np.random.default_rng(5).uniform(0, 2e-3, size=(len(ctx.frame), len(models)))
        cls.table = T.standin(ctx, rows, dim=16)
        vectors = cls.table.by_text()
        descriptions = {e["key"]: e["text"] for e in cls.table.entries if e["kind"] != "prompt"}
        records = B.baseline_records(ctx.frame, models, rows, costs)
        cls.tmp = tempfile.TemporaryDirectory()
        tmp = Path(cls.tmp.name)
        adaptor = B.adaptor_instance(GraphRouterAdaptor)
        adaptor.baseline_loader = BaselineDataLoader(config=dict(results_dir=str(tmp), filters={}))
        adaptor.graphrouter_config = dict(
            split=dict(train_ratio=0.7), output={},
            llm_descriptions={m: dict(feature=descriptions[m]) for m in models},
            task_descriptions={d: dict(description=descriptions[d], metric="em") for d in set(ctx.frame.dataset_id)})
        adaptor.embedding_generator = B.CachedEmbeddingGenerator(vectors)
        adaptor.random_seed = 42
        all_models = get_unique_models(records)
        adaptor._generate_router_data_csv(records, all_models, tmp / "router_data.csv")
        adaptor._generate_llm_embeddings(all_models, tmp / "llm_description_embedding.pkl")
        adaptor._generate_llm_descriptions_json(all_models, tmp / "LLM_Descriptions.json")
        train_records, test_records = adaptor.baseline_loader.split_by_dataset_then_prompt(records, 0.7, 42)
        key_row = {(ctx.frame.dataset_id.iat[r], int(ctx.frame.record_index.iat[r])): int(r) for r in rows}
        cls.train_rows = np.unique([key_row[(r.dataset_id, r.record_index)] for r in train_records])
        cls.test_rows = np.unique([key_row[(r.dataset_id, r.record_index)] for r in test_records])

        mtgr, graph_nn = G.load_graphrouter()
        G.install_wandb_stub()
        cfg = dict(G.paper_config(tmp / "orig.pth", train_epoch=cls.EPOCHS))
        saved_device = mtgr.device
        mtgr.device = "cpu"
        try:
            original = mtgr.graph_router_prediction(router_data_path=str(tmp / "router_data.csv"),
                                                    llm_path=str(tmp / "LLM_Descriptions.json"),
                                                    llm_embedding_path=str(tmp / "llm_description_embedding.pkl"),
                                                    config=cfg, wandb=_Quiet())
        finally:
            mtgr.device = saved_device
        cls.original, cls.cfg_orig = original, cfg

        df, queries = G.replication_frame(ctx.frame, models, cls.train_rows, cls.test_rows, costs)
        query, task = G.query_task_matrices(cls.table, [q["prompt"] for q in queries],
                                            [q["task_id"] for q in queries], "task")
        cfg2 = dict(G.paper_config(tmp / "array.pth", train_epoch=cls.EPOCHS))
        cls.wrapper, cls.logger = G.run_router(df, query, task, cls.table.model_matrix(models), models, cfg2, "cpu")
        cls.df, cls.queries, cls.cfg_array = df, queries, cfg2

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_subset_size(self):
        self.assertGreaterEqual(len(self.queries), 45)
        self.assertLessEqual(len(self.queries), 60)
        self.assertGreater(len(self.rows), len(self.queries))  # a repeated finqa prompt is merged

    def test_frame(self):
        orig = self.original.data_df
        for column in ("task_id", "query", "record_index", "llm"):
            self.assertEqual(orig[column].tolist(), self.df[column].tolist(), column)
        for column in ("effect", "cost", "cost_usd"):
            np.testing.assert_array_equal(orig[column].to_numpy(dtype=float), self.df[column].to_numpy(dtype=float))

    def test_arrays(self):
        a, b = self.original, self.wrapper
        for name in ("query_embedding_list", "task_embedding_list", "effect_list", "cost_list", "cost_usd_list",
                     "label", "combined_edge", "llm_description_embedding"):
            np.testing.assert_array_equal(np.asarray(getattr(a, name)), np.asarray(getattr(b, name)), name)
        self.assertEqual(a.query_task_ids, b.query_task_ids)
        for name in ("mask_train", "mask_validate", "mask_test"):
            self.assertTrue(torch.equal(getattr(a, name), getattr(b, name)), name)
        self.assertEqual(a.edge_org_id, b.edge_org_id)
        self.assertEqual(a.edge_des_id, b.edge_des_id)

    def test_split_is_the_adaptor_split(self):
        n = len(self.ctx.models)
        test_q = set((np.flatnonzero(self.wrapper.mask_test.numpy()) // n).tolist())
        self.assertEqual(test_q, {q for q, item in enumerate(self.queries) if item["is_test"]})

    def test_metrics_and_weights(self):
        a, b = self.original.GNN_predict, self.wrapper.GNN_predict
        self.assertEqual(a.best_test_metrics, b.best_test_metrics)
        self.assertEqual(a.last_epoch_metrics, b.last_epoch_metrics)
        sa, sb = a.model.state_dict(), b.model.state_dict()
        self.assertEqual(sa.keys(), sb.keys())
        for key in sa:
            self.assertTrue(torch.equal(sa[key], sb[key]), key)
        ca = torch.load(self.cfg_orig["model_path"])
        cb = torch.load(self.cfg_array["model_path"])
        for key in ca:
            self.assertTrue(torch.equal(ca[key], cb[key]), key)

    def test_vectorized_helpers_equal_original(self):
        mtgr, graph_nn = G.load_graphrouter()
        gnn, data, ids = self.wrapper.GNN_predict, self.wrapper.data_for_test, self.wrapper.query_task_ids
        original_acc = graph_nn.GNN_prediction.compute_per_task_accuracy(gnn, data, ids)
        fast_acc = gnn.compute_per_task_accuracy(data, ids)
        self.assertEqual(list(original_acc.items()), list(fast_acc.items()))
        oc = graph_nn.GNN_prediction.compute_per_task_cost(gnn, data, ids)
        fc = gnn.compute_per_task_cost(data, ids)
        self.assertEqual(oc[0].keys(), fc[0].keys())
        for task in oc[0]:
            self.assertAlmostEqual(oc[0][task], fc[0][task], places=12)
        self.assertEqual(oc[2], fc[2])

    def test_best_picks_reproduce_best_metrics(self):
        pick = self.logger.best_pick
        ids = self.wrapper.query_task_ids
        n = len(self.ctx.models)
        score = self.wrapper.combined_edge[:, 1].reshape(-1, n)
        correct = (score[pick["query_index"], pick["pick"]] > 0).astype(float)
        tasks = np.asarray([ids[q] for q in pick["query_index"]])
        per_task = {t: float(correct[tasks == t].mean()) for t in dict.fromkeys(tasks)}
        best = self.wrapper.GNN_predict.best_test_metrics
        for task, value in per_task.items():
            self.assertAlmostEqual(best["per_task_acc"][task], value, places=12)


class _Quiet:
    def log(self, payload, step=None):
        pass


if __name__ == "__main__":
    unittest.main()
