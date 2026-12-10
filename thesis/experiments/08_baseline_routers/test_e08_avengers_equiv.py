"""The Avengers wrapper equals the original adaptor + router path on a small subset (CPU):

original: ``AvengersProAdaptor.convert()`` (its own load -> split_by_dataset_then_prompt -> JSONL files, the loader
returning our records), then the unmodified ``SimpleClusterRouter`` (real ``EmbeddingGenerator`` pointed at an
unreachable address, so any cache miss would fail) with its class-level cache filled, ``run_routing()``;
wrapper: ``avengers_wrap.replicate`` on the same train/test rows.
Compared: the JSONL files, cluster centers, every routed item and the router's own metrics; and the record-level
choices of repeated prompts."""

import contextlib
import io
import tempfile
import unittest
from pathlib import Path

import numpy as np

import avengers_wrap as A
import bench_bridge as B
import e08_testkit as T
from e08_common import THESIS, array_sha256, file_sha256


class AvengersEquivalenceTest(unittest.TestCase):
    PARAMS = dict(A.PAPER, n_clusters=8)

    @classmethod
    def setUpClass(cls):
        from baselines.adaptors.avengerspro_adaptor import AvengersProAdaptor
        from baselines.AvengersPro.config import SimpleClusterConfig
        from baselines.AvengersPro.simple_cluster_router import SimpleClusterRouter

        ctx = cls.ctx = T.context()
        parts = T.small_parts(ctx)
        frame, models = ctx.frame, ctx.models
        rows = np.sort(np.concatenate([parts["42"]["train"], parts["42"]["test"]]))
        finqa = frame[(frame.dataset_id == "finqa") & frame.prompt.duplicated(keep=False)]
        dup_prompt = sorted(finqa.prompt.unique())[0]
        cls.dup_rows = np.flatnonzero((frame.dataset_id == "finqa").to_numpy() & (frame.prompt == dup_prompt).to_numpy())
        rows = np.unique(np.concatenate([rows, cls.dup_rows]))
        cls.all_rows = rows
        cls.table = T.standin(ctx, rows, dim=48)
        vectors = cls.table.by_text()
        records = B.baseline_records(frame, models, rows)
        cls.tmp = tempfile.TemporaryDirectory()
        tmp = Path(cls.tmp.name)
        adaptor = AvengersProAdaptor(config_path=str(THESIS / "config" / "llmrouterbench_performance.yaml"),
                                     random_seed=42, train_ratio=0.7)
        adaptor.loader.load_all_records = lambda: records
        with contextlib.redirect_stdout(io.StringIO()):
            files = adaptor.convert(output_dir=str(tmp / "orig"))
        cls.files = files
        train_records, test_records = adaptor.loader.split_by_dataset_then_prompt(records, 0.7, 42)
        key_row = {(frame.dataset_id.iat[r], int(frame.record_index.iat[r])): int(r) for r in rows}
        cls.train_rows = np.unique([key_row[(r.dataset_id, r.record_index)] for r in train_records])
        cls.test_rows = np.unique([key_row[(r.dataset_id, r.record_index)] for r in test_records])

        config = SimpleClusterConfig(train_data_path=files["train"], test_data_path=files["test"],
                                     baseline_scores_path=files["baseline_scores"], seed=42,
                                     n_clusters=cls.PARAMS["n_clusters"], max_router=1, top_k=1, beta=9.0,
                                     max_workers=8, cluster_batch_size=1000, embedding_model=B.EMBEDDING_MODEL_NAME,
                                     embedding_base_url="http://127.0.0.1:9/v1", embedding_api_key="unused")
        A.fill_cache(vectors)
        with contextlib.redirect_stdout(io.StringIO()):
            original = SimpleClusterRouter(config)
            cls.original_results = original.run_routing()
        cls.original = original
        cls.wrapped = A.replicate(frame, models, cls.train_rows, cls.test_rows, 42, vectors, tmp / "wrap", cls.PARAMS)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_same_files(self):
        for name, key in (("train.jsonl", "train"), ("test.jsonl", "test"), ("baseline_scores.json", "baseline_scores")):
            self.assertEqual(file_sha256(self.files[key]), self.wrapped["file_sha256"][name], name)

    def test_same_clusters(self):
        self.assertEqual(array_sha256(np.asarray(self.original.cluster_centers)), self.wrapped["cluster"]["centers_sha256"])

    def test_same_metrics(self):
        pl, res = self.wrapped["prompt_level"], self.original_results
        self.assertEqual(pl["dataset_avg"], res["accuracy"] / 100)
        self.assertEqual(pl["sample_avg"], res["all_sample_avg"] / 100)
        self.assertEqual(pl["selected_counts"], dict(res["model_selection_stats"]))

    def test_record_choices(self):
        """Each test record gets its merged prompt's routed model (from the original's routing details)."""
        frame, models = self.ctx.frame, self.ctx.models
        by_item = {(d["dataset"], int(d["index"])): d["selected_models"][0]
                   for d in self.original_results["routing_details"]}
        groups = B.prompt_groups(frame, self.test_rows)
        choices = self.wrapped["choices"]
        position = {int(r): k for k, r in enumerate(self.test_rows)}
        for rows in groups.values():
            first = int(frame.record_index.iat[rows[0]])
            model = by_item[(frame.dataset_id.iat[rows[0]], first)]
            for row in rows:
                self.assertEqual(models[choices[position[row]]], model)

    def test_repeated_prompt_is_one_item(self):
        groups = B.prompt_groups(self.ctx.frame, self.all_rows)
        pl = self.wrapped["prompt_level"]
        self.assertEqual(pl["n_items"] + pl["n_train_items"], len(groups))
        self.assertLess(len(groups), len(self.all_rows))
        self.assertGreaterEqual(len(self.dup_rows), 2)

    def test_cache_complete(self):
        self.assertEqual(len(self.original_results["routing_details"]), self.wrapped["prompt_level"]["n_items"])


if __name__ == "__main__":
    unittest.main()
