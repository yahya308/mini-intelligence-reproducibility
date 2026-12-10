"""Scoring sanity: E07-A recomputed from E07's routes.csv.gz gives 70.78 / 72.40; Best Single equals E07's recorded
column; the bootstrap is E07's; the replication verdict, the wording rule and the Table 11 constants."""

import tempfile
import unittest

import numpy as np
import pandas as pd

import e08_testkit as T
import scoring_e08 as S
from e08_common import E07, OFFICIAL, Paths


class E07AScoresTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ctx = T.context()
        with tempfile.TemporaryDirectory() as tmp:
            cls.summary, cls.routes, _ = S.evaluate(cls.ctx, Paths(__import__("pathlib").Path(tmp)), log=lambda m: None)

    def test_e07a_official_means(self):
        means = self.summary["official_means"]["E07A"]
        self.assertEqual(round(100 * means["sample_avg_mean"], 2), 70.78)
        self.assertEqual(round(100 * means["dataset_avg_mean"], 2), 72.40)
        self.assertAlmostEqual(100 * means["dataset_avg_sd"], 1.06, delta=0.005)

    def test_best_single(self):
        means = self.summary["official_means"]["best_outer"]
        self.assertEqual(round(100 * means["sample_avg_mean"], 2), 66.72)
        self.assertEqual(round(100 * means["dataset_avg_mean"], 2), 68.01)
        saved = pd.read_csv(E07 / "artifacts" / "comparison_scores.csv.gz", dtype={"split_id": str})
        for label in OFFICIAL:
            ours = self.routes[self.routes.split_id == label].set_index(S.KEY)["best_outer_score"]
            theirs = saved[saved.split_id == label].set_index(S.KEY)["best_outer"].reindex(ours.index)
            np.testing.assert_array_equal(ours.to_numpy(), theirs.to_numpy().astype(int))

    def test_transfer_runs_present(self):
        self.assertEqual(self.summary["runs"], ["42", "999", "2024", "2025", "3407", "livecodebench", "arcc"])
        self.assertEqual(round(100 * self.summary["per_split"]["livecodebench"]["metrics"]["E07A"]["sample_avg"], 2),
                         27.87)

    def test_routes_have_no_prompt_text(self):
        self.assertNotIn("prompt", self.routes.columns)


class BootstrapTest(unittest.TestCase):
    def test_is_e07s(self):
        import scoring as e07_scoring

        self.assertIs(S.paired_ci, e07_scoring.paired_ci)
        self.assertIs(S.summarize_pairs, e07_scoring.summarize_pairs)
        from shared.metrics import BOOTSTRAP_SAMPLES, BOOTSTRAP_SEED

        self.assertEqual((BOOTSTRAP_SAMPLES, BOOTSTRAP_SEED, S.ROBUST_MIN_SPLITS), (2000, 0, 3))

    def test_ci_and_robustness(self):
        rng = np.random.default_rng(0)
        datasets = np.repeat(["a", "b"], 200)
        a = rng.integers(0, 2, 400).astype(float)
        values = {"x": np.minimum(a + (rng.random(400) < 0.3), 1), "y": a}
        res = S.paired_ci(values, datasets, {"x-y": ("x", "y")})["x-y"]
        self.assertGreater(res["dataset_ci95"][0], 0)
        per_split = {s: {"paired": {"x-y": res}} for s in ("1", "2", "3", "4", "5")}
        self.assertEqual(S.summarize_pairs(per_split, list(per_split))["x-y"]["dataset"]["robust"], "positive")


class RulesTest(unittest.TestCase):
    def test_verdict(self):
        self.assertEqual(S.verdict(0.99), "yeniden üretildi")
        self.assertEqual(S.verdict(-1.0), "yeniden üretildi")
        self.assertEqual(S.verdict(1.5), "kısmen")
        self.assertEqual(S.verdict(-2.0), "kısmen")
        self.assertEqual(S.verdict(2.01), "üretilemedi")

    def test_wording(self):
        row = lambda d: {"dataset": {"robust": d}, "sample": {"robust": "positive"}}  # noqa: E731
        self.assertIn("E07-A daha iyi", S.wording(row("positive")))
        self.assertIn("X daha iyi", S.wording(row("negative")))
        self.assertEqual(S.wording(row("no")), "aynı düzeyde / fark gösterilemedi")

    def test_table11(self):
        paper, columns = S.table11()
        self.assertEqual(paper["Avengers"][-1], 71.94)
        self.assertEqual(paper["EmbedLLM"][-1], 71.24)
        self.assertEqual(paper["GraphRouter"][-1], 70.29)
        self.assertEqual(len(columns), 15)
        for router in ("Avengers", "EmbedLLM", "GraphRouter"):
            self.assertAlmostEqual(np.mean(paper[router][:15]), paper[router][-1], delta=0.01)


class PromptToRecordTest(unittest.TestCase):
    def test_merged_prompt_maps_to_every_record(self):
        import embedllm_wrap as M

        ctx = T.context()
        frame, models = ctx.frame, ctx.models
        dup = frame[(frame.dataset_id == "finqa") & frame.prompt.duplicated(keep=False)]
        rows = np.sort(frame.index.get_indexer(dup.index))
        prompts = sorted(set(frame.prompt.iloc[rows]))
        picks = np.arange(len(prompts)) % 20
        choices = M.prompt_choices_to_records(frame, models, rows, np.arange(len(prompts)), picks, prompts,
                                              {i: m for i, m in enumerate(models)})
        for row, choice in zip(rows, choices):
            self.assertEqual(choice, picks[prompts.index(frame.prompt.iat[row])])
        metrics = M.prompt_level_metrics(frame, models, rows, np.arange(len(prompts)), picks, prompts)
        self.assertEqual(metrics["n_prompts"], len(prompts))
        self.assertLess(len(prompts), len(rows))


if __name__ == "__main__":
    unittest.main()
