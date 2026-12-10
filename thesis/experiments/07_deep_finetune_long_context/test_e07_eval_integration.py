"""End-to-end check of the evaluation stage before any real run: E06's saved probabilities are fed through E07's
scoring as stand-in arms (F423 := E06-A, the other three := E06-B) over all seven runs. The result must reproduce
E06's published numbers, report F423 as identical to E06-A and give C4 = 0. Also checks the 2x2 consistency guard."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

import pipeline
from pipeline import E06, SPLIT_ORDER, Paths, check_consistency, file_sha256, read_json, save_npz, write_json


def bench_available():
    try:
        import data  # noqa: F401
        from shared.benchmark import load_config

        return Path(load_config()["results_dir"]).exists()
    except Exception:  # noqa: BLE001
        return False


def fake_arm(paths, arm, source_arm, e06, training, models):
    rows = {label: e06["split_id"] == label for label in SPLIT_ORDER}
    target = paths.artifacts / f"probs_{arm}.npz"
    save_npz(target, probabilities=e06[source_arm], model_names=e06["model_names"], split_id=e06["split_id"],
             dataset_id=e06["dataset_id"], split=e06["split"], record_index=e06["record_index"])
    run_hashes = {}
    for label in SPLIT_ORDER:
        saved, split = training["per_split"][label]["arms"][source_arm], training["per_split"][label]
        record = dict(arm=arm, split_id=label, run_hash=f"{arm}-{label}", threshold=saved["threshold"],
                      best_epoch=saved["best_epoch"], min_val_bce=saved["min_val_bce"], amp="bf16", gpu="test",
                      best_model_index=models.index(split["fit_best_model"]), n_test=int(rows[label].sum()))
        write_json(paths.run_record(arm, label), record)
        run_hashes[label] = record["run_hash"]
    write_json(paths.results / f"probs_{arm}.json",
               dict(arm=arm, view=pipeline.ARM_VIEW[arm], splits=list(SPLIT_ORDER), run_hashes=run_hashes,
                    sha256=file_sha256(target), deep_variant=None if arm.startswith("F") else "lora", amp="bf16",
                    gpu="test"))


@unittest.skipUnless(bench_available(), "needs the local LLMRouterBench result files (data/)")
class EvaluationIntegrationTest(unittest.TestCase):
    def test_e06_outputs_through_e07_scoring_reproduce_e06(self):
        from datasource import load_context
        from scoring import evaluate, report, write_outputs
        from views import load_tokenizer, tokenize

        ctx = load_context("bench")
        content_len = np.asarray([len(x) for x in tokenize(ctx.prompts, load_tokenizer())])
        training = read_json(E06 / "results/training_info.json")
        published = read_json(E06 / "results/summary.json")["official_means"]
        with np.load(E06 / "artifacts/e06_probabilities.npz") as arrays:
            e06 = {k: arrays[k] for k in arrays.files}
        with tempfile.TemporaryDirectory() as tmp:
            paths = Paths(Path(tmp))
            for arm, source in (("F423", "A"), ("Ffull", "B"), ("D423", "B"), ("Dfull", "B")):
                fake_arm(paths, arm, source, e06, training, ctx.models)
            summary, scores, routes = evaluate(ctx, paths, content_len, log=lambda *_: None)
            write_outputs(paths, summary, scores, routes, {})
            text = report(summary)
        means = summary["official_means"]
        for ours, theirs in (("F423_raw", "A_raw"), ("Dfull_raw", "B_raw"), ("F423_gate", "A_gate"),
                             ("best_outer", "best_outer"), ("knn_prefix", "knn_prefix"), ("e05_hybrid", "e05_hybrid")):
            for metric in ("sample_avg", "dataset_avg"):
                self.assertAlmostEqual(means[ours][f"{metric}_mean"], published[theirs][metric], places=12)
        self.assertTrue(summary["f423_vs_e06_A"]["identical_to_e06_A"])
        self.assertEqual(summary["f423_vs_e06_A"]["rows"], 19474)
        c4 = summary["official_pairs"]["C4_raw"]["sample"]
        self.assertEqual((c4["mean_diff"], c4["ci_pos"], c4["ci_neg"]), (0.0, [], []))
        e06_split = read_json(E06 / "results/summary.json")["per_split"]["42"]["paired"]["A_raw-best_outer"]
        ours = summary["per_split"]["42"]["paired"]["F423_raw-best_outer"]
        np.testing.assert_allclose(ours["sample_ci95"], e06_split["sample_ci95"], rtol=0, atol=1e-15)
        lcb = summary["per_split"]["livecodebench"]["metrics"]
        self.assertAlmostEqual(lcb["F423_raw"]["sample_avg"], 0.3858, places=4)
        self.assertEqual(summary["per_split"]["arcc"]["n_input_differs"], 0)
        self.assertEqual(len(routes), 19474)
        self.assertIn("C1_raw", text)


class ConsistencyGuardTests(unittest.TestCase):
    def test_refuses_to_mix_gpu_precision_or_variant(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = Paths(Path(tmp))
            write_json(paths.run_record("F423", "42"), dict(gpu="RTX 4070", amp="bf16", deep_variant=None))
            write_json(paths.results / "lr_selection.json", dict(gpu="RTX 4070", amp="bf16", deep_variant="lora"))
            check_consistency(paths, "RTX 4070", "bf16", "lora")
            with self.assertRaises(RuntimeError):
                check_consistency(paths, "A100", "bf16", "lora")
            with self.assertRaises(RuntimeError):
                check_consistency(paths, "RTX 4070", "fp16")
            with self.assertRaises(RuntimeError):
                check_consistency(paths, "RTX 4070", "bf16", "full")


if __name__ == "__main__":
    unittest.main()
