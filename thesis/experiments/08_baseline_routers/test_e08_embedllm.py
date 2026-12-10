"""EmbedLLM through mf.py: the adaptor's files (merged prompts, last record wins, question tensor through the
cache-only generator), the evaluation tracker against mf.py's own best, the prompt-level recomputation, the
fresh-process seeding (two runs are identical on CPU) and the noise-free inference path."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import e08_testkit as T
import embedllm_wrap as M


class EmbedLLMTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ctx = cls.ctx = T.context()
        parts = T.small_parts(ctx)
        frame = ctx.frame
        finqa = frame[(frame.dataset_id == "finqa") & frame.prompt.duplicated(keep=False)]
        dup_prompt = sorted(finqa.prompt.unique())[0]
        cls.dup_rows = np.flatnonzero((frame.dataset_id == "finqa").to_numpy() & (frame.prompt == dup_prompt).to_numpy())
        cls.train = np.unique(np.concatenate([parts["42"]["train"], cls.dup_rows]))
        cls.test = parts["42"]["test"]
        cls.all_rows = np.unique(np.concatenate([cls.train, cls.test]))
        cls.table = T.standin(ctx, cls.all_rows)
        cls.tmp = tempfile.TemporaryDirectory()
        cls.files = M.write_replication_inputs(frame, ctx.models, cls.all_rows, cls.train, cls.test,
                                               cls.table.by_text(), Path(cls.tmp.name) / "inputs")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def run_once(self, name, epochs=3):
        f = self.files["files"]
        return M.run_mf(f["train_ours.csv"], f["test_ours.csv"], self.files["question_embeddings"], 1024, 1e-3,
                        Path(self.tmp.name) / name, "cpu", num_epochs=epochs, batch_size=512)

    def test_adaptor_files(self):
        frame, models = self.ctx.frame, self.ctx.models
        train = pd.read_csv(self.files["files"]["train_ours.csv"])
        prompts = self.files["all_prompts"]
        self.assertEqual(prompts, sorted(set(frame.prompt.iloc[self.all_rows])))
        self.assertEqual(len(train), 20 * frame.prompt.iloc[self.train].nunique())
        dup_id = self.files["prompt_to_id"][frame.prompt.iat[self.dup_rows[0]]]
        last = self.dup_rows[np.argmax(frame.record_index.to_numpy()[self.dup_rows])]
        got = train[train.prompt_id == dup_id].sort_values("model_id")["label"].to_numpy()
        np.testing.assert_array_equal(got, frame[models].to_numpy(dtype=float)[last])
        qe = self.files["question_embeddings"].numpy()
        np.testing.assert_array_equal(qe, self.table.for_texts(prompts))

    def test_tracker_and_recomputation(self):
        model, tracker, info = self.run_once("a")
        self.assertEqual(info["code_best"]["epoch"], tracker.best_epoch)
        self.assertEqual(info["code_best"]["dataset_avg"], tracker.best)
        sel = tracker.best_sel
        metrics = M.prompt_level_metrics(self.ctx.frame, self.ctx.models, self.test, sel["prompt_ids"], sel["picks"],
                                         self.files["all_prompts"])
        self.assertAlmostEqual(metrics["dataset_avg"], tracker.best, places=12)
        self.assertEqual(len(tracker.history), 3)
        self.assertIsNotNone(tracker.post_final)
        picks = M.noise_free_picks(model, sel["prompt_ids"], 20, "cpu")
        self.assertEqual(picks.shape, sel["picks"].shape)
        self.assertEqual(info["trainable_parameters"], 20 * 1024 + 3584 * 1024 + 1024 + 1024 * 2 + 2)

    def test_fresh_process_seeding(self):
        _, t1, i1 = self.run_once("b")
        _, t2, i2 = self.run_once("c")
        self.assertEqual(t1.history, t2.history)
        a, b = torch.load(i1["best_path"]), torch.load(i2["best_path"])
        for key in a:
            self.assertTrue(torch.equal(a[key], b[key]), key)

    def test_evaluator_restored(self):
        mf, _ = M.load_mf()
        official = mf.evaluator_router
        self.assertFalse(getattr(official, "e08_fast", False))
        self.run_once("d", epochs=1)
        self.assertIs(mf.evaluator_router, official)

    def test_run_mf_equals_mf_py_as_a_script(self):
        """Audit S6: mf.py run as a script (runpy, __main__, a fresh process on CPU, single-threaded) and E08's
        in-process run_mf (official and fast path) give bit-identical best and final states and the same best."""
        import json
        import os
        import subprocess
        import sys

        f = self.files["files"]
        work = Path(self.tmp.name) / "script"
        work.mkdir()
        torch.save(self.files["question_embeddings"], work / "qe.pth")
        stub = work / "stub"
        stub.mkdir()
        (stub / "wandb.py").write_text(
            "import json, os, types\nrun = types.SimpleNamespace(summary={})\n"
            "def init(*a, **k): return run\ndef login(*a, **k): return True\ndef log(*a, **k): pass\n"
            "def finish(*a, **k):\n    json.dump({k: float(v) for k, v in run.summary.items()},"
            " open(os.environ['E08_WANDB_OUT'], 'w'))\n", encoding="utf-8")
        argv = [str(M.MF_PATH), "--embedding-dim", "1024", "--batch-size", "512", "--num-epochs", "2",
                "--learning-rate", "1e-3", "--train-data-path", str(f["train_ours.csv"]),
                "--test-data-path", str(f["test_ours.csv"]), "--question-embedding-path", str(work / "qe.pth"),
                "--embedding-save-path", str(work / "P.pth"), "--model-save-path", str(work / "saved_model.pth"),
                "--eval-mode", "router", "--model-num", "20"]
        code = "import runpy, sys; sys.argv = %r; runpy.run_path(%r, run_name='__main__')" % (argv, argv[0])
        env = dict(os.environ, PYTHONPATH=str(stub), CUDA_VISIBLE_DEVICES="-1", OMP_NUM_THREADS="1",
                   MKL_NUM_THREADS="1", E08_WANDB_OUT=str(work / "summary.json"), PYTHONDONTWRITEBYTECODE="1")
        done = subprocess.run([sys.executable, "-X", "utf8", "-B", "-c", code], cwd=work, env=env,
                              capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr[-2000:])
        summary = json.loads((work / "summary.json").read_text())
        script_best = torch.load(work / "saved_model_best.pth")
        script_final = torch.load(work / "saved_model.pth")
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            for fast in (False, True):
                _, tracker, info = M.run_mf(f["train_ours.csv"], f["test_ours.csv"], self.files["question_embeddings"],
                                            1024, 1e-3, Path(self.tmp.name) / f"inproc_{fast}", "cpu", num_epochs=2,
                                            batch_size=512, fast=fast)
                best, final = torch.load(info["best_path"]), torch.load(info["final_path"])
                for key in script_best:
                    self.assertTrue(torch.equal(script_best[key], best[key]), (fast, "best", key))
                    self.assertTrue(torch.equal(script_final[key], final[key]), (fast, "final", key))
                self.assertEqual(summary["best/epoch"], tracker.best_epoch)
                self.assertEqual(summary["best/dataset_avg_accuracy"], tracker.best)
        finally:
            torch.set_num_threads(threads)


if __name__ == "__main__":
    unittest.main()
