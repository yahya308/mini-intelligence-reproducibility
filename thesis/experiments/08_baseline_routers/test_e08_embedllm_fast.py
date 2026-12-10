"""S1 (Değişiklik 1): the fast EmbedLLM path (embedllm_fast: exact evaluator + training loader) equals mf.py's
official path bit for bit on CUDA in deterministic mode.

Real seed-42 rows (the replication arm's adaptor files: 8,031 training and 3,450 test prompts, all 15 datasets),
stand-in embeddings. dim 1024 for 4 epochs and dim 3584 for 2 epochs, each run once officially (``fast=False``) and
once fast (``fast=True``) through E08's own ``run_mf``. After EVERY evaluator call (training-set and test-set calls,
including the two after the last epoch): Dataset-Avg, Sample-Avg, the per-prompt correctness dict, model counts,
category accuracies, all metrics, and the CPU and CUDA RNG states. At the end: the tracker (history, best epoch, best
and last picks, post-final), mf.py's own best metrics, and the saved best and final state dicts, bitwise.

GPU and slow (≈ 4–6 min on the RTX 4070): skipped without CUDA; takes the laptop GPU lock unless E08_TEST_NO_LOCK=1.
E08_FAST_TEST_SMALL=1 uses the small smoke subset instead (quick check). Run once on the Modal GPU type before the
real runs (modal_runs.py ``remote_tests``).
"""

import contextlib
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

import e08_common as C
import e08_testkit as T
import embedllm_wrap as M

CASES = ((1024, 4), (3584, 2))


def state_equal(a, b):
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required (the exactness claim is about the GPU path)")
class FastEvaluatorEquivalenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.stack = contextlib.ExitStack()
        if os.environ.get("E08_TEST_NO_LOCK") != "1":
            cls.stack.enter_context(C.heavy_lock("e08 test_e08_embedllm_fast", poll=30))
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.benchmark = False
        ctx = T.context()
        if os.environ.get("E08_FAST_TEST_SMALL") == "1":
            part = T.small_parts(ctx)["42"]
        else:
            part = ctx.parts["42"]
        train, test = np.asarray(part["train"]), np.asarray(part["test"])
        rows = np.sort(np.concatenate([train, test]))
        table = T.standin(ctx, rows)
        cls.tmp = tempfile.TemporaryDirectory()
        cls.files = M.write_replication_inputs(ctx.frame, ctx.models, rows, train, test, table.by_text(),
                                               Path(cls.tmp.name) / "inputs")
        cls.results = {}
        for dim, epochs in CASES:
            for fast in (False, True):
                cls.results[(dim, fast)] = cls.run_once(dim, epochs, fast)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()
        torch.use_deterministic_algorithms(False)
        cls.stack.close()

    @classmethod
    def run_once(cls, dim, epochs, fast):
        log = []
        original = M.EvalTracker.evaluate

        def recording(self, net, test_iter, devices, *args, **kwargs):
            out = original(self, net, test_iter, devices, *args, **kwargs)
            torch.cuda.synchronize()
            log.append(dict(tracked=test_iter is self.eval_loader, dataset=out[0], sample=out[1],
                            correctness=dict(out[2]), counts=list(out[3]), cats=dict(out[4]), metrics=dict(out[5]),
                            cpu_rng=torch.get_rng_state().clone(), cuda_rng=torch.cuda.get_rng_state().clone()))
            return out

        M.EvalTracker.evaluate = recording
        try:
            f = cls.files["files"]
            model, tracker, info = M.run_mf(f["train_ours.csv"], f["test_ours.csv"], cls.files["question_embeddings"],
                                            dim, 1e-4, Path(cls.tmp.name) / f"d{dim}_{'fast' if fast else 'official'}",
                                            "cuda", num_epochs=epochs, fast=fast)
        finally:
            M.EvalTracker.evaluate = original
        best = torch.load(info["best_path"], map_location="cpu")
        final = torch.load(info["final_path"], map_location="cpu")
        del model
        torch.cuda.empty_cache()
        return dict(log=log, tracker=tracker, info=info, best=best, final=final)

    def check_case(self, dim, epochs):
        a, b = self.results[(dim, False)], self.results[(dim, True)]
        self.assertEqual(a["info"]["evaluator"], "mf.py official")
        self.assertEqual(b["info"]["evaluator"], "embedllm_fast (exact)")
        self.assertEqual(len(a["log"]), 2 * epochs + 2)  # train + test per epoch, then the final test and train
        self.assertEqual(len(a["log"]), len(b["log"]))
        for i, (x, y) in enumerate(zip(a["log"], b["log"])):
            for key in ("tracked", "dataset", "sample", "correctness", "counts", "cats", "metrics"):
                self.assertEqual(x[key], y[key], f"dim {dim}, evaluator call {i + 1}: {key}")
            self.assertTrue(torch.equal(x["cpu_rng"], y["cpu_rng"]), f"dim {dim}, call {i + 1}: CPU RNG")
            self.assertTrue(torch.equal(x["cuda_rng"], y["cuda_rng"]), f"dim {dim}, call {i + 1}: CUDA RNG")
        ta, tb = a["tracker"], b["tracker"]
        self.assertEqual(ta.history, tb.history)
        self.assertEqual(ta.best_epoch, tb.best_epoch)
        for sel in ("best_sel", "last_sel"):
            for key in ("prompt_ids", "picks"):
                np.testing.assert_array_equal(getattr(ta, sel)[key], getattr(tb, sel)[key])
        self.assertEqual(ta.post_final["dataset_avg"], tb.post_final["dataset_avg"])
        np.testing.assert_array_equal(ta.post_final["sel"]["picks"], tb.post_final["sel"]["picks"])
        self.assertEqual(a["info"]["code_best"], b["info"]["code_best"])
        self.assertEqual(a["info"]["code_final_test"], b["info"]["code_final_test"])
        self.assertTrue(state_equal(a["best"], b["best"]), "best state dicts differ")
        self.assertTrue(state_equal(a["final"], b["final"]), "final state dicts differ")

    def test_d1024_four_epochs(self):
        self.check_case(1024, 4)

    def test_d3584_two_epochs(self):
        self.check_case(3584, 2)

    def test_official_evaluator_restored(self):
        mf, _ = M.load_mf()
        self.assertFalse(getattr(mf.evaluator_router, "e08_fast", False))
        self.assertEqual(M.EvalTracker.evaluate.__qualname__, "EvalTracker.evaluate")


if __name__ == "__main__":
    unittest.main()
