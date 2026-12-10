"""Orchestration and provenance: run_e08 only orchestrates, preregistered descriptions, the GPU lock, the dirty-tree
and submodule guards, run skipping by hash, the stubs, and that importing the benchmark writes nothing into the
submodule."""

import ast
import subprocess
import tempfile
import threading
import time
import unittest
from pathlib import Path

import numpy as np
import yaml

import e08_common as C

HERE = Path(__file__).resolve().parent


class OrchestrationTest(unittest.TestCase):
    def test_run_e08_has_no_model_code(self):
        source = (HERE / "run_e08.py").read_text(encoding="utf-8")
        for forbidden in ("backward(", "optimizer", "KMeans(", "nn.Module", "TextMF(", "GeneralConv"):
            self.assertNotIn(forbidden, source, forbidden)

    def test_run_sources_exist_and_hash(self):
        hashes = C.source_hashes()
        self.assertEqual(len(hashes), len(C.RUN_SOURCES))
        self.assertTrue(all(len(h) == 64 for h in hashes.values()))
        for name in ("run_e08.py", "embedllm_fast.py", "bench_costs.py"):  # Degisiklik 1, audit S4
            self.assertIn(f"thesis/experiments/08_baseline_routers/{name}", hashes)

    def test_cuts_of_degisiklik_1(self):
        import e08_testkit as T
        import run_e08

        ctx = T.context()
        env = T.make_env(ctx, ctx.parts, T.standin(ctx, T.all_rows(ctx.parts), dim=8),
                         settings=run_e08.real_settings())
        env.args.no_repeat = False
        self.assertEqual(run_e08.rep_labels(env, "avengers")[-1], run_e08.REPEAT)
        for router in ("embedllm", "graphrouter"):
            self.assertNotIn(run_e08.REPEAT, run_e08.rep_labels(env, router))
            self.assertEqual(run_e08.fair_labels(env, router), list(C.OFFICIAL))
        self.assertEqual(run_e08.fair_labels(env, "avengers"), list(C.SPLIT_ORDER))
        self.assertEqual(env.settings["embedllm_dims"], (1024,))
        self.assertEqual(tuple(env.settings["embedllm_grid"]["dim"]), (1024, 3584))
        env.args.router = "graphrouter_const"
        with self.assertRaises(SystemExit):
            run_e08.stage_fair(env)

    def test_fair_and_controls_refuse_other_embeddings(self):
        import run_e08

        original = run_e08.begin_stage
        run_e08.begin_stage = lambda name, require_clean=True: dict(git=dict(commit="x", dirty=False))
        try:
            for stage in ("fair", "controls"):
                with self.assertRaises(SystemExit):
                    run_e08.main(["--stage", stage, "--router", "avengers", "--embeddings", "causal"])
        finally:
            run_e08.begin_stage = original

    def test_embed_modal_imports_only_stdlib_and_modal(self):
        tree = ast.parse((HERE / "embed_modal.py").read_text(encoding="utf-8"))
        names = set()
        for node in tree.body:
            if isinstance(node, ast.Import):
                names |= {a.name.split(".")[0] for a in node.names}
            elif isinstance(node, ast.ImportFrom):
                names.add(node.module.split(".")[0])
        self.assertEqual(names - {"hashlib", "io", "json", "os", "pathlib", "modal"}, set())


class DescriptionsTest(unittest.TestCase):
    def test_preregistered_descriptions(self):
        doc = yaml.safe_load((HERE / "graphrouter_descriptions.yaml").read_text(encoding="utf-8"))
        official = yaml.safe_load((C.BENCH / "baselines" / "GraphRouter" / "configs" / "adaptor_config.yaml")
                                  .read_text(encoding="utf-8"))["graphrouter"]["task_descriptions"]
        for task in ("aime", "gpqa", "livecodebench", "mmlupro"):
            self.assertEqual(doc["tasks"][task], official[task]["description"], task)
        self.assertEqual(len(doc["models"]), 20)
        self.assertEqual(list(doc["models"]), sorted(doc["models"]))
        self.assertEqual(len(doc["tasks"]), 16)
        for text in doc["models"].values():
            self.assertNotIn("%", text)
            for word in ("accuracy", "score", "benchmark result", "LLMRouterBench"):
                self.assertNotIn(word.lower(), text.lower())


class LockTest(unittest.TestCase):
    def test_exclusive_wait_and_release(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "gpu_heavy.lock"
            events = []
            with C.heavy_lock("first", path=path, poll=0.05, logger=lambda m: events.append("wait")):
                self.assertTrue(path.read_text(encoding="utf-8").startswith(C.LOCK_OWNER))

                def second():
                    with C.heavy_lock("second", path=path, poll=0.05, logger=lambda m: events.append("waited")):
                        events.append("second-in")

                thread = threading.Thread(target=second)
                thread.start()
                time.sleep(0.3)
                self.assertNotIn("second-in", events)
            thread.join(5)
            self.assertEqual(events, ["waited", "second-in"])
            self.assertFalse(path.exists())

    def test_stale_lock_of_a_dead_process_is_removed(self):
        import os
        import subprocess
        import sys

        proc = subprocess.Popen([sys.executable, "-c", "pass"])
        proc.wait()
        self.assertFalse(C.pid_alive(proc.pid))
        self.assertTrue(C.pid_alive(os.getpid()))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "gpu_heavy.lock"
            path.write_text(f"thesis-dashboard pid={proc.pid} since=x purpose=y\n", encoding="utf-8")
            events = []
            with C.heavy_lock("after power-off", path=path, poll=0.05, logger=events.append):
                self.assertIn(f"pid={os.getpid()}", path.read_text(encoding="utf-8"))
            self.assertTrue(any("stale" in e for e in events))

    def test_live_or_unreadable_lock_is_kept(self):
        import os

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "gpu_heavy.lock"
            for content in (f"someone pid={os.getppid()} since=x\n", "no pid in here\n"):
                path.write_text(content, encoding="utf-8")
                events = []
                threading.Timer(0.3, path.unlink).start()
                with C.heavy_lock("waits", path=path, poll=0.05, logger=events.append):
                    pass
                self.assertTrue(any("waiting" in e for e in events), content)
                self.assertFalse(any("stale" in e for e in events), content)

    def test_foreign_lock_is_not_removed(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "gpu_heavy.lock"
            with C.heavy_lock("mine", path=path, poll=0.05):
                path.write_text("thesis-dashboard pid=1 since=x purpose=y\n", encoding="utf-8")
            self.assertTrue(path.exists())


class GuardTest(unittest.TestCase):
    def test_dirty_tree_and_submodule_refused(self):
        original_start, original_sub = C.start_record, C.submodule_state
        try:
            C.start_record = lambda script: dict(git=dict(dirty=True, tracked_changes=[" M x"]))
            C.submodule_state = lambda: dict(commit=C.SUBMODULE_COMMIT, clean=True)
            with self.assertRaises(RuntimeError):
                C.begin_stage("fair")
            C.start_record = lambda script: dict(git=dict(dirty=False, tracked_changes=[]))
            C.submodule_state = lambda: dict(commit="0" * 40, clean=True)
            with self.assertRaises(RuntimeError):
                C.begin_stage("fair")
            C.submodule_state = lambda: dict(commit=C.SUBMODULE_COMMIT, clean=False)
            with self.assertRaises(RuntimeError):
                C.begin_stage("fair")
            C.submodule_state = lambda: dict(commit=C.SUBMODULE_COMMIT, clean=True)
            self.assertFalse(C.begin_stage("fair")["git"]["dirty"])
            self.assertIsNotNone(C.begin_stage("smoke", require_clean=False))
        finally:
            C.start_record, C.submodule_state = original_start, original_sub


class RunSkipTest(unittest.TestCase):
    def test_done_requires_same_hash_and_outputs(self):
        import e08_testkit as T

        ctx = T.context()
        parts = T.small_parts(ctx)
        env = T.make_env(ctx, parts, T.standin(ctx, T.all_rows(parts), dim=8))
        h = env.run_hash("m", "42", dict(a=1))
        self.assertNotEqual(h, env.run_hash("m", "42", dict(a=2)))
        self.assertFalse(env.done("m", "42", h))
        env.save("m", "42", dict(run_hash=h), test_rows=np.arange(3), choice=np.zeros(3, dtype=np.int64))
        self.assertTrue(env.done("m", "42", h))
        self.assertFalse(env.done("m", "42", "other"))
        env.paths.run_outputs("m", "42").write_bytes(b"changed")
        self.assertFalse(env.done("m", "42", h))


class BenchUntouchedTest(unittest.TestCase):
    def test_stubs_and_clean_submodule(self):
        import sys

        import bench_bridge as B
        import embedllm_wrap as M
        import graphrouter_wrap as G

        mf, stub = M.load_mf()
        self.assertTrue(getattr(sys.modules["wandb"], "__e08_stub__", False))
        G.load_graphrouter()
        self.assertTrue(getattr(sys.modules["data_processing.utils"], "__e08_stub__", False))
        self.assertTrue(sys.dont_write_bytecode)
        status = subprocess.run(["git", "-C", str(C.BENCH), "status", "--porcelain", "--untracked-files=all"],
                                capture_output=True, text=True).stdout
        self.assertEqual(status.strip(), "")
        self.assertEqual(C.submodule_state()["commit"], C.SUBMODULE_COMMIT)
        with self.assertRaises(KeyError):
            B.CachedEmbeddingGenerator({}).generate_embedding("not cached")


if __name__ == "__main__":
    unittest.main()
