"""Değişiklik 1, the Modal side without Modal: the source archive (commit blobs only, verified file by file, small),
the private-input checks, the job plan and its cuts, the cost estimate, the budget guard, the GPU choice, and the
remote worker run in-process on the small subset (CPU, stand-in embeddings), including skip-by-hash."""

import json
import tempfile
import unittest
from pathlib import Path

import e08_cloud as cloud
from e08_common import REPO_ROOT

BENCH = {"L4": dict(graphrouter_s_per_epoch=0.40, graphrouter_setup_s=40, embedllm_s_per_epoch=3.0,
                    embedllm_s_per_epoch_packed=4.0, embedllm_setup_s=60),
         "L40S": dict(graphrouter_s_per_epoch=0.20, graphrouter_setup_s=30, embedllm_s_per_epoch=2.8,
                      embedllm_s_per_epoch_packed=3.6, embedllm_setup_s=50)}


class ArchiveTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.packed, cls.manifest = cloud.build_archive(REPO_ROOT, "HEAD")

    def test_contents_and_size(self):
        files = self.manifest["files"]
        for needed in ("thesis/experiments/08_baseline_routers/run_e08.py",
                       "thesis/experiments/08_baseline_routers/e08_remote.py",
                       "thesis/experiments/08_baseline_routers/graphrouter_descriptions.yaml",
                       "thesis/experiments/08_baseline_routers/results/costs_manifest.json",
                       "thesis/experiments/07_deep_finetune_long_context/pipeline.py",
                       "thesis/experiments/07_deep_finetune_long_context/results/inputs_manifest.json",
                       "thesis/experiments/06_model_success_prediction/train.py",
                       "thesis/experiments/06_model_success_prediction/results/training_info.json",
                       "thesis/experiments/05_difficulty_routing/bench_inputs.py", "thesis/shared/benchmark.py",
                       "thesis/config/llmrouterbench_performance.yaml",
                       "external/LLMRouterBench/baselines/EmbedLLM/algorithm/mf.py",
                       "external/LLMRouterBench/baselines/GraphRouter/model/graph_nn.py",
                       "external/LLMRouterBench/baselines/GraphRouter/configs/config.yaml",
                       "external/LLMRouterBench/baselines/adaptors/embedllm_adaptor.py",
                       "external/LLMRouterBench/generators/generator.py"):
            self.assertIn(needed, files)
        self.assertFalse(any("/artifacts/" in p or p.endswith((".npz", ".gz", ".pt", ".xz")) for p in files))
        self.assertLess(self.manifest["archive_bytes"], 2_000_000)
        self.assertEqual(self.manifest["submodule_commit"], "c77cb0506949d8f959e97967d2fefca0e8ff1b05")

    def test_extract_verify_and_tamper(self):
        with tempfile.TemporaryDirectory() as tmp:
            cloud.extract_archive(self.packed, tmp)
            self.assertEqual(cloud.verify_tree(tmp, self.manifest), [])
            target = Path(tmp) / "thesis/experiments/08_baseline_routers/run_e08.py"
            target.write_bytes(target.read_bytes() + b"\n# changed\n")
            self.assertEqual(cloud.verify_tree(tmp, self.manifest),
                             ["thesis/experiments/08_baseline_routers/run_e08.py"])

    def test_blobs_are_the_commits(self):
        oid = self.manifest["files"]["thesis/experiments/08_baseline_routers/e08_cloud.py"]
        expected = cloud.git(REPO_ROOT, "rev-parse", "HEAD:thesis/experiments/08_baseline_routers/e08_cloud.py")
        self.assertEqual(oid, expected.decode().strip())

    def test_private_inputs(self):
        items = cloud.private_inputs(REPO_ROOT)
        self.assertEqual([i["path"] for i in items], [cloud.INPUTS_REL, cloud.COSTS_REL, cloud.TIKTOKEN_REL])
        self.assertLess(sum(i["bytes"] for i in items) + self.manifest["archive_bytes"], 10_000_000)
        self.assertTrue(all(cloud.check_private_inputs(REPO_ROOT).values()))


class PlanTest(unittest.TestCase):
    def test_phase1(self):
        jobs = cloud.plan(1, "L4", "L40S")
        mf = [j for j in jobs if j["function"] == "run_embedllm" and j["specs"][0]["kind"] != "determinism"]
        gr = [j for j in jobs if j["function"] == "run_graphrouter" and j["specs"][0]["kind"] != "determinism"]
        det = [j for j in jobs if j["specs"][0]["kind"] == "determinism"]
        specs = [s for j in mf for s in j["specs"]]
        self.assertEqual(sorted(cloud.spec_id(s) for s in specs if s["kind"] == "rep_embedllm"),
                         sorted(f"rep_embedllm_{s}_1024" for s in cloud.OFFICIAL))
        self.assertEqual(len([s for s in specs if s["kind"] == "embedllm_grid"]), 4)
        self.assertTrue(all(len(j["specs"]) <= 2 for j in mf))
        self.assertEqual(len(mf), 5)
        self.assertEqual(len(gr), 10)
        self.assertTrue(all(len(j["specs"]) == 1 and j["gpu"] == "L40S" for j in gr))
        self.assertEqual(sorted((j["specs"][0]["router"], j["specs"][0]["epochs"]) for j in det),
                         [("embedllm", 300), ("graphrouter", 300)])
        all_ids = [cloud.spec_id(s) for j in jobs for s in j["specs"]]
        self.assertEqual(len(all_ids), len(set(all_ids)))
        self.assertFalse(any("const" in i or "3584" in i and "rep_" in i or "livecodebench" in i or "arcc" in i
                             or "repeat" in i for i in all_ids))  # Değişiklik 1 cuts

    def test_phase2(self):
        jobs = cloud.plan(2, "L4", "L40S")
        specs = [s for j in jobs for s in j["specs"]]
        self.assertEqual([s["label"] for s in specs], list(cloud.OFFICIAL))
        self.assertTrue(all(j["function"] == "run_embedllm" and len(j["specs"]) <= 2 for j in jobs))


class CostTest(unittest.TestCase):
    def test_estimate_and_guard(self):
        rows, total = cloud.estimate(cloud.plan(1, "L4", "L40S"), BENCH)
        self.assertGreater(total, 0)
        gr = [r for r in rows if r["specs"][0]["kind"] == "rep_graphrouter"][0]
        self.assertAlmostEqual(gr["hours"], cloud.RUN_MARGIN * (30 + 10000 * 0.20 + 180) / 3600, places=6)
        ok, info = cloud.guard(10.0, spent=1.0, cap=20.0)
        self.assertTrue(ok)
        ok, info = cloud.guard(17.5, spent=1.0, cap=20.0)  # 17.5 x 1.10 = 19.25 > 19 left
        self.assertFalse(ok)
        self.assertEqual(info["left"], 19.0)

    def test_choose_gpu(self):
        self.assertEqual(cloud.choose_gpu(BENCH, "embedllm", packed=True)[0], "L4")
        self.assertEqual(cloud.choose_gpu(BENCH, "graphrouter", packed=False)[0], "L4")
        fast = dict(BENCH, L40S=dict(BENCH["L40S"], graphrouter_s_per_epoch=0.1))
        self.assertEqual(cloud.choose_gpu(fast, "graphrouter", packed=False)[0], "L40S")

    def test_billing_parse(self):
        rows = [dict(description="e08-gte", cost="0.02"), dict(description="e07-laya", cost="5"),
                dict(Description="e08-runs", Cost=0.5)]
        self.assertAlmostEqual(cloud.billing_spent(rows), 0.52)


class RemoteWorkerTest(unittest.TestCase):
    """e08_remote.run_spec in-process: CPU, stand-in embeddings, the smoke subset and smoke settings."""

    @classmethod
    def setUpClass(cls):
        import e08_testkit as T
        import run_e08

        cls.ctx = T.context()
        cls.parts = T.small_parts(cls.ctx)
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name) / "out"
        cls.src = dict(commit="0" * 40, submodule_commit="c77cb0506949d8f959e97967d2fefca0e8ff1b05",
                       verified_files=1, archive_sha256="x", private_inputs={"ok": True})
        cls.settings = run_e08.smoke_settings()

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def run_spec(self, spec):
        import e08_remote

        return e08_remote.run_spec(dict(spec, device="cpu"), self.root, self.src, standin=True,
                                   settings=self.settings, parts=self.parts)

    def test_specs_end_to_end(self):
        from e08_common import read_json

        self.run_spec(dict(kind="rep_graphrouter", label="42"))
        self.run_spec(dict(kind="fair_graphrouter", label="42"))
        for d in (1024, 3584):
            for lr in (1e-4, 1e-3):
                self.run_spec(dict(kind="embedllm_grid", dim=d, lr=lr))
        self.run_spec(dict(kind="fair_embedllm", label="42"))
        self.run_spec(dict(kind="rep_embedllm", label="42", dim=1024))
        status = {p.stem for p in (self.root / "results" / "remote").glob("*.json")}
        expected = {"rep_graphrouter_42", "fair_graphrouter_42", "fair_embedllm_42", "rep_embedllm_42_1024",
                    *(f"embedllm_grid_{d}_{lr:.0e}" for d in (1024, 3584) for lr in (1e-4, 1e-3))}
        self.assertTrue(expected <= status, (expected - status, status))
        record = read_json(self.root / "results" / "runs" / "rep_graphrouter" / "42.json")
        self.assertEqual(record["git_commit"], "0" * 40)
        self.assertFalse(record["git_dirty"])
        sel = read_json(self.root / "results" / "selection" / "fair_embedllm.json")
        self.assertEqual(len(sel["runs"]), 4)
        before = (self.root / "results" / "runs" / "rep_graphrouter" / "42.json").stat().st_mtime_ns
        self.run_spec(dict(kind="rep_graphrouter", label="42"))  # same hash: skipped
        self.assertEqual(before, (self.root / "results" / "runs" / "rep_graphrouter" / "42.json").stat().st_mtime_ns)

    def test_fair_embedllm_refuses_missing_grid(self):
        import e08_remote

        with self.assertRaises(RuntimeError):
            e08_remote.run_spec(dict(kind="fair_embedllm", label="999", device="cpu"), Path(self.tmp.name) / "empty",
                                self.src, standin=True, settings=self.settings, parts=self.parts)

    def test_determinism_check(self):
        from e08_common import read_json

        self.run_spec(dict(kind="determinism", router="graphrouter", epochs=5))
        doc = read_json(self.root / "results" / "determinism_graphrouter.json")
        self.assertTrue(doc["all_identical"], doc)
        self.assertEqual(doc["epochs"], 5)


class ModalFilesTest(unittest.TestCase):
    def test_modal_files_import_only_stdlib_and_modal(self):
        import ast

        here = Path(__file__).resolve().parent
        allowed = {"hashlib", "io", "json", "lzma", "os", "shutil", "subprocess", "sys", "tarfile", "time",
                   "pathlib", "modal", "argparse", "datetime", "e08_cloud"}
        for name in ("modal_runs.py", "modal_launch.py", "modal_logs.py", "embed_modal.py", "embed_spawn.py"):
            tree = ast.parse((here / name).read_text(encoding="utf-8"))
            top = set()
            for node in tree.body:
                if isinstance(node, ast.Import):
                    top |= {a.name.split(".")[0] for a in node.names}
                elif isinstance(node, ast.ImportFrom):
                    top.add(node.module.split(".")[0])
            self.assertEqual(top - allowed, set(), name)

    def test_image_pins_are_the_local_versions(self):
        import ast

        here = Path(__file__).resolve().parent
        tree = ast.parse((here / "modal_runs.py").read_text(encoding="utf-8"))
        pins = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                    and getattr(n.targets[0], "id", None) == "PINS")
        freeze = {}
        for line in (here / "results" / "env_e08_pip_freeze.txt").read_text(encoding="utf-8").splitlines():
            if "==" in line:
                name, version = line.split("==", 1)
                freeze[name.lower().replace("_", "-")] = version
        for pin in pins:
            name, version = pin.split("==")
            self.assertEqual(freeze.get(name.lower().replace("_", "-")), version, pin)
        self.assertIn('"torch==2.14.0+cu130"', (here / "modal_runs.py").read_text(encoding="utf-8"))
        self.assertEqual(freeze["torch"], "2.14.0+cu130")

    def test_fetch_filter(self):
        import modal_launch

        self.assertTrue(modal_launch.wanted("results/runs/rep_graphrouter/42.json"))
        self.assertTrue(modal_launch.wanted(".cache/runs/rep_graphrouter/42.npz"))
        self.assertTrue(modal_launch.wanted("results/selection/fair_embedllm_grid/d1024_lr1e-04.json"))
        self.assertTrue(modal_launch.wanted("logs/rep_graphrouter_42.log"))
        self.assertFalse(modal_launch.wanted(".cache/work/fair_embedllm/grid/42_d1024_lr1e-04/saved_model_best.pth"))
        self.assertFalse(modal_launch.wanted(".cache/work/rep_embedllm_d1024/42/train_ours.csv"))
        self.assertFalse(modal_launch.wanted(".cache/embeddings/primary/embeddings.npy"))

    def test_volume_paths_relative_to_the_launch_root(self):
        # Modal lists volume paths without the leading slash; status printed "0 finished specs" before this fix
        import modal_launch

        rel = modal_launch.relative
        self.assertEqual(rel("out/real_136d2d8/results/remote/fair_embedllm_42.json", "real_136d2d8"),
                         "results/remote/fair_embedllm_42.json")
        self.assertEqual(rel("/out/real_136d2d8/logs/rep_graphrouter_42.log", "real_136d2d8"),
                         "logs/rep_graphrouter_42.log")
        self.assertEqual(rel("out/other/results/x.json", "real_136d2d8"), "out/other/results/x.json")
        self.assertTrue(modal_launch.wanted(rel("out/t/.cache/runs/rep_graphrouter/42.npz", "t")))
        # a log compressed on the volume replaces the raw one; the others are fetched as they are
        rels = ["logs/rep_graphrouter_42.log", "logs_xz/rep_graphrouter_42.log.xz", "logs/rep_embedllm_42_1024.log",
                "results/remote/rep_graphrouter_42.json", ".cache/work/x/saved_model_best.pth"]
        self.assertEqual(modal_launch.select(rels), ["logs_xz/rep_graphrouter_42.log.xz",
                                                     "logs/rep_embedllm_42_1024.log",
                                                     "results/remote/rep_graphrouter_42.json"])
        self.assertEqual(modal_launch.local_target("logs_xz/a.log.xz", "t"),
                         modal_launch.HERE / "logs" / "modal_t" / "a.log.xz")
        self.assertEqual(modal_launch.local_target("logs/a.log", "t"), modal_launch.HERE / "logs" / "modal_t" / "a.log")


class BenchScriptTest(unittest.TestCase):
    def test_bench_runs_on_cpu(self):
        import e08_bench
        import e08_testkit as T

        out = e08_bench.bench("single", device="cpu", gr_epochs=(2, 4), mf_epochs=(1, 2),
                              rows=T.small_parts()["42"])
        for key in ("graphrouter_s_per_epoch", "graphrouter_setup_s", "embedllm_s_per_epoch", "embedllm_setup_s"):
            self.assertIn(key, out)
        self.assertTrue(all(isinstance(out[k], float) for k in ("graphrouter_s_per_epoch", "embedllm_s_per_epoch")))


if __name__ == "__main__":
    unittest.main()
