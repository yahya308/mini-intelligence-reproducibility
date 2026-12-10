"""The fair arm and the controls never touch test outcomes during selection: every selection (Avengers grid,
EmbedLLM grid, gte-kNN k, GraphRouter checkpoint) is identical when the test rows' outcomes are scrambled. Also the
selection rules and the masked frames (CPU, the small subset of run_e08's smoke test)."""

import tempfile
import unittest

import numpy as np

import e08_testkit as T


class SelectionIgnoresTestTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ctx = T.context()
        cls.parts = T.small_parts(cls.ctx)
        cls.table = T.standin(cls.ctx, T.all_rows(cls.parts))
        cls.scrambled = T.scrambled_test_frame(cls.ctx, cls.parts)
        cls.tmp = tempfile.TemporaryDirectory()

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def envs(self, name):
        import run_e08

        settings = run_e08.smoke_settings()
        settings["embedllm_epochs"] = 2
        settings["graphrouter_epochs"] = 6
        clean = T.make_env(self.ctx, self.parts, self.table, f"{self.tmp.name}/{name}_clean", settings)
        dirty = T.make_env(self.ctx, self.parts, self.table, f"{self.tmp.name}/{name}_dirty", settings,
                           frame=self.scrambled)
        self.assertFalse(np.array_equal(clean.matrix[self.parts["42"]["test"]], dirty.matrix[self.parts["42"]["test"]]))
        return clean, dirty

    def test_avengers_grid(self):
        import run_e08

        clean, dirty = self.envs("av")
        a, b = run_e08.select_avengers(clean), run_e08.select_avengers(dirty)
        self.assertEqual(a["scores"], b["scores"])
        self.assertEqual(a["chosen"], b["chosen"])

    def test_embedllm_grid(self):
        import run_e08

        clean, dirty = self.envs("mf")
        a, b = run_e08.select_embedllm(clean), run_e08.select_embedllm(dirty)
        self.assertEqual(a["scores"], b["scores"])
        self.assertEqual(a["chosen"], b["chosen"])
        self.assertEqual({k: v["best_state_sha256"] for k, v in a["runs"].items()},
                         {k: v["best_state_sha256"] for k, v in b["runs"].items()})

    def test_knn_k(self):
        import run_e08

        clean, dirty = self.envs("knn")
        clean.parts = dirty.parts = {"42": self.parts["42"]}
        run_e08.stage_controls(clean)
        run_e08.stage_controls(dirty)
        from e08_common import read_json

        a = read_json(clean.paths.selection("ctrl_gte_knn"))
        b = read_json(dirty.paths.selection("ctrl_gte_knn"))
        self.assertEqual(a["scores"], b["scores"])
        self.assertEqual(a["chosen"], b["chosen"])

    def test_graphrouter_checkpoint(self):
        import run_e08

        clean, dirty = self.envs("gr")
        for env in (clean, dirty):
            run_e08.fair_graphrouter(env, "42", "task")
        out = []
        for env in (clean, dirty):
            with np.load(env.paths.run_outputs("fair_graphrouter", "42")) as data:
                out.append({k: data[k] for k in data.files})
        np.testing.assert_array_equal(out[0]["history"], out[1]["history"])  # validation metrics per epoch
        np.testing.assert_array_equal(out[0]["choice"], out[1]["choice"])  # test picks of the selected state
        from e08_common import read_json

        ra = read_json(clean.paths.run_record("fair_graphrouter", "42"))
        rb = read_json(dirty.paths.run_record("fair_graphrouter", "42"))
        self.assertEqual(ra["selection"], rb["selection"])
        self.assertEqual(ra["best_state_sha256"], rb["best_state_sha256"])


class RulesTest(unittest.TestCase):
    def test_tie_rules(self):
        import avengers_wrap as A
        import controls as K

        self.assertEqual(A.select_rule({(16, 3): 0.7, (32, 1): 0.7, (16, 1): 0.7, (64, 1): 0.6}), (16, 1))
        self.assertEqual(A.select_rule({(16, 1): 0.6, (128, 3): 0.7}), (128, 3))
        self.assertEqual(K.select_k({8: 0.5, 16: 0.6, 32: 0.6, 64: 0.1}), 16)

    def test_masked_frame(self):
        ctx = T.context()
        parts = T.small_parts(ctx)
        env = T.make_env(ctx, parts, T.standin(ctx, T.all_rows(parts), dim=8))
        part = parts["42"]
        allowed = np.concatenate([part["fit"], part["valid"]])
        masked = env.masked(allowed, hide_prompts=True)
        self.assertTrue(np.isnan(masked.loc[masked.index[part["test"]], ctx.models].to_numpy()).all())
        self.assertTrue((masked.prompt.iloc[part["test"]] == "").all())
        np.testing.assert_array_equal(masked.loc[masked.index[allowed], ctx.models].to_numpy(),
                                      ctx.frame.loc[ctx.frame.index[allowed], ctx.models].to_numpy())
        self.assertTrue((env.masked(allowed).prompt.iloc[part["test"]] == ctx.frame.prompt.iloc[part["test"]]).all())


if __name__ == "__main__":
    unittest.main()
