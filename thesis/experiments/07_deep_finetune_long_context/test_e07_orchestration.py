"""Audit fixes: hashed recipe (S1), stale lr selection (S2), log copies (S3), bf16 rule (S5), stage-0 reuse guard,
--gc-tokens consistency."""

import tempfile
import unittest
from pathlib import Path

import pipeline
from pipeline import Paths, check_consistency, native_bf16, write_json


class RecipeHashTests(unittest.TestCase):
    def test_recipe_is_hashed_and_run_is_orchestration_only(self):
        names = {p.name for p in pipeline.TRAIN_SOURCES}
        self.assertIn("recipe.py", names)
        self.assertNotIn("run.py", names)
        import inspect

        import run

        source = inspect.getsource(run)
        for rule in ("restore_pretrained", "build_router", "select_threshold", "np.exp(", "inner_partition",
                     "train_deep(", "fit_arm(", "DeepSettings("):
            self.assertNotIn(rule, source, f"run.py still contains model logic: {rule}")


class LrSelectionTests(unittest.TestCase):
    def selection(self, **changes):
        base = dict(deep_variant="full", amp="bf16", gpu="NVIDIA A100-SXM4-80GB", gc_tokens=2048, chosen_lr=2e-5,
                    chosen_train_hash="abc")
        base.update(changes)
        return base

    def test_accepts_a_matching_selection(self):
        from run import check_lr_selection

        self.assertEqual(check_lr_selection(self.selection(), "abc", "full", "bf16", "NVIDIA A100-SXM4-80GB", 2048),
                         2e-5)

    def test_refuses_a_stale_or_foreign_selection(self):
        from run import check_lr_selection

        args = ("full", "bf16", "NVIDIA A100-SXM4-80GB", 2048)
        with self.assertRaisesRegex(RuntimeError, "training hash"):
            check_lr_selection(self.selection(), "other", *args)
        for change in (dict(deep_variant="lora"), dict(amp="fp16"), dict(gpu="NVIDIA A100-SXM4-40GB"),
                       dict(gc_tokens=100000)):
            with self.assertRaises(RuntimeError):
                check_lr_selection(self.selection(**change), "abc", *args)


class LogCopyTests(unittest.TestCase):
    def test_tracked_logs_are_never_overwritten(self):
        from run import copy_logs, slug

        with tempfile.TemporaryDirectory() as tmp:
            source, target = Path(tmp) / "src", Path(tmp) / "logs" / "run_x"
            source.mkdir()
            (source / "frozen.log").write_text("new", encoding="utf-8")
            (source / "same.log").write_text("same", encoding="utf-8")
            copied, skipped = copy_logs(sorted(source.glob("*.log")), target, is_tracked=lambda p: False)
            self.assertEqual(sorted(p.name for p in copied), ["frozen.log", "same.log"])
            tracked = {target / "frozen.log", target / "same.log"}
            (source / "frozen.log").write_text("changed", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "tracked"):
                copy_logs([source / "frozen.log"], target, is_tracked=lambda p: p in tracked)
            self.assertEqual((target / "frozen.log").read_text(encoding="utf-8"), "new")
            copied, skipped = copy_logs([source / "same.log"], target, is_tracked=lambda p: p in tracked)
            self.assertEqual((copied, [p.name for p in skipped]), ([], ["same.log"]))
            self.assertFalse(list(target.glob(".*.tmp")))
        self.assertEqual(slug("NVIDIA A100-SXM4-80GB"), "nvidia-a100-sxm4-80gb")


class HardwareRuleTests(unittest.TestCase):
    def test_bf16_needs_compute_capability_8(self):
        self.assertFalse(native_bf16((7, 5), True))  # T4 reports emulated bf16
        self.assertTrue(native_bf16((8, 0), True))
        self.assertTrue(native_bf16((8, 9), True))
        self.assertFalse(native_bf16((9, 0), False))

    def test_gc_tokens_must_match_across_stages(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = Paths(Path(tmp))
            write_json(paths.results / "lr_selection.json", dict(gpu="G", amp="bf16", deep_variant="full",
                                                                 gc_tokens=2048))
            check_consistency(paths, "G", "bf16", "full", 2048)
            with self.assertRaisesRegex(RuntimeError, "gc-tokens"):
                check_consistency(paths, "G", "bf16", "full", 100000)

    def test_stage0_reuse_only_for_lora_pt_checkpoints(self):
        import recipe

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ckpt = root / "a.safetensors"
            ckpt.write_bytes(b"x")
            record = dict(train_hash="h", checkpoint=dict(path="a.safetensors", sha256=pipeline.file_sha256(ckpt)))
            selection = dict(chosen_train_hash="h")
            self.assertIsNone(recipe.reusable_stage0(selection, record, "h", "full", root))
            self.assertIsNone(recipe.reusable_stage0(selection, record, "h", "lora", root))  # not a .pt file
            pt = root / "a.pt"
            pt.write_bytes(b"y")
            record["checkpoint"] = dict(path="a.pt", sha256=pipeline.file_sha256(pt))
            self.assertIs(recipe.reusable_stage0(selection, record, "h", "lora", root), record)
            self.assertIsNone(recipe.reusable_stage0(selection, record, "other", "lora", root))


if __name__ == "__main__":
    unittest.main()
