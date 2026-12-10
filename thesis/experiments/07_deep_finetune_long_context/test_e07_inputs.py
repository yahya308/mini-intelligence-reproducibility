"""The input file (export_inputs.py) reproduces E06's records, outcomes and all seven runs' row indices exactly, is
byte-for-byte reproducible, and matches the tracked manifest.

The file is never committed (it contains benchmark prompts). Tests use the file named by ``E07_INPUTS``, else the
local default ``inputs/e07_inputs.json.xz``; they skip when neither exists."""

import hashlib
import json
import lzma
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

import pipeline  # noqa: F401
from datasource import load_context, read_export
from export_inputs import DEFAULT_MANIFEST, DEFAULT_OUT
from pipeline import SPLIT_ORDER, read_json

PARTS = ("train", "test", "fit", "valid")


def provided_file():
    value = os.environ.get("E07_INPUTS")
    return Path(value) if value and value != "bench" else DEFAULT_OUT


def bench_available():
    try:
        import data  # noqa: F401  (E06; puts thesis/ on sys.path through E05 bench_inputs)
        from shared.benchmark import load_config

        return Path(load_config()["results_dir"]).exists()
    except Exception:  # noqa: BLE001
        return False


def json_sha256(path):
    with lzma.open(path, "rb") as stream:
        return hashlib.sha256(stream.read()).hexdigest()


NO_FILE = "input file not found: set E07_INPUTS or run export_inputs.py (the file is not in Git)"


class ExportFileTests(unittest.TestCase):
    def check_against_e06_loader(self, path):
        """Compare with E06's own loader and inner partition (needs the local bench files)."""
        from data import load_data  # E06
        from train import INITIAL_SEED, inner_partition  # E06

        frame, splits = load_data()
        ctx = load_context(str(path))  # also checks E06's recorded hashes
        self.assertTrue(ctx.frame.equals(frame))
        self.assertEqual(list(ctx.splits), list(splits))
        prompts = frame.prompt.to_numpy()
        for label in SPLIT_ORDER:
            train, test = splits[label]
            fit, valid = inner_partition(train, prompts, int(label) if label.isdigit() else INITIAL_SEED)
            for name, expected in zip(PARTS, (train, test, fit, valid)):
                np.testing.assert_array_equal(ctx.parts[label][name], expected, err_msg=f"{label} {name}")
        np.testing.assert_array_equal(ctx.labels, frame[ctx.models].to_numpy(dtype=np.float32))

    @unittest.skipUnless(bench_available(), "needs the local LLMRouterBench result files (data/)")
    def test_fresh_export_reproduces_e06_and_is_byte_reproducible(self):
        from export_inputs import export

        with tempfile.TemporaryDirectory() as tmp:
            infos = [export(Path(tmp) / f"inputs{k}.json.xz", Path(tmp) / f"manifest{k}.json", require_clean=False)
                     for k in (1, 2)]
            self.assertEqual(infos[0]["file_sha256"], infos[1]["file_sha256"])
            self.assertEqual(infos[0]["json_sha256"], infos[1]["json_sha256"])
            self.assertLess(infos[0]["file_bytes"], 10 * 2 ** 20)
            with lzma.open(Path(tmp) / "inputs1.json.xz", "rt", encoding="utf-8") as stream:
                doc = json.load(stream)
            self.assertNotIn("created_utc", doc)  # no timestamp or Git state inside the file
            self.assertNotIn("git", doc)
            self.check_against_e06_loader(Path(tmp) / "inputs1.json.xz")

    @unittest.skipUnless(provided_file().exists(), NO_FILE)
    def test_provided_file_matches_the_manifest_and_e06(self):
        manifest = read_json(DEFAULT_MANIFEST)
        path = provided_file()
        self.assertEqual(json_sha256(path), manifest["json_sha256"])  # reference hash (xz bytes may vary)
        ctx = load_context(str(path))  # raises unless keys, outcomes and indices are E06's
        self.assertEqual(ctx.source["json_sha256"], manifest["json_sha256"])
        self.assertEqual(len(ctx.frame), 12653)
        if bench_available() and not os.environ.get("E07_SKIP_BENCH"):
            self.check_against_e06_loader(path)

    @unittest.skipUnless(provided_file().exists(), NO_FILE)
    def test_reader_rejects_a_tampered_prompt(self):
        with lzma.open(provided_file(), "rt", encoding="utf-8") as stream:
            doc = json.load(stream)
        doc["rows"]["prompt"][0] += " "
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "bad.json.xz"
            with lzma.open(bad, "wt", encoding="utf-8") as stream:
                json.dump(doc, stream)
            with self.assertRaises(ValueError):
                read_export(bad)


if __name__ == "__main__":
    unittest.main()
