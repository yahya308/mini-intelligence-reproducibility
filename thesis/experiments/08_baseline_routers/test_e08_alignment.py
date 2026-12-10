"""Embedding row <-> record alignment, the text list and its file, embedding import checks, CSV round trip."""

import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import e08_testkit as T
import embeddings as E
from e08_common import EMBED_DIM, TEXTS, read_json


class TextListTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ctx = T.context()
        cls.descriptions = E.load_descriptions(models=cls.ctx.models, datasets=sorted(set(cls.ctx.frame.dataset_id)))
        cls.entries = E.build_texts(cls.ctx.frame, cls.ctx.models, cls.descriptions)

    def test_counts_and_kinds(self):
        kinds = [e["kind"] for e in self.entries]
        self.assertEqual(kinds.count("prompt"), self.ctx.frame.prompt.nunique())
        self.assertEqual(kinds.count("model_description"), 20)
        self.assertEqual(kinds.count("task_description"), 16)  # 15 datasets + ARC-Challenge
        self.assertEqual(kinds.count("constant_task"), 1)
        self.assertEqual(len({e["sha256"] for e in self.entries}), len(self.entries))

    def test_deterministic(self):
        again = E.build_texts(self.ctx.frame, self.ctx.models, self.descriptions)
        self.assertEqual(E.texts_digest(again), E.texts_digest(self.entries))

    def test_every_record_aligned_by_sha(self):
        table = E.EmbeddingTable(self.entries, np.arange(len(self.entries), dtype=np.float32)[:, None])
        matrix, rows = E.record_matrix(self.ctx.frame, table)
        self.assertEqual(len(rows), len(self.ctx.frame))
        for prompt, row in zip(self.ctx.frame.prompt, rows):
            self.assertEqual(self.entries[row]["text"], prompt)
            self.assertEqual(self.entries[row]["sha256"], E.sha256_text(prompt))
        np.testing.assert_array_equal(matrix[:, 0], rows.astype(np.float32))

    def test_repeated_prompts_share_one_row(self):
        frame = self.ctx.frame
        table = E.EmbeddingTable(self.entries, np.zeros((len(self.entries), 1), dtype=np.float32))
        _, rows = E.record_matrix(frame, table)
        dup = frame.prompt.duplicated(keep=False).to_numpy()
        self.assertGreater(dup.sum(), 0)
        for prompt in frame.prompt[dup].unique():
            self.assertEqual(len(set(rows[(frame.prompt == prompt).to_numpy()])), 1)

    def test_descriptions(self):
        table = E.EmbeddingTable(self.entries, np.arange(len(self.entries), dtype=np.float32)[:, None])
        for m, model in enumerate(self.ctx.models):
            self.assertEqual(self.entries[int(table.model_matrix(self.ctx.models)[m, 0])]["key"], model)
        for task in set(self.ctx.frame.dataset_id):
            self.assertEqual(self.entries[int(table.description("task_description", task)[0])]["key"], task)

    def test_file_round_trip_and_tamper(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "t.jsonl.xz"
            info = E.write_texts(path, self.entries)
            entries, json_sha = E.read_texts(path)
            self.assertEqual(json_sha, info["json_sha256"])
            self.assertEqual(E.check_texts_against(entries, self.ctx.frame, self.ctx.models, self.descriptions),
                             info["digest"])
            info2 = E.write_texts(Path(tmp) / "u.jsonl.xz", self.entries)
            self.assertEqual(info2["json_sha256"], info["json_sha256"])  # byte-stable serialization
            bad = [dict(e) for e in entries]
            bad[5]["text"] += " "
            with self.assertRaises(ValueError):
                E.check_texts_against(bad, self.ctx.frame, self.ctx.models, self.descriptions)

    def test_smoke_subset(self):
        subset = E.smoke_subset(self.entries)
        self.assertEqual(len(subset), 50)
        longest = sorted((e for e in self.entries if e["kind"] == "prompt"), key=lambda e: -len(e["text"]))[:10]
        self.assertTrue({e["i"] for e in longest} <= {e["i"] for e in subset})
        with tempfile.TemporaryDirectory() as tmp:
            E.write_texts(Path(tmp) / "s.jsonl.xz", subset, subset_of=E.texts_digest(self.entries))
            back, _ = E.read_texts(Path(tmp) / "s.jsonl.xz")
            self.assertEqual([e["i"] for e in back], [e["i"] for e in subset])

    def test_local_text_file_matches_manifest(self):
        manifest_path = Path(__file__).resolve().parent / "results" / "texts_manifest.json"
        if not TEXTS.exists() or not manifest_path.exists():
            self.skipTest("texts stage not run yet")
        entries, json_sha = E.read_texts(TEXTS)
        self.assertEqual(json_sha, read_json(manifest_path)["full"]["json_sha256"])
        E.check_texts_against(entries, self.ctx.frame, self.ctx.models, self.descriptions)


class ImportTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ctx = T.context()
        descriptions = E.load_descriptions(models=ctx.models, datasets=sorted(set(ctx.frame.dataset_id)))
        cls.entries = E.build_texts(ctx.frame, ctx.models, descriptions)[:300]
        cls.table = E.standin_table(cls.entries, dim=EMBED_DIM)

    def fake_output(self, tmp, matrix=None, **meta_overrides):
        folder = Path(tmp) / "primary"
        folder.mkdir()
        np.save(folder / "embeddings.npy", self.table.matrix if matrix is None else matrix)
        meta = dict(texts_digest=E.texts_digest(self.entries), texts_json_sha256="x", subset="all")
        meta.update(meta_overrides)
        (folder / "meta.json").write_text(json.dumps(meta))
        return folder

    def test_accepts_consistent_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            table, manifest = E.import_embeddings(self.fake_output(tmp), self.entries, "x")
            self.assertEqual(manifest["rows"], 300)
            np.testing.assert_array_equal(table.matrix, self.table.matrix)

    def test_rejects(self):
        cases = [dict(meta=dict(texts_digest="other")), dict(meta=dict(subset="smoke50")),
                 dict(matrix=self.table.matrix[:-1]), dict(matrix=self.table.matrix * 2),
                 dict(matrix=np.where(np.arange(EMBED_DIM) == 0, np.nan, self.table.matrix).astype(np.float32)),
                 dict(matrix=self.table.matrix.astype(np.float64))]
        for case in cases:
            with self.subTest(case=list(case)), tempfile.TemporaryDirectory() as tmp:
                folder = self.fake_output(tmp, case.get("matrix"), **case.get("meta", {}))
                with self.assertRaises(ValueError):
                    E.import_embeddings(folder, self.entries, "x")


class CsvRoundTripTest(unittest.TestCase):
    def test_every_prompt_survives_the_embedllm_question_csv(self):
        """The EmbedLLM adaptor writes question_order_ours.csv with csv.writer and embeds the prompts pandas reads
        back; the cache-only generator looks them up by exact text, so every prompt must survive the round trip."""
        ctx = T.context()
        prompts = sorted(set(ctx.frame.prompt))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "question_order_ours.csv"
            with open(path, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(["prompt_id", "prompt"])
                for i, p in enumerate(prompts):
                    writer.writerow([i, p])
            back = pd.read_csv(path)["prompt"].tolist()
        self.assertEqual(back, prompts)


if __name__ == "__main__":
    unittest.main()
