"""Input views (protocol test 5): the 423 view is E06's, the full view is the untruncated tokenization, the >4094
guard keeps 2047 + 2047 tokens. The integration test re-tokenizes every record and compares with E06's recorded
token hash, and checks the full view of the longest real prompts."""

import os
import unittest

import numpy as np

import pipeline  # noqa: F401
from views import (FULL_CONTENT_LIMIT, build_inputs, e06_headtail_hash, e06_recorded_headtail_hash, input_differs,
                   query_views, view_423, view_full)


class SyntheticViewTests(unittest.TestCase):
    def test_423_view_is_e05_query_views(self):
        rng = np.random.default_rng(0)
        for length in (0, 1, 100, 423, 424, 425, 1000, 2600):
            ids = rng.integers(0, 50000, size=length).tolist()
            self.assertEqual(view_423(ids), tuple(query_views(ids)[1]))
            expected = ids if length <= 423 else ids[:211] + ids[-212:]
            self.assertEqual(view_423(ids), tuple(expected))
            self.assertEqual(len(view_423(ids)), min(length, 423))

    def test_full_view_and_guard(self):
        ids = list(range(FULL_CONTENT_LIMIT))
        self.assertEqual(view_full(ids), tuple(ids))
        long = list(range(5000))
        guarded = view_full(long)
        self.assertEqual(len(guarded), 4094)
        self.assertEqual(guarded, tuple(long[:2047] + long[-2047:]))
        built = build_inputs([tuple(range(10)), tuple(long)], "full", 1, 2)
        self.assertEqual(built["guard_count"], 1)
        self.assertEqual(built["inputs"][0].tolist(), [1, *range(10), 2])
        self.assertEqual(built["lengths"].tolist(), [12, 4096])
        self.assertEqual(build_inputs([tuple(long)], "423", 1, 2)["lengths"].tolist(), [425])

    def test_input_differs_is_more_than_423_content_tokens(self):
        np.testing.assert_array_equal(input_differs([0, 423, 424, 2600]), [False, False, True, True])


def real_contents():
    source = os.environ.get("E07_INPUTS", "bench")
    try:
        from datasource import read_export
        from views import load_tokenizer, tokenize

        if source == "bench":
            from data import load_prompts  # E06 extract.py's own frame

            prompts = load_prompts().prompt.tolist()
        else:
            prompts = read_export(source)[0].prompt.tolist()
        tokenizer = load_tokenizer()
        return tokenize(prompts, tokenizer), tokenizer, prompts
    except Exception as error:  # noqa: BLE001
        raise unittest.SkipTest(f"bench data or export file not available: {error}")


class RealTokenTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.contents, cls.tokenizer, cls.prompts = real_contents()

    def test_423_view_matches_e06_token_ids_for_every_record(self):
        self.assertEqual(len(self.contents), 12653)
        self.assertGreater(sum(len(c) > 423 for c in self.contents), 4000)  # long prompts included
        self.assertEqual(e06_headtail_hash(self.contents), e06_recorded_headtail_hash())

    def test_full_view_is_the_untruncated_tokenization(self):
        lengths = np.asarray([len(c) for c in self.contents])
        self.assertEqual(int(lengths.max()), 2600)
        self.assertEqual(int((lengths > FULL_CONTENT_LIMIT).sum()), 0)
        built = build_inputs(self.contents, "full", self.tokenizer.cls_token_id, self.tokenizer.sep_token_id)
        self.assertEqual(built["guard_count"], 0)
        for row in np.argsort(-lengths)[:25]:
            self.assertEqual(built["views"][row], tuple(self.contents[row]))
            self.assertEqual(built["inputs"][row].tolist(),
                             [self.tokenizer.cls_token_id, *self.contents[row], self.tokenizer.sep_token_id])
        # Same ids as tokenizing the whole prompt once more, one at a time (no truncation anywhere).
        for row in [int(r) for r in np.argsort(-lengths)[:5]]:
            again = self.tokenizer(self.prompts[row].replace(self.tokenizer.mask_token, " "),
                                   add_special_tokens=False, truncation=False)["input_ids"]
            self.assertEqual(tuple(again), built["views"][row])


if __name__ == "__main__":
    unittest.main()
