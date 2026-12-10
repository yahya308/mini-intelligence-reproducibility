"""E07 input views over Laya token ids (content tokens, no special tokens).

* ``423``: E06's view, E05 ``input_design.query_views`` unchanged: queries longer than 423 tokens keep the first
  211 and the last 212 tokens.
* ``full``: every content token. Guard: content longer than 4094 tokens keeps the first 2047 and the last 2047
  (the encoder input is then 4096 tokens with CLS/SEP). The longest bench query has 2,600 tokens, so the guard never
  fires on this data; the stages record the count and stop if it is not zero.

Tokenization is E06's: ``[MASK]`` is replaced by a space and no special tokens are added. The encoder input is
``[CLS] view [SEP]``.
"""

import hashlib
import sys

import numpy as np

from pipeline import E05, E06

if str(E05) not in sys.path:
    sys.path.append(str(E05))
from input_design import TOKEN_BUDGET, query_views  # noqa: E402  (E05)

FULL_CONTENT_LIMIT = 4094
GUARD_HEAD = 2047
GUARD_TAIL = 2047
TOKENIZE_CHUNK = 128  # E06 extract.py tokenized 128 prompts per call
VIEW_NAMES = ("423", "full")


def view_423(ids):
    return tuple(query_views(list(ids))[1])


def view_full(ids):
    ids = tuple(ids)
    if len(ids) <= FULL_CONTENT_LIMIT:
        return ids
    return ids[:GUARD_HEAD] + ids[-GUARD_TAIL:]


VIEWS = {"423": view_423, "full": view_full}


def full_guard_triggered(ids):
    return len(ids) > FULL_CONTENT_LIMIT


def input_differs(content_lengths):
    """Queries whose 423 view differs from the full view: more than 423 content tokens."""
    return np.asarray(content_lengths) > TOKEN_BUDGET


def load_tokenizer():
    """The tokenizer Laya loads (laya.agent._load_tokenizer uses AutoTokenizer on the snapshot's tokenizer folder)."""
    from transformers import AutoTokenizer

    from encoder import checkpoint_path  # E06

    return AutoTokenizer.from_pretrained(checkpoint_path() / "tokenizer", local_files_only=True)


def tokenize(prompts, tokenizer):
    """E06 extract.py tokenization: mask token -> space, no special tokens, 128 prompts per call."""
    prompts = list(prompts)
    out = []
    for start in range(0, len(prompts), TOKENIZE_CHUNK):
        text = [s.replace(tokenizer.mask_token, " ") for s in prompts[start:start + TOKENIZE_CHUNK]]
        out.extend(tuple(ids) for ids in tokenizer(text, add_special_tokens=False)["input_ids"])
    return out


def e06_headtail_hash(contents):
    """E06 features_info.json `headtail_ids_sha256`: length-prefixed little-endian int32 423 views, frame order."""
    digest = hashlib.sha256()
    for ids in contents:
        view = query_views(list(ids))[1]
        digest.update(np.asarray([len(view), *view], dtype="<i4").tobytes())
    return digest.hexdigest()


def view_hash(views):
    digest = hashlib.sha256()
    for view in views:
        digest.update(np.asarray([len(view), *view], dtype="<i4").tobytes())
    return digest.hexdigest()


def build_inputs(contents, view, cls_id, sep_id):
    """Encoder inputs for every row: int64 arrays ``[CLS] view [SEP]``, their lengths and the guard count."""
    make = VIEWS[view]
    views = [make(ids) for ids in contents]
    guard = sum(full_guard_triggered(ids) for ids in contents) if view == "full" else 0
    inputs = [np.asarray((cls_id, *v, sep_id), dtype=np.int64) for v in views]
    lengths = np.asarray([len(x) for x in inputs], dtype=np.int64)
    return dict(view=view, views=views, inputs=inputs, lengths=lengths, guard_count=int(guard),
                view_sha256=view_hash(views))


def e06_recorded_headtail_hash():
    import json

    info = json.loads((E06 / "results/features_info.json").read_text(encoding="utf-8"))
    return info["headtail_ids_sha256"]
