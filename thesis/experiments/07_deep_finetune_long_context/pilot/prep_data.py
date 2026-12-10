"""Load the E06 universe (11,481 + 1,172 ARC), tokenise like E06 (no specials, [MASK]->' '),
rebuild E06 outer splits and inner fit/validation partitions; cache ids + indices."""
import pickle
import time

import numpy as np

from common import DATA_CACHE, E06  # noqa: F401  (sets sys.path)
from data import load_data, candidate_models
from train import inner_partition, INITIAL_SEED

t0 = time.perf_counter()
frame, splits = load_data()
models = candidate_models()
print(f"loaded {len(frame)} rows in {time.perf_counter()-t0:.1f}s", flush=True)

from transformers import AutoTokenizer
from encoder import checkpoint_path
tok = AutoTokenizer.from_pretrained(checkpoint_path() / "tokenizer")
texts = [s.replace(tok.mask_token, " ") for s in frame.prompt]
ids = tok(texts, add_special_tokens=False)["input_ids"]
ids = [np.asarray(x, dtype=np.int32) for x in ids]
prompts = frame.prompt.to_numpy()
parts = {}
for label, (train, test) in splits.items():
    seed = int(label) if label.isdigit() else INITIAL_SEED
    fit, valid = inner_partition(train, prompts, seed)
    parts[label] = dict(train=train, test=test, fit=fit, valid=valid)
    print(label, len(train), len(fit), len(valid), len(test), flush=True)
cache = dict(dataset_id=frame.dataset_id.to_numpy(dtype=str), split=frame.split.to_numpy(dtype=str),
             record_index=frame.record_index.to_numpy(), ids=ids,
             labels=frame[models].to_numpy(dtype=np.float32), models=list(models), parts=parts,
             cls_id=tok.cls_token_id, sep_id=tok.sep_token_id, pad_id=tok.pad_token_id,
             prompt_sha=[hash(p) for p in prompts])
DATA_CACHE.parent.mkdir(exist_ok=True)
with DATA_CACHE.open("wb") as f:
    pickle.dump(cache, f, protocol=pickle.HIGHEST_PROTOCOL)
print(f"saved {DATA_CACHE} in {time.perf_counter()-t0:.1f}s; total tokens {sum(map(len, ids))}")
