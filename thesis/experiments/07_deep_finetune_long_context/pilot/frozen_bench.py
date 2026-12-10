"""Item 3: frozen long-view extraction cost (inference only, bf16 autocast, length-sorted batches).
Times a 200-query proportional sample per budget, extrapolates, then times the full unique set."""
import sys

import numpy as np
import torch

from common import Timer, guard_memory, headtail, load_cache, load_encoder, pad_batch, write_json

BUDGETS = [423, 1022, 2046, 2600]  # 2600 = longest prompt -> identical to 4094 / 8190 (no truncation)
FULL = "--full" in sys.argv
res = dict(memory=guard_memory())
torch.set_float32_matmul_precision("highest")
enc, tok = load_encoder()
enc.eval().requires_grad_(False)
c = load_cache()
ids_all, ds = c["ids"], c["dataset_id"]
CLS, SEP, PAD = c["cls_id"], c["sep_id"], c["pad_id"]

# Proportional stratified sample of 200 rows over all 12,653 (incl. ARC), seed 0
rng = np.random.default_rng(0)
n = len(ids_all)
sample = []
for d in sorted(set(ds)):
    rows = np.flatnonzero(ds == d)
    k = max(1, round(200 * len(rows) / n))
    sample += rng.choice(rows, k, replace=False).tolist()
sample = np.array(sample)
res["sample_n"] = len(sample)


def views(rows, budget):
    seen, out = {}, []
    for i in rows:
        v = (CLS, *headtail(ids_all[i].tolist(), budget), SEP)
        if v not in seen:
            seen[v] = len(out)
            out.append(v)
    return out


def encode(seqs, batch=8, token_cap=None):
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
    batches, cur = [], []
    for i in order:
        width = len(seqs[i])
        if cur and (len(cur) == batch or (token_cap and (len(cur) + 1) * width > token_cap)):
            batches.append(cur)
            cur = []
        cur.append(i)
    batches.append(cur)
    torch.cuda.reset_peak_memory_stats()
    with Timer() as t, torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for b in batches:
            ids, mask = pad_batch([seqs[i] for i in b], PAD)
            out = enc(input_ids=ids, attention_mask=mask).last_hidden_state[:, 0].float()
            assert torch.isfinite(out).all()
    return t.s, torch.cuda.max_memory_allocated() / 2**30, len(batches)


# warm-up
encode(views(sample[:16], 423))
all_rows = np.arange(n)
results = []
for budget in BUDGETS:
    sv = views(sample, budget)
    av = views(all_rows, budget)
    s_tok = sum(map(len, sv))
    a_tok = sum(map(len, av))
    s_sq = sum(len(v) ** 2 for v in sv)
    a_sq = sum(len(v) ** 2 for v in av)
    for batch, cap in [(8, None), (32, 16384)]:
        t, peak, nb = encode(sv, batch, cap)
        r = dict(budget=budget, batch=batch, token_cap=cap, sample_unique=len(sv), sample_seconds=t,
                 sample_peak_gib=peak, sample_batches=nb, sample_tokens=s_tok, all_unique=len(av), all_tokens=a_tok,
                 extrap_by_count_s=t * len(av) / len(sv), extrap_by_tokens_s=t * a_tok / s_tok,
                 extrap_by_sq_s=t * a_sq / s_sq)
        if FULL:
            t_all, peak_all, nb_all = encode(av, batch, cap)
            r.update(full_seconds=t_all, full_peak_gib=peak_all, full_batches=nb_all)
        results.append(r)
        print(r, flush=True)
res["results"] = results
write_json("frozen_bench.json" if not FULL else "frozen_bench_full.json", res)
