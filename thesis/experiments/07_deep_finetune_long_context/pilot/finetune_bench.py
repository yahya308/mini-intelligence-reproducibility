"""Item 4: deep fine-tuning cost. Encoder (Laya, all 28 layers) + E06 SuccessHead on final CLS.

modes:  lora       manual LoRA r16/a32 on attn.Wqkv, attn.Wo, mlp.Wi, mlp.Wo of all 28 layers (+ head)
        full32     all encoder weights trainable, fp32 master weights + fp32 AdamW states (bf16 autocast)
        full32ne   as full32 but token embeddings frozen
        full16     all weights bf16 + AdamW on bf16 params/states (pure bf16; no master copy)
For each max length: (1) worst case, all B sequences of exactly L real tokens -> largest power-of-two B that
fits, its peak VRAM and step time; (2) realistic: N real fit-set prompts (split 42, proportional by dataset),
head+tail truncated to L, sorted into length buckets, logical batch `--logical` split into token-capped
micro-batches with gradient accumulation; full forward+backward+optimizer steps, samples/s."""
import argparse
import gc
import time

import numpy as np
import torch
from torch import nn

from common import (Timer, add_lora, guard_memory, headtail, load_cache, load_encoder, pad_batch,
                    trainable, write_json)
from model import SuccessHead

ap = argparse.ArgumentParser()
ap.add_argument("--mode", default="lora")
ap.add_argument("--gc", type=int, default=1)
ap.add_argument("--lengths", default="425,512,1024,2048,2602,4096")
ap.add_argument("--n", type=int, default=480)
ap.add_argument("--logical", type=int, default=16)
ap.add_argument("--maxb", type=int, default=64)
ap.add_argument("--max-tokens", type=int, default=65536)
ap.add_argument("--caps", default="auto,2048,4096,8192")
ap.add_argument("--gc-tokens", type=int, default=2048)  # gc=2: checkpoint only micro-batches with more padded tokens
ap.add_argument("--base-bf16", type=int, default=0)
ap.add_argument("--tag", default="")
args = ap.parse_args()

res = dict(args=vars(args), memory=guard_memory())
torch.manual_seed(0)
enc, tok = load_encoder()
c = load_cache()
ids_all, labels_all, ds = c["ids"], c["labels"], c["dataset_id"]
CLS, SEP, PAD = c["cls_id"], c["sep_id"], c["pad_id"]

if args.mode == "lora":
    if args.base_bf16:
        enc.to(torch.bfloat16)
    res["lora_modules"] = add_lora(enc, 16, 32)
elif args.mode in ("full32", "full32ne"):
    enc.requires_grad_(True)
    if args.mode == "full32ne":
        enc.embeddings.tok_embeddings.weight.requires_grad_(False)
elif args.mode == "full16":
    enc.to(torch.bfloat16).requires_grad_(True)
head = SuccessHead(enc.config.hidden_size, labels_all.shape[1]).cuda()
if args.mode == "full16":
    head.to(torch.bfloat16)
if args.gc:
    enc.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
enc.train()
head.train()
params = [p for p in [*enc.parameters(), *head.parameters()] if p.requires_grad]
res["trainable_encoder"] = trainable(enc)
res["trainable_head"] = trainable(head)
res["trainable_total"] = res["trainable_encoder"] + res["trainable_head"]
opt = torch.optim.AdamW(params, lr=1e-5 if args.mode.startswith("full") else 1e-4, weight_decay=0.01, fused=True)
loss_fn = nn.BCEWithLogitsLoss(reduction="sum")
print({k: res[k] for k in ["trainable_encoder", "trainable_head", "trainable_total", "memory"]}, flush=True)


def step(micro, n_logical):
    """micro: list of (seqs, labels) -> one optimizer step with accumulation; returns loss sum."""
    total = 0.0
    for seqs, y in micro:
        if args.gc == 2:  # dynamic: checkpoint only long micro-batches
            flag = len(seqs) * max(len(q) for q in seqs) > args.gc_tokens
            for layer in enc.layers:
                layer.gradient_checkpointing = flag
        ids, mask = pad_batch(seqs, PAD)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = enc(input_ids=ids, attention_mask=mask).last_hidden_state[:, 0]
            logits = head(h)
        loss = loss_fn(logits.float(), torch.as_tensor(y, device="cuda")) / (n_logical * y.shape[1])
        loss.backward()
        total += float(loss.detach())
    torch.nn.utils.clip_grad_norm_(params, 1.0)
    opt.step()
    opt.zero_grad(set_to_none=True)
    return total


def cleanup():
    opt.zero_grad(set_to_none=True)
    gc.collect()
    torch.cuda.empty_cache()


order = np.argsort([-len(x) for x in ids_all])
pool = np.concatenate([ids_all[i] for i in order[:40]]).tolist()
fit = c["parts"]["42"]["fit"]
rng = np.random.default_rng(0)
sample = []
for d in sorted(set(ds[fit])):
    rows = fit[ds[fit] == d]
    sample += rng.choice(rows, max(1, round(args.n * len(rows) / len(fit))), replace=False).tolist()
sample = np.array(sample)
res["realistic_sample_n"] = len(sample)
res["realistic_sample_by_dataset"] = {d: int((ds[sample] == d).sum()) for d in sorted(set(ds[sample]))}

worst, real = [], []
for L in map(int, args.lengths.split(",")):
    # (1) worst case: B x L exact
    best_b, best_peak = 0, None
    B = 1
    while B <= args.maxb and B * L <= args.max_tokens:
        cleanup()
        torch.cuda.reset_peak_memory_stats()
        seqs = [[CLS, *pool[k * 7:k * 7 + L - 2], SEP] for k in range(B)]
        y = labels_all[:B]
        try:
            step([(seqs, y)], B)  # warm-up / allocation
            times = []
            for _ in range(2):
                with Timer() as t:
                    lv = step([(seqs, y)], B)
                times.append(t.s)
            r = dict(L=L, B=B, ok=True, peak_alloc_gib=torch.cuda.max_memory_allocated() / 2**30,
                     peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30, step_s=min(times),
                     samples_per_s=B / min(times), tokens_per_s=B * L / min(times), loss=lv)
            best_b, best_peak = B, r["peak_alloc_gib"]
        except torch.OutOfMemoryError:
            r = dict(L=L, B=B, ok=False, error="OOM")
        worst.append(r)
        print("worst", r, flush=True)
        if not r["ok"]:
            break
        B *= 2
    cleanup()
    if best_b == 0:
        continue
    # (2) realistic: token caps = largest fitting B x L ("auto") plus fixed caps from --caps
    seqs = [[CLS, *headtail(ids_all[i].tolist(), L - 2), SEP] for i in sample]
    ys = labels_all[sample]
    by_len = np.argsort([len(s) for s in seqs], kind="stable")
    caps = []
    for cv in args.caps.split(","):
        cv = best_b * L if cv == "auto" else int(cv)
        if cv not in caps:  # caps below L allowed: longer rows become singleton micro-batches
            caps.append(cv)
    for ci, cap in enumerate(caps):
        logical = [by_len[k:k + args.logical] for k in range(0, len(by_len), args.logical)]
        np.random.default_rng(1).shuffle(logical)
        plans = []
        for lb in logical:
            lb = sorted(lb, key=lambda i: len(seqs[i]))
            micro, cur = [], []
            for i in lb:
                if cur and (len(cur) + 1) * len(seqs[i]) > cap:
                    micro.append(cur)
                    cur = []
                cur.append(i)
            micro.append(cur)
            plans.append([([seqs[i] for i in m], ys[m]) for m in micro])
        torch.cuda.reset_peak_memory_stats()
        try:
            for p in plans[:3]:  # warm-up on 3 logical batches (not timed)
                step(p, sum(len(m[0]) for m in p))
            losses = []
            with Timer() as t:
                for p in plans:
                    losses.append(step(p, sum(len(m[0]) for m in p)))
            padded = sum(len(m[0]) * max(len(s) for s in m[0]) for p in plans for m in p)
            real_tokens = sum(len(s) for s in seqs)
            r = dict(L=L, token_cap=cap, auto_cap=best_b * L, logical=args.logical, n=len(seqs), seconds=t.s,
                     samples_per_s=len(seqs) / t.s,
                     micro_batches=sum(len(p) for p in plans), optimizer_steps=len(plans),
                     mean_len=real_tokens / len(seqs), padding_overhead=padded / real_tokens - 1,
                     peak_alloc_gib=torch.cuda.max_memory_allocated() / 2**30,
                     peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
                     loss_first=float(np.mean(losses[:5])), loss_last=float(np.mean(losses[-5:])),
                     finite=bool(np.isfinite(losses).all()),
                     est_epoch_6825_s=6825 / (len(seqs) / t.s))
            if ci == 0:
                # eval pass (validation/test inference with the adapted encoder): length-sorted batches of 8
                enc.eval()
                head.eval()
                with Timer() as te, torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    for k in range(0, len(by_len), 8):
                        b = by_len[k:k + 8]
                        ids, mask = pad_batch([seqs[i] for i in b], PAD)
                        head(enc(input_ids=ids, attention_mask=mask).last_hidden_state[:, 0])
                enc.train()
                head.train()
                r.update(eval_seconds=te.s, eval_samples_per_s=len(seqs) / te.s)
        except torch.OutOfMemoryError:
            r = dict(L=L, token_cap=cap, ok=False, error="OOM")
        real.append(r)
        print("real", r, flush=True)
        cleanup()
res["worst_case"] = worst
res["realistic"] = real
tag = f"{args.mode}_gc{args.gc}" + (f"_bf16base" if args.base_bf16 else "") + (f"_{args.tag}" if args.tag else "")
write_json(f"finetune_{tag}.json", res)
