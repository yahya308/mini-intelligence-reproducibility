"""Item 1: encoder context limits, attention backend, long-input sanity, padding invariance."""
import json
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from common import OUT, Timer, guard_memory, headtail, load_cache, load_encoder, pad_batch, write_json

res = {}
res["memory_guard"] = guard_memory()
torch.set_float32_matmul_precision("highest")
enc, tok = load_encoder()
enc.eval().requires_grad_(False)
cfg = enc.config
res["config"] = dict(
    attn_implementation=cfg._attn_implementation, max_position_embeddings=cfg.max_position_embeddings,
    local_attention=cfg.local_attention, sliding_window_half=cfg.sliding_window,
    global_attn_every_n_layers=cfg.global_attn_every_n_layers, layer_types=list(cfg.layer_types),
    rope_parameters=cfg.rope_parameters, reference_compile=getattr(cfg, "reference_compile", None),
    hidden_size=cfg.hidden_size, layers=cfg.num_hidden_layers, heads=cfg.num_attention_heads,
    intermediate_size=cfg.intermediate_size, tokenizer_model_max_length=tok.model_max_length,
    param_dtype=str(next(enc.parameters()).dtype), n_params=sum(p.numel() for p in enc.parameters()),
    n_params_embeddings=enc.embeddings.tok_embeddings.weight.numel(),
    unpadding="none: transformers 5.17 ModernBertModel runs padded [B,L] tensors; sliding window is a dense LxL mask",
)
res["sdpa_backends"] = dict(flash_enabled=torch.backends.cuda.flash_sdp_enabled(),
                            mem_efficient_enabled=torch.backends.cuda.mem_efficient_sdp_enabled(),
                            math_enabled=torch.backends.cuda.math_sdp_enabled(),
                            cudnn_enabled=torch.backends.cuda.cudnn_sdp_enabled())
print(json.dumps(res, indent=1, default=str), flush=True)

c = load_cache()
ids_all = c["ids"]
CLS, SEP, PAD = c["cls_id"], c["sep_id"], c["pad_id"]


def run(seqs, autocast=True):
    ids, mask = pad_batch(seqs, PAD)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast):
        out = enc(input_ids=ids, attention_mask=mask).last_hidden_state
    return out


# Which SDPA kernels actually work here (Windows build)? Probe a tiny q/k/v with each backend alone.
probe = {}
q = torch.randn(1, 16, 256, 64, device="cuda", dtype=torch.bfloat16)
m = torch.ones(1, 1, 256, 256, device="cuda", dtype=torch.bool)
for name, be in [("flash", SDPBackend.FLASH_ATTENTION), ("efficient", SDPBackend.EFFICIENT_ATTENTION),
                 ("cudnn", SDPBackend.CUDNN_ATTENTION), ("math", SDPBackend.MATH)]:
    for with_mask in (False, True):
        try:
            with sdpa_kernel([be]):
                F.scaled_dot_product_attention(q, q, q, attn_mask=m if with_mask else None)
            probe[f"{name}{'_mask' if with_mask else ''}"] = "ok"
        except Exception as e:  # noqa
            probe[f"{name}{'_mask' if with_mask else ''}"] = f"{type(e).__name__}: {str(e).splitlines()[0][:120]}"
res["sdpa_probe"] = probe
print(probe, flush=True)

# A real-text long input: concatenate real prompts (longest first) until the target length.
order = np.argsort([-len(x) for x in ids_all])
pool = np.concatenate([ids_all[i] for i in order[:40]])
long_runs = []
for L in [512, 1024, 2048, 2602, 4096, 8192]:
    for B in ([1, 4, 8] if L <= 2602 else [1, 2]):
        seq = [CLS, *pool[:L - 2].tolist(), SEP]
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            run([seq] * B)  # warm-up
            with Timer() as t:
                out = run([seq] * B)
            cls = out[:, 0].float()
            r = dict(L=L, B=B, ok=True, finite=bool(torch.isfinite(out).all()), seconds=t.s,
                     tokens_per_s=B * L / t.s, peak_alloc_gib=torch.cuda.max_memory_allocated() / 2**30,
                     cls_norm=float(cls[0].norm()), hidden_absmax=float(out.float().abs().max()))
        except torch.OutOfMemoryError as e:
            r = dict(L=L, B=B, ok=False, error="OOM")
        long_runs.append(r)
        print(r, flush=True)
res["long_inference"] = long_runs

# Beyond the RoPE "max_position_embeddings": does anything stop 8,200 tokens? (expected: no hard cap)
try:
    seq = [CLS, *pool[:8198].tolist(), SEP]
    out = run([seq])
    res["beyond_8192"] = dict(L=len(seq), ok=True, finite=bool(torch.isfinite(out).all()))
except Exception as e:  # noqa
    res["beyond_8192"] = dict(ok=False, error=f"{type(e).__name__}: {e}"[:200])
print(res["beyond_8192"], flush=True)

# Padding invariance: CLS of a short prompt alone vs padded inside a batch with a long one.
rng = np.random.default_rng(0)
short_idx = [i for i in rng.permutation(len(ids_all)) if 20 <= len(ids_all[i]) <= 120][:8]
pad_checks = []
for autocast in (True, False):
    for long_len in (423, 1022, 2600):
        diffs, coss = [], []
        long_seq = [CLS, *pool[:long_len].tolist(), SEP]
        for i in short_idx:
            s = [CLS, *ids_all[i].tolist(), SEP]
            alone = run([s], autocast)[0, 0].float()
            padded = run([s, long_seq], autocast)[0, 0].float()
            diffs.append(float((alone - padded).abs().max()))
            coss.append(float(F.cosine_similarity(alone, padded, dim=0)))
        r = dict(autocast_bf16=autocast, padded_to=long_len + 2, short_lengths=[len(ids_all[i]) + 2 for i in short_idx],
                 max_abs=max(diffs), mean_max_abs=float(np.mean(diffs)), min_cos=min(coss))
        pad_checks.append(r)
        print(r, flush=True)
res["padding_invariance"] = pad_checks

# Same-batch-shape determinism and bf16 vs fp32 for a 2,000-token real prompt and a short one
i_long = int(order[0])
s_long = [CLS, *ids_all[i_long].tolist(), SEP]
a = run([s_long], True)[0, 0].float()
b = run([s_long], False)[0, 0].float()
res["bf16_vs_fp32_long"] = dict(L=len(s_long), max_abs=float((a - b).abs().max()), cos=float(F.cosine_similarity(a, b, dim=0)))
s_short = [CLS, *ids_all[short_idx[0]].tolist(), SEP]
a = run([s_short], True)[0, 0].float()
b = run([s_short], False)[0, 0].float()
res["bf16_vs_fp32_short"] = dict(L=len(s_short), max_abs=float((a - b).abs().max()), cos=float(F.cosine_similarity(a, b, dim=0)))
# How different is the 423 head+tail view from the full view for the longest prompts? (informative)
sims = []
for i in order[:64]:
    full = [CLS, *ids_all[i].tolist(), SEP]
    ht = [CLS, *headtail(ids_all[i].tolist(), 423), SEP]
    sims.append(float(F.cosine_similarity(run([full])[0, 0].float(), run([ht])[0, 0].float(), dim=0)))
res["cls_cos_full_vs_headtail423_longest64"] = dict(mean=float(np.mean(sims)), min=float(np.min(sims)), max=float(np.max(sims)))
print(res["bf16_vs_fp32_long"], res["bf16_vs_fp32_short"], res["cls_cos_full_vs_headtail423_longest64"], flush=True)
write_json("context_checks.json", res)
