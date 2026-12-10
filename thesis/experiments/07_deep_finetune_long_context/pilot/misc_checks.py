"""(a) CLS parity: fp32 weights + bf16 autocast (E06 frozen setting) vs bf16-stored weights + autocast.
(b) Does torch.use_deterministic_algorithms(True) allow a backward through the encoder (mem-efficient SDPA)?
(c) Same-input repeatability of LoRA gradients (two backward passes, identical inputs)."""
import numpy as np
import torch
import torch.nn.functional as F

from common import add_lora, guard_memory, headtail, load_cache, load_encoder, pad_batch, write_json

res = dict(memory=guard_memory())
c = load_cache()
CLS, SEP, PAD = c["cls_id"], c["sep_id"], c["pad_id"]
rng = np.random.default_rng(0)
rows = rng.choice(len(c["ids"]), 256, replace=False)
seqs = sorted([[CLS, *headtail(c["ids"][i].tolist(), 2600), SEP] for i in rows], key=len)
enc, _ = load_encoder()
enc.eval().requires_grad_(False)


def cls_all(model):
    outs = []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for k in range(0, len(seqs), 8):
            ids, mask = pad_batch(seqs[k:k + 8], PAD)
            outs.append(model(input_ids=ids, attention_mask=mask).last_hidden_state[:, 0].float())
    return torch.cat(outs)


a = cls_all(enc)
enc.to(torch.bfloat16)
b = cls_all(enc)
cos = F.cosine_similarity(a, b)
res["bf16_base_vs_fp32_base_cls"] = dict(n=len(seqs), max_abs=float((a - b).abs().max()),
                                         mean_abs=float((a - b).abs().mean()), min_cos=float(cos.min()),
                                         mean_cos=float(cos.mean()), cls_norm_mean=float(a.norm(dim=1).mean()))
print(res["bf16_base_vs_fp32_base_cls"], flush=True)
enc.float()

# (b)/(c) deterministic mode + repeatability with LoRA
add_lora(enc, 16, 32)
enc.train()
batch = seqs[100:104]
ids, mask = pad_batch(batch, PAD)


def grads():
    enc.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = enc(input_ids=ids, attention_mask=mask).last_hidden_state[:, 0].float().pow(2).mean()
    out.backward()
    return torch.cat([p.grad.flatten() for p in enc.parameters() if p.requires_grad and p.grad is not None])


g1, g2 = grads(), grads()
res["nondeterministic_mode_grad_repeat_max_abs"] = float((g1 - g2).abs().max())
res["nondeterministic_mode_grad_norm"] = float(g1.norm())
try:
    torch.use_deterministic_algorithms(True)
    g3, g4 = grads(), grads()
    res["deterministic_mode"] = dict(ok=True, repeat_max_abs=float((g3 - g4).abs().max()))
except Exception as e:  # noqa
    res["deterministic_mode"] = dict(ok=False, error=f"{type(e).__name__}: {str(e).splitlines()[0][:300]}")
print(res, flush=True)
write_json("misc_checks.json", res)
