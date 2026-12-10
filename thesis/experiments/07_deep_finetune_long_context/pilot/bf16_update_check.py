"""Risk check for pure-bf16 full fine-tuning: what fraction of weight elements actually change
after AdamW steps at typical full-FT learning rates when weights are stored in bf16 (no fp32 master)?"""
import numpy as np
import torch
from torch import nn

from common import guard_memory, headtail, load_cache, load_encoder, pad_batch, write_json
from model import SuccessHead

res = dict(memory=guard_memory())
torch.manual_seed(0)
enc, tok = load_encoder()
enc.to(torch.bfloat16).requires_grad_(True)
enc.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
enc.train()
head = SuccessHead(1024, 20).cuda().to(torch.bfloat16)
c = load_cache()
fit = c["parts"]["42"]["fit"]
rng = np.random.default_rng(0)
rows = rng.choice(fit, 16 * 6, replace=False)
seqs = [[c["cls_id"], *headtail(c["ids"][i].tolist(), 423), c["sep_id"]] for i in rows]
ys = torch.as_tensor(c["labels"][rows], device="cuda")
watch = {"layer0.attn.Wqkv": enc.layers[0].attn.Wqkv.weight, "layer13.mlp.Wi": enc.layers[13].mlp.Wi.weight,
         "layer27.mlp.Wo": enc.layers[27].mlp.Wo.weight, "embeddings": enc.embeddings.tok_embeddings.weight}
out = {}
for lr in (1e-5, 2e-5, 5e-5):
    start = {k: w.detach().clone() for k, w in watch.items()}
    opt = torch.optim.AdamW([p for p in [*enc.parameters(), *head.parameters()]], lr=lr, weight_decay=0.01, fused=True)
    fr = {k: [] for k in watch}
    for s in range(6):
        prev = {k: w.detach().clone() for k, w in watch.items()}
        ids, mask = pad_batch(seqs[16 * s:16 * s + 16], c["pad_id"])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = head(enc(input_ids=ids, attention_mask=mask).last_hidden_state[:, 0])
        nn.functional.binary_cross_entropy_with_logits(logits.float(), ys[16 * s:16 * s + 16]).backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        for k, w in watch.items():
            # rows of the embedding not in the batch get no gradient; count only touched rows there
            changed = (w != prev[k])
            if k == "embeddings":
                used = torch.unique(ids)
                changed = changed[used]
            fr[k].append(float(changed.float().mean()))
    out[str(lr)] = {k: dict(per_step_fraction_changed=v, mean=float(np.mean(v))) for k, v in fr.items()}
    print(lr, {k: round(float(np.mean(v)), 4) for k, v in fr.items()}, flush=True)
    del opt
    with torch.no_grad():  # restore weights for the next lr
        for k, w in watch.items():
            w.copy_(start[k])
    torch.cuda.empty_cache()
res["fraction_of_elements_changed_per_step"] = out
res["note"] = ("pure bf16 AdamW without fp32 master weights or stochastic rounding; an fp32-master run changes ~100% "
               "of elements with nonzero gradient each step")
write_json("bf16_update_check.json", res)
