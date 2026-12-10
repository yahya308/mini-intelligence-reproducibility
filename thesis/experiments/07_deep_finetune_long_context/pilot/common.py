"""E07 pilot helpers: E06 data/encoder reuse, head+tail views, manual LoRA, memory guard."""
import json
import math
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

PILOT = Path(__file__).resolve().parent
OUT = PILOT / "out"
OUT.mkdir(exist_ok=True)
E06 = Path(r"<LOCAL_WORKSPACE>\adaptive-llm-routing\thesis\experiments\06_model_success_prediction")
sys.path.insert(0, str(E06))
DATA_CACHE = PILOT / "cache" / "tokens.pkl"


def headtail(ids, budget):
    """E05/E06 rule generalised: keep all if it fits, else first floor(b/2) + last ceil(b/2)."""
    if len(ids) <= budget:
        return list(ids)
    head = budget // 2
    return list(ids[:head]) + list(ids[len(ids) - (budget - head):])


def load_cache():
    with DATA_CACHE.open("rb") as f:
        return pickle.load(f)


def load_encoder(device="cuda"):
    """Same load path as E06 extract.py: laya.load(fast=False), keep encoder + tokenizer."""
    import laya
    from encoder import checkpoint_path, LAYA_VERSION
    assert laya.__version__ == LAYA_VERSION
    agent = laya.load(str(checkpoint_path()), device=device, fast=False)
    encoder, tok = agent.model.encoder, agent.tok
    del agent
    return encoder, tok


def guard_memory(margin_mb=150):
    """Cap PyTorch's allocator at the currently free VRAM so WDDM never spills into shared
    system memory (which would look like 'fits' but run many times slower)."""
    free, total = torch.cuda.mem_get_info()
    frac = max(0.05, (free - margin_mb * 2**20) / total)
    torch.cuda.set_per_process_memory_fraction(frac)
    return dict(free_at_start_gib=free / 2**30, total_gib=total / 2**30, allocator_cap_gib=frac * total / 2**30)


def pad_batch(seqs, pad_id, device="cuda"):
    width = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), width), pad_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), width), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, :len(s)] = torch.as_tensor(s)
        mask[i, :len(s)] = 1
    return ids.to(device, non_blocking=True), mask.to(device, non_blocking=True)


class LoRALinear(nn.Module):
    """y = W x (+b) + (alpha/r) * B(A(dropout(x))); W frozen, A Kaiming, B zero."""

    def __init__(self, base: nn.Linear, rank, alpha, dropout=0.0):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.scale = alpha / rank
        self.A = nn.Linear(base.in_features, rank, bias=False, device=base.weight.device)
        self.B = nn.Linear(rank, base.out_features, bias=False, device=base.weight.device)
        nn.init.kaiming_uniform_(self.A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.B.weight)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x):
        return self.base(x) + self.B(self.A(self.drop(x))) * self.scale


def add_lora(encoder, rank=16, alpha=32, dropout=0.0, targets=("attn.Wqkv", "attn.Wo", "mlp.Wi", "mlp.Wo")):
    encoder.requires_grad_(False)
    n = 0
    for layer in encoder.layers:
        for path in targets:
            parent_name, child = path.split(".")
            parent = getattr(layer, parent_name)
            setattr(parent, child, LoRALinear(getattr(parent, child), rank, alpha, dropout))
            n += 1
    return n


def trainable(module):
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def write_json(name, obj):
    path = OUT / name
    path.write_text(json.dumps(obj, indent=2, default=float) + "\n", encoding="utf-8")
    print(f"wrote {path}", flush=True)


class Timer:
    def __enter__(self):
        torch.cuda.synchronize()
        self.t = time.perf_counter()
        return self

    def __exit__(self, *a):
        torch.cuda.synchronize()
        self.s = time.perf_counter() - self.t
