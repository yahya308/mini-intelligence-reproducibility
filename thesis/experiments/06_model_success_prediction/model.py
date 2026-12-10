"""E06 multi-label router and an exact low-rank update to the final Laya MLP projection."""

import math

import torch
from torch import nn

HEAD_WIDTH = 128
DROPOUT = 0.1
RANK = 8
ALPHA = 16


class SuccessHead(nn.Module):
    def __init__(self, hidden_size, n_models):
        super().__init__()
        self.layers = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, HEAD_WIDTH),
            nn.GELU(),
            nn.Dropout(DROPOUT),
            nn.Linear(HEAD_WIDTH, n_models),
        )

    def forward(self, pooled):
        return self.layers(pooled)


class LastProjectionRouter(nn.Module):
    """Apply B(A(x)) * alpha/r to the actual pretrained Wo output before final LayerNorm.

    x is the fixed gated intermediate of the last real encoder MLP at CLS.
    pre_norm is its original Wo(x) plus the attention residual. Caching those two
    tensors gives the same CLS logits and adapter gradients as unmerged LoRA on Wo.
    """

    def __init__(self, head, final_norm, intermediate_size, hidden_size):
        super().__init__()
        self.head = head
        self.final_norm = final_norm.requires_grad_(False)
        self.adapter_down = nn.Linear(intermediate_size, RANK, bias=False)
        self.adapter_up = nn.Linear(RANK, hidden_size, bias=False)
        nn.init.kaiming_uniform_(self.adapter_down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.adapter_up.weight)

    def forward(self, pre_norm, intermediate):
        delta = self.adapter_up(self.adapter_down(intermediate)) * (ALPHA / RANK)
        return self.head(self.final_norm(pre_norm + delta))
