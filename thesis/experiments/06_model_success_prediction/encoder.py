"""Pinned Laya ModernBERT encoder and its position-wise final MLP."""
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open
from torch import nn
from transformers import AutoConfig
from transformers.models.modernbert.modeling_modernbert import ModernBertMLP

MODEL_ID = "convaiinnovations/laya"
REVISION = "e333cb7c823cd1787276228260f56d02fbf5180b"
LAYA_VERSION = "0.4.37"
LAYA_GIT = "d1282e791d71e92f24f816ff3836e4fd1c2ded4a"
WEIGHTS_SHA256 = "891102d372688fc2a094dac56a384bc537b87c63f21f9f3dac0be2b7cbc8d86c"


def checkpoint_path():
    return Path(snapshot_download(
        MODEL_ID, revision=REVISION, local_files_only=True,
        allow_patterns=["encoder/*", "tokenizer/*", "model.safetensors", "rl_agent_config.json"],
    ))


class FinalMLP(nn.Module):
    """ModernBERT layer 27 MLP/residual plus encoder final norm, at the CLS position."""

    def __init__(self, config):
        super().__init__()
        self.mlp_norm = nn.LayerNorm(config.hidden_size, eps=config.norm_eps, bias=config.norm_bias)
        self.mlp = ModernBertMLP(config)
        self.final_norm = nn.LayerNorm(config.hidden_size, eps=config.norm_eps, bias=config.norm_bias)

    def forward_parts(self, residual):
        projected, gate = self.mlp.Wi(self.mlp_norm(residual)).chunk(2, dim=-1)
        intermediate = self.mlp.drop(self.mlp.act(projected) * gate)
        return residual + self.mlp.Wo(intermediate), intermediate

    def forward(self, residual):
        pre_norm, _ = self.forward_parts(residual)
        return self.final_norm(pre_norm)


def load_final_mlp(device="cpu"):
    path = checkpoint_path()
    config = AutoConfig.from_pretrained(path / "encoder", local_files_only=True)
    layer = FinalMLP(config)
    prefix = f"encoder.layers.{config.num_hidden_layers - 1}."
    with safe_open(path / "model.safetensors", framework="pt", device="cpu") as weights:
        tensors = {}
        for name in layer.state_dict():
            key = ("encoder." if name.startswith("final_norm.") else prefix) + name
            tensors[name] = weights.get_tensor(key)
        layer.load_state_dict(tensors, strict=True)
    return layer.to(device).requires_grad_(False).eval()

