"""Deep router: Laya ModernBERT encoder CLS -> E06 success head, with two deep variants.

* ``lora``: manual LoRA (``peft`` is not installed) on ``attn.Wqkv``, ``attn.Wo``, ``mlp.Wi``, ``mlp.Wo`` of all 28
  layers, ``y = W x + (alpha/r) * B(A(dropout(x)))``. The pretrained ``W`` stays frozen in fp32, ``A`` is
  Kaiming-uniform, ``B`` zero, so with ``B = 0`` the adapter adds an exact zero and step 0 is the frozen encoder.
* ``full``: every encoder parameter (embeddings included) is trained; fp32 master weights.

In both variants the last layer's MLP (layer 27) runs in fp32 with autocast off, as in E06 (extract.py ``FP32MLP``;
E06-B trained its adapter on that MLP in fp32), and only at the CLS position: the MLP and ``final_norm`` act position
by position and the router reads only the final CLS vector, so the CLS output and all gradients equal those of
running the MLP on every token. Positions other than CLS leave the last layer without their MLP update; nothing reads
them.
"""

import math

import torch
import torch.nn.functional as F
from torch import nn

RANK = 16
ALPHA = 32
LORA_DROPOUT = 0.05
TARGETS = ("attn.Wqkv", "attn.Wo", "mlp.Wi", "mlp.Wo")
VARIANTS = ("lora", "full")
AMP_DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16}


class LoRALinear(nn.Module):
    def __init__(self, base, rank=RANK, alpha=ALPHA, dropout=LORA_DROPOUT):
        super().__init__()
        if base.bias is not None:
            raise ValueError("Laya's encoder linears have no bias; refusing an unexpected layout")
        self.base = base.requires_grad_(False)
        self.rank = rank
        self.scale = alpha / rank
        factory = dict(device=base.weight.device, dtype=torch.float32)
        self.lora_A = nn.Linear(base.in_features, rank, bias=False, **factory)
        self.lora_B = nn.Linear(rank, base.out_features, bias=False, **factory)
        self.lora_dropout = nn.Dropout(dropout)
        nn.init.zeros_(self.lora_A.weight)
        nn.init.zeros_(self.lora_B.weight)

    def forward(self, x):
        return self.base(x) + self.lora_B(self.lora_A(self.lora_dropout(x))) * self.scale


class ClsOnlyFP32MLP(nn.Module):
    """Last-layer MLP in fp32 at position 0 only; returns zeros for the other positions (never read)."""

    def __init__(self, mlp):
        super().__init__()
        self.mlp = mlp

    def forward(self, hidden):
        with torch.autocast(hidden.device.type, enabled=False):
            cls = self.mlp(hidden[:, :1].float())
        return F.pad(cls, (0, 0, 0, hidden.shape[1] - 1))


def _targets(encoder):
    for index, layer in enumerate(encoder.layers):
        for path in TARGETS:
            owner_name, child = path.split(".")
            owner = getattr(layer, owner_name)
            if isinstance(owner, ClsOnlyFP32MLP):
                owner = owner.mlp
            yield f"layers.{index}.{path}", owner, child


def prepare_encoder(encoder, variant, rank=RANK, alpha=ALPHA, dropout=LORA_DROPOUT):
    """``variant``: "lora", "full", or "frozen" (no trainable encoder weight; used by tests)."""
    if variant not in (*VARIANTS, "frozen"):
        raise ValueError(f"Unknown deep variant {variant}")
    if any(isinstance(m, (LoRALinear, ClsOnlyFP32MLP)) for m in encoder.modules()):
        raise ValueError("Encoder already prepared")
    if any(p.dtype != torch.float32 for p in encoder.parameters()):
        raise ValueError("E07 keeps the pretrained weights in fp32")
    encoder.requires_grad_(False)
    if variant == "lora":
        for _, owner, child in _targets(encoder):
            setattr(owner, child, LoRALinear(getattr(owner, child), rank, alpha, dropout))
    last = encoder.layers[-1]
    last.mlp = ClsOnlyFP32MLP(last.mlp)
    if variant == "full":
        encoder.requires_grad_(True)
    return encoder


def lora_modules(encoder):
    return [(name, getattr(owner, child)) for name, owner, child in _targets(encoder)
            if isinstance(getattr(owner, child), LoRALinear)]


def lora_parameters(encoder):
    params = []
    for name, module in lora_modules(encoder):
        params.append((f"{name}.lora_A.weight", module.lora_A.weight))
        params.append((f"{name}.lora_B.weight", module.lora_B.weight))
    return params


def canonical_name(name):
    """Encoder parameter name without E07's wrappers (``layers.27.mlp.mlp.Wi`` -> ``layers.27.mlp.Wi``)."""
    return name.replace(".mlp.mlp.", ".mlp.").replace(".base.", ".")


def encoder_trainable(encoder, variant):
    """(name, parameter) pairs the optimizer updates in the encoder, in a fixed order."""
    if variant == "lora":
        return lora_parameters(encoder)
    if variant == "full":
        return [(canonical_name(n), p) for n, p in encoder.named_parameters()]
    return []


def no_decay_parameter_ids(module):
    """Biases and LayerNorm weights (full fine-tuning excludes them from weight decay)."""
    ids = set()
    for owner in module.modules():
        for name, param in owner.named_parameters(recurse=False):
            if isinstance(owner, nn.LayerNorm) or name == "bias":
                ids.add(id(param))
    return ids


@torch.no_grad()
def reset_lora(encoder, seed):
    """A: Kaiming-uniform (a = sqrt(5), as nn.Linear and E06's adapter) from a CPU generator; B: zeros."""
    generator = torch.Generator().manual_seed(seed)
    for _, module in lora_modules(encoder):
        weight = torch.empty(module.lora_A.weight.shape, dtype=torch.float32)
        nn.init.kaiming_uniform_(weight, a=math.sqrt(5), generator=generator)
        module.lora_A.weight.copy_(weight)
        module.lora_B.weight.zero_()
        module.lora_A.weight.requires_grad_(True)
        module.lora_B.weight.requires_grad_(True)


def enable_dynamic_checkpointing(encoder):
    """Install transformers' non-reentrant checkpoint function on every layer, then switch it off;
    ``set_checkpointing`` turns it on per micro-batch. The embedding hook that ``gradient_checkpointing_enable``
    adds is removed: the non-reentrant checkpoint does not need inputs that require grad."""
    encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    encoder.disable_input_require_grads()
    set_checkpointing(encoder, False)


def set_checkpointing(encoder, flag):
    for layer in encoder.layers:
        layer.gradient_checkpointing = bool(flag)


class DeepRouter(nn.Module):
    """Encoder CLS after ``final_norm`` (autocast, layer-27 MLP fp32) -> E06 success head in fp32."""

    def __init__(self, encoder, head, variant, amp="bf16"):
        super().__init__()
        self.encoder = encoder
        self.head = head
        self.variant = variant
        self.amp = amp  # "bf16", "fp16" or None (fp32, tests)

    def cls(self, ids, mask):
        enabled = self.amp is not None
        dtype = AMP_DTYPES[self.amp] if enabled else torch.float32
        with torch.autocast(ids.device.type, dtype=dtype, enabled=enabled):
            hidden = self.encoder(input_ids=ids, attention_mask=mask).last_hidden_state
        return hidden[:, 0].float()

    def forward(self, ids, mask):
        return self.head(self.cls(ids, mask))


def trainable_state(router):
    """Trained encoder parameters and head weights, cloned to CPU in fp32."""
    return {"variant": router.variant,
            "encoder": {name: p.detach().to("cpu", copy=True) for name, p in encoder_trainable(router.encoder, router.variant)},
            "head": {name: v.detach().to("cpu", copy=True) for name, v in router.head.state_dict().items()}}


@torch.no_grad()
def load_trainable_state(router, state):
    if state["variant"] != router.variant:
        raise ValueError("Checkpoint variant differs")
    params = dict(encoder_trainable(router.encoder, router.variant))
    if set(params) != set(state["encoder"]):
        raise ValueError("Encoder parameter names differ from the checkpoint")
    for name, param in params.items():
        param.copy_(state["encoder"][name])
    router.head.load_state_dict(state["head"], strict=True)


def count_parameters(router):
    encoder = sum(p.numel() for _, p in encoder_trainable(router.encoder, router.variant))
    head = sum(p.numel() for p in router.head.parameters())
    trainable = sum(p.numel() for p in router.parameters() if p.requires_grad)
    if trainable != encoder + head:
        raise ValueError(f"Unexpected trainable parameters: {trainable} != {encoder} + {head}")
    return dict(encoder=encoder, head=head, trainable=trainable)


def build_router(encoder, n_outputs, variant, amp, init_seed, device):
    """Fresh head (torch seed ``init_seed`` then E06 SuccessHead, exactly as E06 fit_arm) and fresh LoRA."""
    from model import SuccessHead  # E06

    torch.manual_seed(init_seed)
    head = SuccessHead(encoder.config.hidden_size, n_outputs).to(device)
    if variant == "lora":
        reset_lora(encoder, init_seed)
    return DeepRouter(encoder, head, variant, amp)


@torch.no_grad()
def restore_pretrained(encoder):
    """Copy the pinned checkpoint's encoder tensors into every pretrained encoder parameter (full fine-tuning
    starts every run from them). The file stores fp16 tensors; laya.load upcasts them to fp32, and so does this
    function (exact). LoRA matrices are left alone."""
    from safetensors import safe_open

    from encoder import checkpoint_path  # E06

    params = [(canonical_name(n), p) for n, p in encoder.named_parameters() if ".lora_" not in n]
    with safe_open(str(checkpoint_path() / "model.safetensors"), framework="pt", device="cpu") as weights:
        keys = set(weights.keys())
        for name, param in params:
            key = f"encoder.{name}"
            if key not in keys:
                raise KeyError(f"{key} missing from the Laya checkpoint")
            tensor = weights.get_tensor(key)
            if tensor.shape != param.shape or not tensor.is_floating_point():
                raise ValueError(f"{key}: checkpoint tensor {tuple(tensor.shape)} {tensor.dtype} does not fit")
            param.copy_(tensor.to(param.dtype))
    return len(params)


def load_base_encoder(device="cuda"):
    """E06's load path: laya.load(fast=False) at the pinned revision; keep the ModernBERT encoder in fp32."""
    import laya

    from encoder import LAYA_VERSION, WEIGHTS_SHA256, checkpoint_path  # E06
    from pipeline import file_sha256

    snapshot = checkpoint_path()
    if laya.__version__ != LAYA_VERSION or file_sha256(snapshot / "model.safetensors") != WEIGHTS_SHA256:
        raise RuntimeError("E07 needs the pinned Laya package and checkpoint (see E06 README)")
    agent = laya.load(str(snapshot), device=device, fast=False)
    encoder, tokenizer = agent.model.encoder, agent.tok
    del agent
    if encoder.config._attn_implementation != "sdpa":
        raise RuntimeError("Expected SDPA attention")
    return encoder.eval(), tokenizer
