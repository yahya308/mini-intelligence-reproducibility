"""Extract head+tail CLS features and the final block residual from the frozen Laya encoder."""
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import laya
import numpy as np
import torch
import transformers
from torch import nn

from data import KEY, load_prompts
from encoder import MODEL_ID, REVISION, LAYA_VERSION, LAYA_GIT, WEIGHTS_SHA256, checkpoint_path, load_final_mlp
from provenance import git_state, loaded_sources

HERE = Path(__file__).resolve().parent
E05 = HERE.parent / "05_difficulty_routing"
sys.path.insert(0, str(E05))
from input_design import TOKEN_BUDGET, query_views

CACHE = HERE / ".cache/features_headtail.npz"
INFO = HERE / "results/features_info.json"
BATCH_SIZE = 8


class FP32MLP(nn.Module):
    """Use the same fp32 terminal projection as the downstream adapter on cached CLS."""

    def __init__(self, mlp):
        super().__init__()
        self.mlp = mlp

    def forward(self, hidden_states):
        with torch.autocast("cuda", enabled=False):
            return self.mlp(hidden_states.float())


def file_hash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def atomic_write(path, writer):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        writer(tmp)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


@torch.inference_mode()
def extract():
    started = datetime.now(timezone.utc).isoformat()
    git = git_state()
    if not torch.cuda.is_available():
        raise RuntimeError("E06 feature extraction requires CUDA")
    torch.set_float32_matmul_precision("highest")
    snapshot = checkpoint_path()
    weights_hash = file_hash(snapshot / "model.safetensors")
    if laya.__version__ != LAYA_VERSION or weights_hash != WEIGHTS_SHA256:
        raise RuntimeError("E06 needs the pinned Laya package and checkpoint. See README.md.")
    agent = laya.load(str(snapshot), device="cuda", fast=False)
    encoder, tokenizer = agent.model.encoder, agent.tok
    del agent
    encoder.eval().requires_grad_(False)
    last = encoder.layers[-1]
    last.mlp = FP32MLP(last.mlp).eval()
    replay = load_final_mlp("cuda")
    frame = load_prompts()
    # Deduplicate equal inputs, keep the original row and key order for all splits.
    states, inverse = [], []
    by_state = {}
    tok_hash = hashlib.sha256()
    truncated = 0
    for start in range(0, len(frame), 128):
        text = frame.prompt.iloc[start:start + 128]
        encoded = tokenizer([s.replace(tokenizer.mask_token, " ") for s in text],
                            add_special_tokens=False)["input_ids"]
        for ids in encoded:
            truncated += len(ids) > TOKEN_BUDGET
            view = query_views(ids)[1]
            tok_hash.update(np.asarray([len(view), *view], dtype="<i4").tobytes())
            position = by_state.get(view)
            if position is None:
                position = len(states)
                by_state[view] = position
                states.append((tokenizer.cls_token_id, *view, tokenizer.sep_token_id))
            inverse.append(position)
    ordered = sorted(range(len(states)), key=lambda i: len(states[i]))
    hidden_size = encoder.config.hidden_size
    residuals = np.empty((len(states), hidden_size), dtype=np.float32)
    vectors = np.empty_like(residuals)
    captures = []

    def capture_cls(module, inputs):
        captures.append(inputs[0][:, 0].float().contiguous())

    handle = last.mlp_norm.register_forward_pre_hook(capture_cls)
    max_abs = 0.0
    sum_abs = 0.0
    min_cos = 1.0
    print(f"Encoding {len(states)} unique head+tail views from {len(frame)} records", flush=True)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    try:
        for start in range(0, len(ordered), BATCH_SIZE):
            positions = ordered[start:start + BATCH_SIZE]
            width = max(len(states[i]) for i in positions)
            ids = np.full((len(positions), width), tokenizer.pad_token_id, dtype=np.int64)
            valid = np.zeros(ids.shape, dtype=np.int64)
            for row, i in enumerate(positions):
                length = len(states[i])
                ids[row, :length] = states[i]
                valid[row, :length] = 1
            with torch.autocast("cuda", dtype=torch.bfloat16):
                stock_cls = encoder(input_ids=torch.from_numpy(ids).cuda(),
                                    attention_mask=torch.from_numpy(valid).cuda()).last_hidden_state[:, 0]
            if len(captures) != 1:
                raise RuntimeError("Expected a single final-layer pre-MLP residual")
            residual = captures.pop()
            pooled = replay(residual)
            error = (stock_cls - pooled).abs()
            max_abs = max(max_abs, error.max().item())
            sum_abs += error.double().sum().item()
            min_cos = min(min_cos, torch.nn.functional.cosine_similarity(stock_cls, pooled).min().item())
            if not torch.isfinite(pooled).all() or not torch.isfinite(stock_cls).all():
                raise RuntimeError("Nonfinite CLS representation")
            residuals[positions] = residual.cpu().numpy()
            vectors[positions] = pooled.cpu().numpy()
            if (start + BATCH_SIZE) % 2048 == 0:
                print(f"Encoded {start + BATCH_SIZE}/{len(ordered)} in {time.perf_counter()-t0:.1f}s", flush=True)
    finally:
        handle.remove()
    seconds = time.perf_counter() - t0
    mean_abs = sum_abs / vectors.size
    if max_abs > 3e-4 or mean_abs > 1e-5 or min_cos < 0.99999:
        raise RuntimeError(f"Full vs cached CLS parity failed: {max_abs}, {mean_abs}, {min_cos}")

    keys = frame[KEY]
    sources = [Path(__file__), HERE / "encoder.py", HERE / "data.py", E05 / "input_design.py"]
    artifacts = {"dataset_id": keys.dataset_id.to_numpy(dtype=str),
                 "split": keys.split.to_numpy(dtype=str),
                 "record_index": keys.record_index.to_numpy(dtype=np.int64),
                 "pooled": vectors[inverse], "residual": residuals[inverse]}

    def write_cache(path):
        with path.open("wb") as stream:
            np.savez(stream, **artifacts)
    atomic_write(CACHE, write_cache)
    info = dict(started_utc=started, finished_utc=datetime.now(timezone.utc).isoformat(), git=git,
                python=sys.version.split()[0], python_executable=sys.executable,
                model=MODEL_ID, revision=REVISION, weights_sha256=weights_hash, laya_git=LAYA_GIT,
                tokenizer_sha256=file_hash(snapshot / "tokenizer/tokenizer.json"),
                laya_version=laya.__version__, torch_version=str(torch.__version__),
                transformers_version=transformers.__version__, gpu=torch.cuda.get_device_name(),
                batch_size=BATCH_SIZE, view="head211_tail212", query_token_budget=TOKEN_BUDGET,
                special_tokens=["CLS", "SEP"], pooling="encoder final CLS",
                precision="CUDA bf16 autocast, final MLP (layer 27) and cached replay fp32",
                total_records=len(keys), unique_inputs=len(states), truncated_queries=truncated,
                dataset_counts=keys.dataset_id.value_counts().sort_index().to_dict(),
                hidden_size=hidden_size, cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                forward_seconds=seconds, compared_unique_inputs=len(states), cache_vs_encoder_max_abs=max_abs,
                cache_vs_encoder_mean_abs=mean_abs, cache_vs_encoder_min_cosine=min_cos,
                keys_sha256=hashlib.sha256(keys.to_csv(index=False, lineterminator="\n").encode()).hexdigest(),
                headtail_ids_sha256=tok_hash.hexdigest(), cache_sha256=file_hash(CACHE),
                source_sha256={p.relative_to(HERE.parent).as_posix(): file_hash(p) for p in sources},
                loaded_source_sha256=loaded_sources())
    atomic_write(INFO, lambda path: path.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8"))
    print(f"Saved {CACHE}, full encoder parity max abs {max_abs:.3g}, "
          f"mean abs {mean_abs:.3g}, min cosine {min_cos:.7f}", flush=True)


if __name__ == "__main__":
    extract()

