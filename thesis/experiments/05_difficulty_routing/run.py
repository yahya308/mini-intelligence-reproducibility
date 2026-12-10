"""Extract fixed E05 Laya decisions. Run with the thesis CUDA environment and -X utf8."""
import hashlib
import json
import os
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
THESIS = HERE.parents[1]
E03 = HERE.parent / "03_benchmark_informed"
sys.path.insert(0, str(THESIS))
sys.path.insert(0, str(E03))
from shared.benchmark import KEY, require_utf8_mode
from shared.laya_runner import BATCH_SIZE, HEAD_MAX_LEN, MAX_LEN, check_budget, laya, torch
from e03_design import ORDER_SEEDS, task_question, task_type_order
from laya.common import QTYPES, build_sequence, collate_items
from huggingface_hub import snapshot_download
from bench_inputs import load_prompts
from input_design import TOKEN_BUDGET, difficulty_question, query_views

CHECKPOINT = "convaiinnovations/laya"
REVISION = "7b928d828b7b0e022f929d9bd2e44165aa270148"
CACHE_CSV = E03 / "artifacts/e03_laya_types.csv"
OUTPUT = HERE / "artifacts/e05_laya_predictions.csv"
INFO = HERE / "results/inference_info.json"


def atomic_output(path, write):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        write(temp)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def write_json(path, data):
    atomic_output(path, lambda tmp: tmp.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    ))


def file_hash(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def question_template(agent, qdef):
    lengths = check_budget(agent.tok, qdef)
    name, question = next(iter(qdef.items()))
    if lengths[name] + TOKEN_BUDGET + 4 > MAX_LEN:
        raise ValueError(f"{name} leaves fewer than {TOKEN_BUDGET} state tokens")
    internal = agent._to_internal(question)
    ids, markers = build_sequence(agent.tok, "", internal, MAX_LEN, HEAD_MAX_LEN, state_ids=[])
    if len(ids) != lengths[name] + 4 or len(markers) != len(question["criteria"]):
        raise ValueError("Laya sequence layout changed")
    return ids[:-1], ids[-1], markers, list(question["criteria"])


@torch.inference_mode()
def infer(agent, states, template):
    # The public API re-tokenizes text. Compose Laya's own question prefix with
    # exact token IDs so a head/tail splice cannot merge or split boundary tokens.
    head, sep, markers, labels = template
    result = [None] * len(states)
    for start in range(0, len(states), BATCH_SIZE * 8):
        window = sorted(range(start, min(start + BATCH_SIZE * 8, len(states))),
                        key=lambda i: len(states[i]))
        for offset in range(0, len(window), BATCH_SIZE):
            indices = window[offset:offset + BATCH_SIZE]
            batch = [[dict(ids=head + list(states[i]) + [sep], markers=markers,
                           qtype=QTYPES["choice"])] for i in indices]
            # The same precompiled batch-eight kernels handle the final partial batch.
            batch.extend([batch[-1]] * (BATCH_SIZE - len(batch)))
            logits, _ = agent._forward(collate_items(batch, agent.tok.pad_token_id))
            if agent.device.type != "cuda" or not np.isfinite(logits).all():
                raise RuntimeError("Unexpected device or invalid Laya logits")
            for i, choice in zip(indices, logits.argmax(axis=1)):
                result[i] = labels[choice]
    return result


def main():
    require_utf8_mode("run.py")
    started = datetime.now(timezone.utc).isoformat()
    checkpoint_dir = snapshot_download(CHECKPOINT, revision=REVISION, local_files_only=True,
                                       allow_patterns=["rl_agent_config.json", "model.safetensors",
                                                       "tokenizer/*", "encoder/*"])
    agent = laya.load(checkpoint_dir, device="cuda", fast=True)
    if agent.device.type != "cuda" or agent._fast is None:
        raise RuntimeError("E05 needs Laya 0.3.20 and its CUDA fast path")
    prompts = load_prompts()
    frame = pd.read_csv(CACHE_CSV).merge(prompts, on=KEY, validate="one_to_one", how="left")
    if len(frame) != len(prompts) or frame.prompt.isna().any():
        raise ValueError("E03 keys and prompt matrix do not match")
    print(f"Loaded {len(frame)} prompts", flush=True)

    prefix, headtail, lengths = [], [], []
    fingerprint = hashlib.sha256()
    for start in range(0, len(frame), 128):
        texts = frame.prompt.iloc[start:start + 128]
        for ids in agent.tok([s.replace(agent.tok.mask_token, " ") for s in texts],
                             add_special_tokens=False)["input_ids"]:
            p, h = query_views(ids)
            prefix.append(p)
            headtail.append(h)
            lengths.append(len(ids))
            fingerprint.update(np.asarray([len(ids), *ids], dtype="<i4").tobytes())

    sources = [Path(__file__), HERE / "input_design.py", HERE / "bench_inputs.py",
               E03 / "e03_design.py", HERE.parent / "02_profile_assisted_zero_shot/e02_design.py",
               THESIS / "shared/laya_runner.py", CACHE_CSV]
    source_hashes = {str(p.relative_to(THESIS)): file_hash(p) for p in sources}
    info = dict(started_utc=started, checkpoint=CHECKPOINT, revision=REVISION,
                device=torch.cuda.get_device_name(), torch_version=str(torch.__version__),
                laya_version=laya.__version__, batch_size=BATCH_SIZE, sha256=source_hashes,
                prompt_token_sha256=fingerprint.hexdigest(), queries=len(frame),
                unique_prefix=len(set(prefix)), unique_headtail=len(set(headtail)),
                truncated=int(np.count_nonzero(np.array(lengths) > TOKEN_BUDGET)),
                view_budget=TOKEN_BUDGET, head_tokens=211, tail_tokens=212,
                category_source="E03 cache for prefix and identical views; Laya for changed views",
                timings={}, parity={}, question_definitions={})
    signature = hashlib.sha256(json.dumps([source_hashes, REVISION, info["torch_version"],
                               info["laya_version"], fingerprint.hexdigest(), info["device"]],
                               sort_keys=True).encode()).hexdigest()
    cache = HERE / ".cache" / signature
    out = frame[KEY].copy()
    changed = [i for i, (p, h) in enumerate(zip(prefix, headtail)) if p != h]
    both = list(dict.fromkeys([*prefix, *headtail]))
    changed_states = list(dict.fromkeys(headtail[i] for i in changed))
    rng = random.Random(42)
    parity_rows = rng.sample(range(len(frame)), 64)
    timing_rows = rng.sample(range(len(frame)), 256)
    for order_index, seed in enumerate(ORDER_SEEDS):
        category_q = task_question(task_type_order(seed))
        difficulty_q = difficulty_question(order_index)
        info["question_definitions"][order_index] = [category_q, difficulty_q]
        for kind, definition, unique_states in (
            ("category", category_q, changed_states), ("difficulty", difficulty_q, both),
        ):
            stage = f"{kind}_o{order_index}"
            template = question_template(agent, definition)
            if kind == "category":
                recorded = frame[f"task_type_o{order_index}"].to_numpy()
                smoke = infer(agent, [prefix[i] for i in parity_rows], template)
                matches = sum(choice == recorded[i] for i, choice in zip(parity_rows, smoke))
                info["parity"][stage] = [int(matches), len(smoke)]
                if matches != len(smoke):
                    raise RuntimeError(f"E03 category parity {matches}/{len(smoke)}")
            cache_file = cache / f"{stage}.json"
            if cache_file.is_file():
                saved = json.loads(cache_file.read_text(encoding="utf-8"))
                labels, timing = saved["labels"], saved["timing"]
                if len(labels) != len(unique_states) or not set(labels).issubset(template[-1]):
                    raise ValueError(f"Invalid cache for {stage}")
            else:
                print(f"{stage}: evaluating {len(unique_states)} distinct inputs", flush=True)
                t0 = time.perf_counter()
                labels = infer(agent, unique_states, template)
                timing = {"distinct_inputs": len(labels), "elapsed_seconds": time.perf_counter() - t0}
                if order_index == 0:
                    # Sampling original requests equally preserves their real length distribution.
                    for view, states in (("prefix", prefix), ("headtail", headtail)):
                        sample = [states[i] for i in timing_rows]
                        infer(agent, sample[:16], template)
                        t0 = time.perf_counter()
                        infer(agent, sample, template)
                        timing[f"{view}_ms_per_query_batch8"] = 1000 * (time.perf_counter() - t0) / len(sample)
                write_json(cache_file, dict(labels=labels, timing=timing))
            info["timings"][stage] = timing
            lookup = dict(zip(unique_states, labels))
            if kind == "category":
                out[f"prefix_{stage}"] = recorded
                adapted = recorded.copy()
                for i in changed:
                    adapted[i] = lookup[headtail[i]]
                out[f"headtail_{stage}"] = adapted
            else:
                out[f"prefix_{stage}"] = [lookup[s] for s in prefix]
                out[f"headtail_{stage}"] = [lookup[s] for s in headtail]
            print(f"{stage}: complete, {timing['elapsed_seconds']:.1f}s", flush=True)
    info["timing_protocol"] = ("Order 0, 256 common random queries, seed 42, warmed batch 8, "
                               "pretokenized inputs, includes collation and synchronized GPU output")
    info["finished_utc"] = datetime.now(timezone.utc).isoformat()
    atomic_output(OUTPUT, lambda tmp: out.to_csv(tmp, index=False, lineterminator="\n"))
    info["output_sha256"] = file_hash(OUTPUT)
    write_json(INFO, info)
    print(f"Wrote {len(out)} E05 predictions to {OUTPUT}", flush=True)


if __name__ == "__main__":
    main()

