"""E03 - Benchmark-Informed Laya: Laya cikarimi (GPU).

Ilk asama E02a ile birebir ayni: Laya'ya sorunun turu sorulur (8 kisa secenek,
3 farkli secenek sirasi). E02a'dan farki, her sira icin 8 turun olasiliklari da
kaydedilir (Fikir 2, yumusak karar icin). Tur -> model tablosu evaluate.py'de
yalnizca egitim bolmesinden ogrenilir.

Kullanim (herhangi bir dizinden):
  python -X utf8 run.py             # tum sorgular
  python -X utf8 run.py --limit 64  # hiz/bellek denemesi, dosya yazmaz
"""

import argparse
import gc
import json
import sys
from pathlib import Path

EXPERIMENT_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXPERIMENT_DIR.parents[2]

sys.path.insert(0, str(REPO_ROOT / "thesis"))

from shared.benchmark import (
    KEY,
    build_routing_frame,
    candidate_models,
    load_records,
    require_utf8_mode,
)

require_utf8_mode("run.py")

import torch

from shared.laya_runner import (
    check_budget,
    environment,
    load_agent,
    predict,
    print_timing,
    state_token_lengths,
    timing_info,
    truncated_share,
    warmup,
    warmup_sample,
)

from e03_design import ORDER_SEEDS, TYPES, task_question, task_type_order

ARTIFACTS_CSV = EXPERIMENT_DIR / "artifacts" / "e03_laya_types.csv"
RUN_INFO_JSON = EXPERIMENT_DIR / "results" / "run_info.json"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    models = candidate_models()

    print("LLMRouterBench yukleniyor...", flush=True)
    _, records = load_records()
    frame = build_routing_frame(records, models)

    # Ham kayitlar (229.620 prompt kopyasi) artik gerekmiyor; RAM'i bosalt.
    del records
    gc.collect()

    if args.limit:
        frame = frame.sample(n=args.limit, random_state=0).reset_index(drop=True)

    print(f"Sorgu: {len(frame)} | Dataset: {frame['dataset_id'].nunique()}", flush=True)

    # E01 ve E02 ile ayni: Laya'ya yalnizca prompt verilir (dataset adi yok).
    states = frame["prompt"].astype(str).tolist()

    print("Laya fast path yukleniyor...", flush=True)
    agent = load_agent()
    state_lens = state_token_lengths(agent, states)

    # Uc sira ayni sekilleri kullanir; bir kez isitmak yeterli.
    info = warmup(agent, warmup_sample(states), task_question(task_type_order(None)), "E03")
    info["orders"] = []

    out = frame[KEY].copy()

    for i, seed in enumerate(ORDER_SEEDS):
        order = task_type_order(seed)
        questions = task_question(order)

        head_tokens = check_budget(agent.tok, questions)
        room, share = truncated_share(state_lens, head_tokens)

        torch.cuda.reset_peak_memory_stats()
        print(f"[E03 sira {i}] olcum: {len(states)} sorgu", flush=True)
        results, seconds = predict(agent, states, questions)
        timing = timing_info(len(states), seconds)
        print_timing(f"E03 sira {i}", timing)

        answers = [r["answers"]["task_type"] for r in results]

        out[f"task_type_o{i}"] = [a["choice"] for a in answers]
        for t in TYPES:
            out[f"p_o{i}_{t}"] = [a["probabilities"][t] for a in answers]

        info["orders"].append({
            "order_index": i,
            "order_seed": seed,
            "order": order,
            "head_tokens": head_tokens["task_type"],
            "query_token_room": room,
            "truncated_query_share": share,
            **timing,
        })

    if args.limit:
        print("--limit verildi; dosya yazilmadi.")
        return

    ARTIFACTS_CSV.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(ARTIFACTS_CSV, index=False)
    print("Kaydedildi:", ARTIFACTS_CSV.relative_to(REPO_ROOT))

    RUN_INFO_JSON.parent.mkdir(parents=True, exist_ok=True)

    with open(RUN_INFO_JSON, "w", encoding="utf-8") as f:
        json.dump(
            {"environment": environment(len(frame)), **info},
            f,
            indent=4,
            ensure_ascii=False,
        )

    print("Kaydedildi:", RUN_INFO_JSON.relative_to(REPO_ROOT))


if __name__ == "__main__":
    main()
