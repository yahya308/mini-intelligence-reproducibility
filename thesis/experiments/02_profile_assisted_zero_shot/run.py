"""E02 - Profile-Assisted Zero-Shot Laya: Laya cikarimi (GPU).

  E02a  Iki asamali: Laya sorunun turunu secer (8 kisa secenek, 3 farkli
        secenek sirasi). Tur -> model eslemesi evaluate.py'de yalnizca
        model profillerinden yapilir.
  E02b  Model basina evet/hayir: her model icin "bu model bu soruya uygun mu?"
        (model adi + resmi profil). En yuksek P(evet) alan model secilir.

Kullanim (repo kokunden ya da herhangi bir dizinden):
  python -X utf8 run.py                 # iki varyant, tum sorgular
  python -X utf8 run.py --variant b     # yalnizca E02b
  python -X utf8 run.py --limit 64      # hiz/bellek denemesi, dosya yazmaz
"""

import argparse
import os
import sys
from pathlib import Path

EXPERIMENT_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXPERIMENT_DIR.parents[2]

sys.path.insert(0, str(REPO_ROOT / "thesis"))

# ============================================================
# FAST PATH / RTX 4070 LAPTOP (E01 ile ayni)
# ============================================================

os.environ["TILELANG_DEFAULT_TARGET"] = '{"kind":"cuda","arch":"sm_89"}'
os.environ["TILELANG_EXECUTION_BACKEND"] = "cython"
os.environ["PYTHONUTF8"] = "1"

from shared.benchmark import (
    KEY,
    build_routing_frame,
    candidate_models,
    load_records,
    require_utf8_mode,
)

require_utf8_mode("run.py")

import gc
import json
import random
import subprocess
import time
from importlib.metadata import version

import torch
import laya
from laya.common import render_options

from e02_design import (
    ORDER_SEEDS,
    TASK_INSTRUCTIONS,
    TASK_TYPES,
    fit_questions,
    load_profiles,
    task_type_order,
)


# ============================================================
# AYARLAR (E01 ile ayni Laya ayarlari)
# ============================================================

BATCH_SIZE = 8
MAX_LEN = 512
HEAD_MAX_LEN = 192

# Fast path her (satir sayisi, uzunluk) sekli icin CUDA graph yakaliyor ve
# 256 tokendan uzun girdilerde bu sekle ozel TileLang cekirdegi derliyor
# (CPU'da, dakikalar surer, RAM sisirir). Laya bir sorgunun tum sorularini
# ayni forward'a koydugu icin her gecise TEK soru veriyoruz: boylece her
# forward E01'deki gibi 8 satir olur ve E01'de derlenmis cekirdekler
# kullanilir. Olcumden once rastgele bir alt kumeyle isitiyoruz.
WARMUP_STATES = 1000
WARMUP_SEED = 0

ARTIFACTS_DIR = EXPERIMENT_DIR / "artifacts"
RUN_INFO_JSON = EXPERIMENT_DIR / "results" / "run_info.json"


# ============================================================
# TOKEN BUTCESI
#
# laya.common.build_sequence ile ayni hesap. E01'de 20 model adi 192
# tokenlik butceye sigmadigi icin her secenek ~7 tokena kesilmisti; burada
# herhangi bir secenek ya da talimat kesilecekse deney baslamadan durur.
# ============================================================

def check_budget(tok, questions):
    head_tokens = {}

    for qid, q in questions.items():
        options = render_options({"t": q["type"], "crit": q.get("criteria")})

        opt_lens = [
            1 + len(tok(" " + o, add_special_tokens=False)["input_ids"])
            for o in options
        ]
        ins_len = len(
            tok(
                "%s question: %s" % (q["type"], q["instructions"]),
                add_special_tokens=False,
            )["input_ids"]
        )
        opt_budget = HEAD_MAX_LEN - sum(opt_lens)

        if max(opt_lens) - 1 > 48 or opt_budget < 16 or ins_len > opt_budget:
            raise RuntimeError(
                f"{qid}: head_max_len={HEAD_MAX_LEN} asiliyor "
                f"(talimat {ins_len}, secenekler {sum(opt_lens)} token)"
            )

        head_tokens[qid] = ins_len + sum(opt_lens)

    return head_tokens


def truncated_share(state_lens, head_tokens):
    # build_sequence: [CLS] talimat [SEP] secenekler [SEP] state [SEP]
    room = MAX_LEN - max(head_tokens.values()) - 4

    return room, sum(n > room for n in state_lens) / len(state_lens)


# ============================================================
# LAYA
# ============================================================

def predict(agent, states, questions):
    torch.cuda.synchronize()
    start = time.perf_counter()

    results = agent.predict_batch(
        states,
        questions,
        batch_size=BATCH_SIZE,
        sort_by_length=True,
        max_len=MAX_LEN,
        head_max_len=HEAD_MAX_LEN,
    )

    torch.cuda.synchronize()

    return results, time.perf_counter() - start


def warmup(agent, warmup_states, questions, label):
    print(f"[{label}] warmup: {len(warmup_states)} sorgu", flush=True)
    _, seconds = predict(agent, warmup_states, questions)

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    return {"warmup_states": len(warmup_states), "warmup_seconds": seconds}


def timing_info(n_states, seconds):
    return {
        "seconds": seconds,
        "queries_per_second": n_states / seconds,
        "milliseconds_per_query": seconds / n_states * 1000,
        "peak_vram_gb": torch.cuda.max_memory_allocated() / 1024 ** 3,
    }


def print_timing(label, timing):
    print(
        f"[{label}] {timing['seconds']:.1f} s | "
        f"{timing['milliseconds_per_query']:.2f} ms/sorgu | "
        f"peak VRAM {timing['peak_vram_gb']:.2f} GB",
        flush=True,
    )


def task_question(order):
    return {
        "task_type": {
            "type": "choice",
            "instructions": TASK_INSTRUCTIONS,
            "criteria": {k: TASK_TYPES[k] for k in order},
        }
    }


def run_e02a(agent, frame, states, warmup_states, state_lens):
    out = frame[KEY].copy()
    info = {"orders": []}

    # Uc sira ayni sekilleri kullanir; bir kez isitmak yeterli.
    info.update(warmup(agent, warmup_states, task_question(task_type_order(None)), "E02a"))

    for i, seed in enumerate(ORDER_SEEDS):
        order = task_type_order(seed)
        questions = task_question(order)

        head_tokens = check_budget(agent.tok, questions)
        room, share = truncated_share(state_lens, head_tokens)

        torch.cuda.reset_peak_memory_stats()
        print(f"[E02a sira {i}] olcum: {len(states)} sorgu", flush=True)
        results, seconds = predict(agent, states, questions)
        timing = timing_info(len(states), seconds)
        print_timing(f"E02a sira {i}", timing)

        answers = [r["answers"]["task_type"] for r in results]

        out[f"task_type_o{i}"] = [a["choice"] for a in answers]

        if i == 0:
            for k in TASK_TYPES:
                out[f"p_{k}"] = [a["probabilities"][k] for a in answers]

        info["orders"].append({
            "order_index": i,
            "order_seed": seed,
            "order": order,
            "head_tokens": head_tokens["task_type"],
            "query_token_room": room,
            "truncated_query_share": share,
            **timing,
        })

    return out, info


def run_e02b(agent, frame, states, warmup_states, state_lens, models, profiles):
    questions = fit_questions(profiles, models)

    head_tokens = check_budget(agent.tok, questions)
    room, share = truncated_share(state_lens, head_tokens)

    first = next(iter(questions))
    info = warmup(agent, warmup_states, {first: questions[first]}, "E02b")

    out = frame[KEY].copy()
    seconds = 0.0

    # Her gecise tek soru: forward basina 8 satir (bkz. WARMUP aciklamasi).
    for i, m in enumerate(models):
        qid = f"fit_{i:02d}"

        results, elapsed = predict(agent, states, {qid: questions[qid]})

        out[m] = [r["answers"][qid]["noul"] for r in results]
        seconds += elapsed

        print(f"[E02b] {i + 1}/{len(models)} {m}: {elapsed:.1f} s", flush=True)

    out["selected_model"] = out[models].idxmax(axis=1)

    timing = timing_info(len(states), seconds)
    print_timing("E02b (20 soru toplam)", timing)

    info.update({
        "questions": len(questions),
        "head_tokens": head_tokens,
        "query_token_room": room,
        "truncated_query_share": share,
        **timing,
    })

    return out, info


# ============================================================
# MAIN
# ============================================================

def git_state():
    def git(*args):
        return subprocess.run(
            ["git", *args],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
        ).stdout.strip()

    return {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain"))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=["a", "b", "all"], default="all")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA aktif degil. CUDA PyTorch kurulumu gerekli.")

    models = candidate_models()
    profiles = load_profiles()

    missing = set(models) - set(profiles)
    if missing:
        raise RuntimeError(f"Profili olmayan modeller: {sorted(missing)}")

    print("LLMRouterBench yukleniyor...", flush=True)
    _, records = load_records()
    frame = build_routing_frame(records, models)

    # Ham kayitlar (229.620 prompt kopyasi) artik gerekmiyor; RAM'i bosalt.
    del records
    gc.collect()

    if args.limit:
        frame = frame.sample(n=args.limit, random_state=0).reset_index(drop=True)

    print(f"Sorgu: {len(frame)} | Dataset: {frame['dataset_id'].nunique()}", flush=True)

    # E01 ile ayni: Laya'ya yalnizca prompt verilir (dataset adi yok).
    states = frame["prompt"].astype(str).tolist()

    warm_idx = random.Random(WARMUP_SEED).sample(
        range(len(states)),
        min(WARMUP_STATES, len(states)),
    )
    warmup_states = [states[i] for i in warm_idx]

    print("Laya fast path yukleniyor...", flush=True)
    agent = laya.load("convaiinnovations/laya", device="cuda", fast=True)

    state_lens = [
        len(ids)
        for ids in agent.tok(states, add_special_tokens=False)["input_ids"]
    ]

    outputs = {}
    run_info = {}

    if args.variant in ("a", "all"):
        outputs["e02a"], run_info["e02a"] = run_e02a(
            agent, frame, states, warmup_states, state_lens
        )

    if args.variant in ("b", "all"):
        outputs["e02b"], run_info["e02b"] = run_e02b(
            agent, frame, states, warmup_states, state_lens, models, profiles
        )

    if args.limit:
        print("--limit verildi; dosya yazilmadi.")
        return

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    for name, df in outputs.items():
        path = ARTIFACTS_DIR / f"{name}_per_query.csv"
        df.to_csv(path, index=False)
        print("Kaydedildi:", path.relative_to(REPO_ROOT))

    # Tek varyant calistirildiginda digerinin kaydini silmemek icin birlestir.
    previous = {}
    if RUN_INFO_JSON.exists():
        with open(RUN_INFO_JSON, "r", encoding="utf-8") as f:
            previous = json.load(f)

    environment = {
        "laya_version": version("laya"),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0),
        "batch_size": BATCH_SIZE,
        "max_len": MAX_LEN,
        "head_max_len": HEAD_MAX_LEN,
        "queries": len(frame),
        "git": git_state(),
        "date": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    for name, info in run_info.items():
        previous[name] = {"environment": environment, **info}

    RUN_INFO_JSON.parent.mkdir(parents=True, exist_ok=True)

    with open(RUN_INFO_JSON, "w", encoding="utf-8") as f:
        json.dump(previous, f, indent=4, ensure_ascii=False)

    print("Kaydedildi:", RUN_INFO_JSON.relative_to(REPO_ROOT))


if __name__ == "__main__":
    main()
