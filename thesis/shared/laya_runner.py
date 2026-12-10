"""Laya cikarimi icin ortak yardimcilar (E03 ve sonrasi).

Ayarlar E01 ve E02 ile ayni. E01/E02 kodlari kayit oldugu icin degistirilmedi;
o deneylerdeki yardimcilar buraya tasindi.
"""

import gc
import os
import random
import subprocess
import time
from importlib.metadata import version

from .benchmark import REPO_ROOT

# ============================================================
# FAST PATH / RTX 4070 LAPTOP (E01 ve E02 ile ayni).
# Ortam degiskenleri laya import edilmeden once ayarlanmali.
# ============================================================

os.environ["TILELANG_DEFAULT_TARGET"] = '{"kind":"cuda","arch":"sm_89"}'
os.environ["TILELANG_EXECUTION_BACKEND"] = "cython"
os.environ["PYTHONUTF8"] = "1"

import torch
import laya
from laya.common import render_options

BATCH_SIZE = 8
MAX_LEN = 512
HEAD_MAX_LEN = 192

# Fast path her (satir sayisi, uzunluk) sekli icin CUDA graph yakaliyor ve
# 256 tokendan uzun girdilerde bu sekle ozel TileLang cekirdegi derliyor
# (CPU'da, dakikalar surer, RAM sisirir). Laya bir sorgunun tum sorularini
# ayni forward'a koydugu icin her gecise TEK soru verilmeli: boylece her
# forward E01'deki gibi 8 satir olur. Olcumden once rastgele bir alt kumeyle
# isitiyoruz.
WARMUP_STATES = 1000
WARMUP_SEED = 0


def load_agent():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA aktif degil. CUDA PyTorch kurulumu gerekli.")

    return laya.load("convaiinnovations/laya", device="cuda", fast=True)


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


def state_token_lengths(agent, states):
    return [
        len(ids)
        for ids in agent.tok(states, add_special_tokens=False)["input_ids"]
    ]


def truncated_share(state_lens, head_tokens):
    # build_sequence: [CLS] talimat [SEP] secenekler [SEP] state [SEP]
    room = MAX_LEN - max(head_tokens.values()) - 4

    return room, sum(n > room for n in state_lens) / len(state_lens)


# ============================================================
# CALISTIRMA VE OLCUM
# ============================================================

def warmup_sample(states):
    idx = random.Random(WARMUP_SEED).sample(
        range(len(states)),
        min(WARMUP_STATES, len(states)),
    )

    return [states[i] for i in idx]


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


# ============================================================
# KAYIT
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


def environment(n_queries):
    return {
        "laya_version": version("laya"),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0),
        "batch_size": BATCH_SIZE,
        "max_len": MAX_LEN,
        "head_max_len": HEAD_MAX_LEN,
        "queries": n_queries,
        "git": git_state(),
        "date": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
