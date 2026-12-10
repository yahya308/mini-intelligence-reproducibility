import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
LLMROUTERBENCH_ROOT = REPO_ROOT / "external" / "LLMRouterBench"

sys.path.insert(0, str(LLMROUTERBENCH_ROOT))
# ============================================================
# FAST PATH / RTX 4070 LAPTOP
# ============================================================

os.environ["TILELANG_DEFAULT_TARGET"] = (
    '{"kind":"cuda","arch":"sm_89"}'
)

os.environ["TILELANG_EXECUTION_BACKEND"] = "cython"

# Windows UTF-8
#
# LLMRouterBench JSON dosyalarini encoding belirtmeden aciyor. UTF-8 modu
# kapaliysa (Windows varsayilani cp1254) bazi dosyalar hata vermeden
# atlanir. Asagidaki satir sadece alt sureclere etki eder; bu surec icin
# Python "-X utf8" ya da PYTHONUTF8=1 ile baslatilmali.
os.environ["PYTHONUTF8"] = "1"

if not sys.flags.utf8_mode:
    raise RuntimeError(
        "UTF-8 modu kapali. 'python -X utf8 run.py' ile ya da "
        "PYTHONUTF8=1 ortam degiskeniyle calistirin."
    )


import gc
import json
import time

import pandas as pd
import torch
import yaml
import laya

from baselines import BaselineDataLoader


# ============================================================
# AYARLAR
# ============================================================

CONFIG = (
    REPO_ROOT
    / "thesis"
    / "config"
    / "llmrouterbench_performance.yaml"
)

EXPERIMENT_DIR = Path(__file__).resolve().parent

PER_QUERY_CSV = EXPERIMENT_DIR / "artifacts" / "per_query.csv"

SUMMARY_JSON = EXPERIMENT_DIR / "results" / "summary.json"

BATCH_SIZE = 8

MAX_LEN = 512
HEAD_MAX_LEN = 192


# ============================================================
# 20 MODEL
#
# Bunlar LLMRouterBench Performance Setting'teki model havuzu.
#
# Laya'ya benchmark performanslari VERILMIYOR.
# Sadece model isimleri var.
# ============================================================

MODEL_OPTIONS = {
    "A": "DeepHermes-3-Llama-3-8B-Preview",
    "B": "DeepSeek-R1-0528-Qwen3-8B",
    "C": "DeepSeek-R1-Distill-Qwen-7B",
    "D": "Fin-R1",
    "E": "GLM-Z1-9B-0414",
    "F": "Intern-S1-mini",
    "G": "Llama-3.1-8B-Instruct",
    "H": "Llama-3.1-8B-UltraMedical",
    "I": "Llama-3.1-Nemotron-Nano-8B-v1",
    "J": "MiMo-7B-RL-0530",
    "K": "MiniCPM4.1-8B",
    "L": "NVIDIA-Nemotron-Nano-9B-v2",
    "M": "OpenThinker3-7B",
    "N": "Qwen2.5-Coder-7B-Instruct",
    "O": "Qwen3-8B",
    "P": "cogito-v1-preview-llama-8B",
    "Q": "gemma-2-9b-it",
    "R": "glm-4-9b-chat",
    "S": "granite-3.3-8b-instruct",
    "T": "internlm3-8b-instruct",
}

MODEL_NAMES = list(MODEL_OPTIONS.values())


# ============================================================
# SISTEM
# ============================================================

print("=" * 80)
print("LAYA ZERO-SHOT LLM ROUTER BENCHMARK")
print("=" * 80)

if not torch.cuda.is_available():
    raise RuntimeError(
        "CUDA aktif degil. CUDA PyTorch kurulumu gerekli."
    )

print("GPU        :", torch.cuda.get_device_name(0))
print("Torch      :", torch.__version__)
print("CUDA       :", torch.version.cuda)
print("Model adedi:", len(MODEL_NAMES))
print()


# ============================================================
# LLMROUTERBENCH VERISINI YUKLE
# ============================================================

print("=" * 80)
print("LLMROUTERBENCH YUKLENIYOR")
print("=" * 80)

# results_dir config'te repo kokune gore yazili; calisma dizininden
# bagimsiz olmasi icin mutlak yola ceviriyoruz.
with open(CONFIG, "r", encoding="utf-8-sig") as f:
    config = yaml.safe_load(f)["baseline"]

config["results_dir"] = str(REPO_ROOT / config["results_dir"])

loader = BaselineDataLoader(config=config)

records = loader.load_all_records()

df = pd.DataFrame(records)

print("Ham model-query kaydi:", len(df))

required_columns = [
    "dataset_id",
    "split",
    "model_name",
    "record_index",
    "prompt",
    "score",
]

for col in required_columns:
    if col not in df.columns:
        raise RuntimeError(
            f"Eksik kolon: {col}\n"
            f"Mevcut kolonlar: {list(df.columns)}"
        )


# ============================================================
# SADECE 20 MODEL
# ============================================================

df = df[
    df["model_name"].isin(MODEL_NAMES)
].copy()

df["score"] = pd.to_numeric(
    df["score"],
    errors="coerce"
).fillna(0.0)


# ============================================================
# QUERY x MODEL SCORE MATRISI
# ============================================================

KEY = [
    "dataset_id",
    "split",
    "record_index",
]


scores = df.pivot_table(
    index=KEY,
    columns="model_name",
    values="score",
    aggfunc="last"
)


# ------------------------------------------------------------
# Yalnizca 20 modelin de sonucu bulunan sorgular
# ------------------------------------------------------------

scores = scores.dropna(
    subset=MODEL_NAMES
)


# ============================================================
# PROMPTLAR
# ============================================================

prompts = (
    df.groupby(KEY)["prompt"]
    .first()
    .reindex(scores.index)
)


routing_df = scores.copy()

routing_df["prompt"] = prompts

routing_df = routing_df.reset_index()


print("Tam query sayisi:", len(routing_df))
print("Dataset sayisi  :", routing_df["dataset_id"].nunique())

print()
print("Dataset dagilimi:")

print(
    routing_df["dataset_id"]
    .value_counts()
    .sort_index()
)

print()


# ============================================================
# REFERANS BASELINE'LAR
# ============================================================

score_matrix = routing_df[MODEL_NAMES]


# ------------------------------------------------------------
# Random Expected
#
# Bir sorguda rastgele model secilirse beklenen skor.
# ------------------------------------------------------------

random_per_query = score_matrix.mean(axis=1)

random_sample_avg = random_per_query.mean()


# ------------------------------------------------------------
# BEST SINGLE MODEL
#
# Tum sorgular icin hep AYNI modeli sec.
# ------------------------------------------------------------

global_model_scores = score_matrix.mean(axis=0)

best_single_model = global_model_scores.idxmax()

best_single_score = global_model_scores.max()


# ------------------------------------------------------------
# DATASET ORACLE / MAX EXPERT
#
# Dataset'i biliyor ve o dataset icin en iyi modeli seciyor.
# Query bazli degil.
# ------------------------------------------------------------

dataset_best_models = {}

dataset_oracle_scores = []

for dataset_name, group in routing_df.groupby("dataset_id"):

    model_means = group[MODEL_NAMES].mean(axis=0)

    best_model = model_means.idxmax()

    dataset_best_models[dataset_name] = best_model

    dataset_oracle_scores.extend(
        group[best_model].tolist()
    )

dataset_oracle_score = (
    sum(dataset_oracle_scores)
    /
    len(dataset_oracle_scores)
)


# ------------------------------------------------------------
# QUERY ORACLE
#
# Her sorguda dogru cevaplayan en iyi modeli
# onceden biliyormus gibi davranir.
# Teorik ust sinir.
# ------------------------------------------------------------

query_oracle_per_query = score_matrix.max(axis=1)

query_oracle_score = query_oracle_per_query.mean()


print("=" * 80)
print("REFERANS BASELINE'LAR")
print("=" * 80)

print(
    f"Random Expected : {random_sample_avg:.2%}"
)

print(
    f"Best Single     : {best_single_score:.2%}"
)

print(
    f"Best Model      : {best_single_model}"
)

print(
    f"Dataset Oracle  : {dataset_oracle_score:.2%}"
)

print(
    f"Query Oracle    : {query_oracle_score:.2%}"
)

print()


# ============================================================
# LAYA INPUT
#
# Dataset adini Laya'ya VERMİYORUZ.
#
# Sadece prompt.
# ============================================================

states = []

for _, row in routing_df.iterrows():

    prompt = str(row["prompt"])

    states.append({
        "query": prompt
    })


# ============================================================
# LAYA ROUTING SORUSU
#
# Kritik:
#
# Model performanslari yok.
# Dataset etiketi yok.
# Cost yok.
# Ground truth yok.
#
# Sadece aday model isimleri.
# ============================================================

questions = {

    "model_route": {

        "type": "choice",

        "instructions": (
            "Select the language model that is most likely "
            "to answer the user's query correctly. "
            "Do not solve the query. "
            "Choose only the best model for this query."
        ),

        "criteria": MODEL_OPTIONS
    }
}


# ============================================================
# LAYA FAST PATH
# ============================================================

print("=" * 80)
print("LAYA FAST PATH YUKLENIYOR")
print("=" * 80)

agent = laya.load(
    "convaiinnovations/laya",
    device="cuda",
    fast=True
)

print("Fast Path hazir.")
print()


# ============================================================
# 1. TUR - WARMUP / COMPILE
#
# TileLang kernel + CUDA graph hazirligi.
# Benchmark suresine DAHIL DEGIL.
# ============================================================

print("=" * 80)
print("1. TUR - FAST PATH HAZIRLIK")
print("Bu sure benchmark sonucuna dahil edilmeyecek.")
print("=" * 80)

torch.cuda.synchronize()

warmup_start = time.perf_counter()


warmup_results = agent.predict_batch(
    states,
    questions,
    batch_size=BATCH_SIZE,
    sort_by_length=True,
    max_len=MAX_LEN,
    head_max_len=HEAD_MAX_LEN,
)


torch.cuda.synchronize()

warmup_elapsed = (
    time.perf_counter()
    -
    warmup_start
)

print()
print(
    f"Warmup tamamlandi: {warmup_elapsed:.2f} saniye"
)

print()


del warmup_results

gc.collect()

torch.cuda.empty_cache()


# ============================================================
# 2. TUR - GERCEK BENCHMARK
# ============================================================

print("=" * 80)
print("2. TUR - GERCEK LAYA ROUTING BENCHMARK")
print("=" * 80)

torch.cuda.reset_peak_memory_stats()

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

elapsed = (
    time.perf_counter()
    -
    start
)


# ============================================================
# LAYA SECIMLERI
# ============================================================

selected_models = []

selected_keys = []

confidences = []

answer_confidences = []


for result in results:

    answer = result["answers"]["model_route"]

    key = answer["choice"]

    selected_keys.append(key)

    selected_models.append(
        MODEL_OPTIONS[key]
    )

    confidences.append(
        answer.get("confidence")
    )

    answer_confidences.append(
        answer.get("answer_confidence")
    )


routing_df["laya_choice"] = selected_keys

routing_df["laya_model"] = selected_models

routing_df["laya_confidence"] = confidences

routing_df["laya_answer_confidence"] = (
    answer_confidences
)


# ============================================================
# SECILEN MODELIN GERCEK BENCHMARK SKORU
# ============================================================

selected_scores = []

for i, row in routing_df.iterrows():

    model_name = row["laya_model"]

    score = float(
        row[model_name]
    )

    selected_scores.append(score)


routing_df["laya_score"] = selected_scores


# ============================================================
# LAYA SAMPLE-AVG
# ============================================================

laya_sample_avg = (
    routing_df["laya_score"].mean()
)


# ============================================================
# DATASET BAZLI SONUCLAR
# ============================================================

dataset_results = (
    routing_df.groupby("dataset_id")
    ["laya_score"]
    .mean()
    .sort_index()
)


# Dataset-Avg:
# Her dataset ayni agirlikta.
laya_dataset_avg = (
    dataset_results.mean()
)


# ============================================================
# HIZ
# ============================================================

queries_per_second = (
    len(routing_df)
    /
    elapsed
)

ms_per_query = (
    elapsed
    /
    len(routing_df)
) * 1000

peak_vram = (
    torch.cuda.max_memory_allocated()
    /
    (1024 ** 3)
)


# ============================================================
# MODEL SECIM DAGILIMI
# ============================================================

selection_counts = (
    routing_df["laya_model"]
    .value_counts()
)


# ============================================================
# SONUCLAR
# ============================================================

print()
print("=" * 80)
print("LAYA ZERO-SHOT ROUTING SONUCLARI")
print("=" * 80)

print(
    f"Toplam sorgu       : {len(routing_df)}"
)

print(
    f"Laya Sample-Avg    : {laya_sample_avg:.2%}"
)

print(
    f"Laya Dataset-Avg   : {laya_dataset_avg:.2%}"
)

print()

print(
    f"Random Expected    : {random_sample_avg:.2%}"
)

print(
    f"Best Single        : {best_single_score:.2%}"
)

print(
    f"Dataset Oracle     : {dataset_oracle_score:.2%}"
)

print(
    f"Query Oracle       : {query_oracle_score:.2%}"
)

print()

print(
    "Gain vs Random     : "
    f"{(laya_sample_avg-random_sample_avg)*100:+.2f} puan"
)

print(
    "Gain vs BestSingle : "
    f"{(laya_sample_avg-best_single_score)*100:+.2f} puan"
)

print(
    "Gap to Oracle      : "
    f"{(query_oracle_score-laya_sample_avg)*100:.2f} puan"
)


print()
print("=" * 80)
print("DATASET BAZLI LAYA")
print("=" * 80)

for dataset, score in dataset_results.items():

    print(
        f"{dataset:25} {score:.2%}"
    )


print()
print("=" * 80)
print("LAYA MODEL SECIM DAGILIMI")
print("=" * 80)

for model, count in selection_counts.items():

    percentage = (
        count
        /
        len(routing_df)
    )

    print(
        f"{model:42} "
        f"{count:5} "
        f"({percentage:.2%})"
    )


print()
print("=" * 80)
print("PERFORMANS")
print("=" * 80)

print(
    f"Warmup            : {warmup_elapsed:.2f} saniye"
)

print(
    f"Benchmark         : {elapsed:.3f} saniye"
)

print(
    f"Query / saniye    : {queries_per_second:.2f}"
)

print(
    f"ms / query        : {ms_per_query:.2f}"
)

print(
    f"Peak VRAM         : {peak_vram:.2f} GB"
)


# ============================================================
# KAYDET
# ============================================================

# Prompt metinleri benchmark verisinde zaten var ve CSV'yi ~20 MB
# buyutuyor. Gerekirse (dataset_id, split, record_index) ile geri
# eslestirilebilir.
PER_QUERY_CSV.parent.mkdir(parents=True, exist_ok=True)

routing_df.drop(columns=["prompt"]).to_csv(
    PER_QUERY_CSV,
    index=False
)


summary = {

    "test": "Laya strict zero-shot routing",

    "fine_tuned": False,

    "candidate_models": len(MODEL_NAMES),

    "queries": int(len(routing_df)),

    "batch_size": BATCH_SIZE,

    "max_len": MAX_LEN,

    "head_max_len": HEAD_MAX_LEN,

    "laya_sample_avg": float(
        laya_sample_avg
    ),

    "laya_dataset_avg": float(
        laya_dataset_avg
    ),

    "random_expected": float(
        random_sample_avg
    ),

    "best_single_model": (
        best_single_model
    ),

    "best_single": float(
        best_single_score
    ),

    "dataset_oracle": float(
        dataset_oracle_score
    ),

    "query_oracle": float(
        query_oracle_score
    ),

    "warmup_seconds": float(
        warmup_elapsed
    ),

    "benchmark_seconds": float(
        elapsed
    ),

    "queries_per_second": float(
        queries_per_second
    ),

    "milliseconds_per_query": float(
        ms_per_query
    ),

    "peak_vram_gb": float(
        peak_vram
    ),

    "dataset_results": {
        k: float(v)
        for k, v
        in dataset_results.items()
    },

    "selection_counts": {
        k: int(v)
        for k, v
        in selection_counts.items()
    },

    "dataset_best_models": (
        dataset_best_models
    )
}


SUMMARY_JSON.parent.mkdir(parents=True, exist_ok=True)

with open(
    SUMMARY_JSON,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        summary,
        f,
        indent=4,
        ensure_ascii=False
    )


print()
print("=" * 80)
print("DOSYALAR")
print("=" * 80)

print(PER_QUERY_CSV.relative_to(REPO_ROOT))
print(SUMMARY_JSON.relative_to(REPO_ROOT))

print()
print("TEST TAMAMLANDI")