"""LLMRouterBench verisini tez deneyleri icin yukleyen ortak yardimcilar."""

import sys
from pathlib import Path

import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
LLMROUTERBENCH_ROOT = REPO_ROOT / "external" / "LLMRouterBench"
CONFIG = REPO_ROOT / "thesis" / "config" / "llmrouterbench_performance.yaml"

KEY = ["dataset_id", "split", "record_index"]

# LLMRouterBench protokolu: %70 train / %30 test, birden fazla seed.
# Seed'ler benchmark reposundaki RouteLLM sonuclariyla ayni.
TRAIN_RATIO = 0.7
SPLIT_SEEDS = [42, 999, 2024, 2025, 3407]

sys.path.insert(0, str(LLMROUTERBENCH_ROOT))


def require_utf8_mode(script_name):
    # LLMRouterBench JSON dosyalarini encoding belirtmeden aciyor. UTF-8 modu
    # kapaliysa (Windows varsayilani cp1254) bazi dosyalar hata vermeden atlanir.
    if not sys.flags.utf8_mode:
        raise RuntimeError(
            f"UTF-8 modu kapali. 'python -X utf8 {script_name}' ile ya da "
            "PYTHONUTF8=1 ortam degiskeniyle calistirin."
        )


def load_config():
    # results_dir config'te repo kokune gore yazili; calisma dizininden
    # bagimsiz olmasi icin mutlak yola ceviriyoruz.
    with open(CONFIG, "r", encoding="utf-8-sig") as f:
        config = yaml.safe_load(f)["baseline"]

    config["results_dir"] = str(REPO_ROOT / config["results_dir"])

    return config


def candidate_models():
    # E01'deki A-T sirasiyla ayni (Python sorted sirasi).
    return sorted(load_config()["filters"]["models"])


def load_records():
    from baselines import BaselineDataLoader

    loader = BaselineDataLoader(config=load_config())

    return loader, loader.load_all_records()


def build_routing_frame(records, models):
    """Sorgu x model skor matrisi + prompt (E01 run.py ile ayni kurallar).

    Yalnizca tum modellerin sonucu bulunan sorgular tutulur; eksik skor 0 sayilir.
    """
    df = pd.DataFrame(records)
    df = df[df["model_name"].isin(models)].copy()
    df["score"] = pd.to_numeric(df["score"], errors="coerce").fillna(0.0)

    scores = df.pivot_table(
        index=KEY,
        columns="model_name",
        values="score",
        aggfunc="last",
    )
    scores = scores.dropna(subset=models)[models]

    frame = scores.copy()
    frame["prompt"] = df.groupby(KEY)["prompt"].first().reindex(scores.index)

    return frame.reset_index()


def test_keys(loader, records, seed, train_ratio=TRAIN_RATIO):
    """Resmi split_by_dataset_then_prompt bolmesinin test kismindaki sorgu anahtarlari."""
    _, test = loader.split_by_dataset_then_prompt(
        records,
        train_ratio=train_ratio,
        random_seed=seed,
    )

    return {(r.dataset_id, r.split, r.record_index) for r in test}
