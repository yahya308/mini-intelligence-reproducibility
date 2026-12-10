"""Locations and loaders of the recorded experiment outputs (read-only).

All paths are relative to the repository root, which is found from this file or from the environment variable
``MIREPRO_ROOT``. Large text artifacts are stored gzip-compressed in this repository (``<name>.gz``); the loaders
accept either the original name or the compressed one.
"""

from __future__ import annotations

import csv
import gzip
import io
import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("MIREPRO_ROOT", Path(__file__).resolve().parents[2])).resolve()
THESIS = ROOT / "thesis"
EXP = THESIS / "experiments"
E01 = EXP / "01_strict_zero_shot"
E02 = EXP / "02_profile_assisted_zero_shot"
E03 = EXP / "03_benchmark_informed"
E04 = EXP / "04_top_k_category_routing"
E05 = EXP / "05_difficulty_routing"
E06 = EXP / "06_model_success_prediction"
E07 = EXP / "07_deep_finetune_long_context"
E08 = EXP / "08_baseline_routers"

OFFICIAL = ("42", "999", "2024", "2025", "3407")
TRANSFER = ("livecodebench", "arcc")
KEY = ["dataset_id", "split", "record_index"]

# Dataset order of the LLMRouterBench router table (arXiv v1 Table 11 / Findings Table 13).
DATASETS = ["aime", "math500", "mathbench", "mbpp", "humaneval", "livecodebench", "korbench", "kandk", "bbh",
            "mmlupro", "gpqa", "finqa", "medqa", "emorynlp", "meld"]
DATASET_LABEL = {"aime": "AIME", "math500": "MATH-500", "mathbench": "MathBench", "mbpp": "MBPP",
                 "humaneval": "HumanEval", "livecodebench": "LiveCodeBench", "korbench": "KOR-Bench",
                 "kandk": "K&K", "bbh": "BBH", "mmlupro": "MMLU-Pro", "gpqa": "GPQA", "finqa": "FinQA",
                 "medqa": "MedQA", "emorynlp": "EmoryNLP", "meld": "MELD"}


def resolve(path: Path) -> Path:
    """Return ``path`` or its gzip-compressed copy ``path.gz`` (whichever exists)."""
    path = Path(path)
    if path.exists():
        return path
    gz = path.with_name(path.name + ".gz")
    if gz.exists():
        return gz
    raise FileNotFoundError(f"{path} (nor {gz.name}) not found; is this a complete checkout?")


@lru_cache(maxsize=None)
def read_json(path: Path) -> dict:
    with open(resolve(path), encoding="utf-8-sig") as fh:
        return json.load(fh)


def read_csv(path: Path, **kwargs) -> pd.DataFrame:
    p = resolve(path)
    kwargs.setdefault("dtype", {"split_id": str, "seed": str})
    return pd.read_csv(p, **kwargs)


def read_bytes(path: Path) -> bytes:
    p = resolve(path)
    data = p.read_bytes()
    return gzip.decompress(data) if p.suffix == ".gz" and not str(path).endswith(".gz") else data


# --- summaries ------------------------------------------------------------------------------------------------------

def summary(name: str) -> dict:
    files = {
        "e01": E01 / "results/summary.json", "e01_posthoc": E01 / "results/post_hoc_analysis.json",
        "e02": E02 / "results/summary.json", "e03": E03 / "results/summary.json",
        "e04": E04 / "results/summary.json", "e05": E05 / "results/summary.json",
        "e05_knn": E05 / "results/knn_summary.json", "e06": E06 / "results/summary.json",
        "e06_posthoc": E06 / "results/posthoc_summary.json", "e07": E07 / "results/summary.json",
        "e07b": E07 / "results/e07b_summary.json", "e07_posthoc": E07 / "results/posthoc.json",
        "e08": E08 / "results/summary.json", "t11": THESIS / "notes/llmrouterbench_table11_check.json",
        "e07_lr": E07 / "results/lr_selection.json",
    }
    return read_json(files[name])


def run_record(arm: str, split: str) -> dict:
    return read_json(E07 / "results/runs" / arm / f"{split}.json")


# --- per-query tables -----------------------------------------------------------------------------------------------

@lru_cache(maxsize=None)
def e07_routes() -> pd.DataFrame:
    return read_csv(E07 / "artifacts/routes.csv.gz")


@lru_cache(maxsize=None)
def e07_comparison() -> pd.DataFrame:
    return read_csv(E07 / "artifacts/comparison_scores.csv.gz")


@lru_cache(maxsize=None)
def e07b_routes() -> pd.DataFrame:
    return read_csv(E07 / "artifacts/e07b_routes.csv.gz")


@lru_cache(maxsize=None)
def e08_routes() -> pd.DataFrame:
    return read_csv(E08 / "artifacts/routes_e08.csv.gz")


@lru_cache(maxsize=None)
def e06_routes() -> pd.DataFrame:
    return read_csv(E06 / "artifacts/e06_routes.csv.gz")


@lru_cache(maxsize=None)
def outcome_matrix() -> pd.DataFrame:
    """The 20 candidates' recorded 0/1 outcomes for the 11,481 benchmark records (from E01's per-query table).

    Derived from the LLMRouterBench cached outcomes (MIT); no prompt text, no model output.
    """
    df = read_csv(E01 / "artifacts/per_query.csv")
    return df


def candidate_models() -> list[str]:
    """The 20 candidates in head-output order (Python ``sorted`` order of the configured names)."""
    return list(run_record("D423", "42")["config"]["models"])


@lru_cache(maxsize=None)
def probabilities(arm: str) -> dict:
    with np.load(E07 / f"artifacts/probs_{arm}.npz", allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def split_frame(df: pd.DataFrame, split: str) -> pd.DataFrame:
    col = "split_id" if "split_id" in df.columns else "seed"
    return df[df[col].astype(str) == str(split)]
