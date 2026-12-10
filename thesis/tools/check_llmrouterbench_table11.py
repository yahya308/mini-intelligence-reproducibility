"""LLMRouterBench makalesinin Table 11'ini bizim verimiz ve bolmelerimizle karsilastirir.

Kaynak: Li vd., "LLMRouterBench: A Massive Benchmark and Unified Framework for LLM
Routing", arXiv:2601.07206v1, Appendix Table 11 (PDF s. 18;
https://arxiv.org/html/2601.07206v1#A2.T11). Asagidaki PAPER_TABLE11 sayilari bu
tablodan 24 Kasim 2026'da kopyalandi.

Yapilan: resmi split_by_dataset_then_prompt bolmesi (%70/%30, seed'ler 42, 999,
2024, 2025, 3407) ile her modelin her veri kumesindeki test dogrulugu hesaplanir,
bes seed'in ortalamasi alinir ve Table 11'in 20 model satiriyla karsilastirilir.
Ayrica Oracle, makalenin Dataset Oracle tanimi (seed ortalamasi alinmis tablodan
veri kumesi basina en iyi model) ve bizim Dataset Oracle tanimimiz (her seed'de
test kumesinde en iyi model, sonra ortalama) hesaplanir.

GPU kullanmaz. Calistirma (repo kokunden):
    .venv\\Scripts\\python.exe -X utf8 thesis/tools/check_llmrouterbench_table11.py
Cikti: thesis/notes/llmrouterbench_table11_check.json
"""

import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

THESIS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(THESIS))

from shared.benchmark import (  # noqa: E402
    KEY,
    SPLIT_SEEDS,
    TRAIN_RATIO,
    build_routing_frame,
    candidate_models,
    load_records,
    require_utf8_mode,
    test_keys,
)

OUTPUT = THESIS / "notes" / "llmrouterbench_table11_check.json"
E03_SPLITS = THESIS / "experiments" / "03_benchmark_informed" / "artifacts" / "per_query_scores.csv"

# Table 11'in sutun sirasi (makaledeki kisaltma -> benchmark dataset_id).
COLUMNS = [
    ("AIME", "aime"), ("M500.", "math500"), ("MBen.", "mathbench"),
    ("MBPP", "mbpp"), ("HE.", "humaneval"), ("LCB.", "livecodebench"),
    ("KOR.", "korbench"), ("K&K.", "kandk"), ("BBH", "bbh"),
    ("MP.", "mmlupro"), ("GPQA", "gpqa"), ("FQA.", "finqa"), ("MQA.", "medqa"),
    ("Emory.", "emorynlp"), ("MELD", "meld"),
]

# Makalenin Table 9'undaki veri kumesi boyutlari (toplam 11.480).
PAPER_TABLE9_SIZE = {
    "aime": 60, "math500": 500, "mathbench": 150, "mbpp": 974, "humaneval": 164,
    "livecodebench": 1055, "korbench": 1250, "kandk": 700, "bbh": 1080,
    "mmlupro": 1000, "gpqa": 198, "finqa": 1147, "medqa": 1273, "emorynlp": 697,
    "meld": 1232,
}

# Table 7: makaledeki kisaltma -> benchmark model adi.
ABBREV = {
    "DH-Llama3-it": "DeepHermes-3-Llama-3-8B-Preview",
    "DS-Qwen3": "DeepSeek-R1-0528-Qwen3-8B",
    "DS-Qwen": "DeepSeek-R1-Distill-Qwen-7B",
    "Fin-R1": "Fin-R1",
    "GLM-Z1": "GLM-Z1-9B-0414",
    "Intern-S1-mini": "Intern-S1-mini",
    "Llama-3.1-it": "Llama-3.1-8B-Instruct",
    "UltraMedical": "Llama-3.1-8B-UltraMedical",
    "Llama-Nemo": "Llama-3.1-Nemotron-Nano-8B-v1",
    "MiMo-RL": "MiMo-7B-RL-0530",
    "MiniCPM": "MiniCPM4.1-8B",
    "NVIDIA-Nemo": "NVIDIA-Nemotron-Nano-9B-v2",
    "OpenThinker": "OpenThinker3-7B",
    "Qwen-Coder": "Qwen2.5-Coder-7B-Instruct",
    "Qwen3-8B": "Qwen3-8B",
    "Cogito-v1": "cogito-v1-preview-llama-8B",
    "Gemma-2-it": "gemma-2-9b-it",
    "Glm-4-chat": "glm-4-9b-chat",
    "Granite-3.3-it": "granite-3.3-8b-instruct",
    "Internlm3-it": "internlm3-8b-instruct",
}

# Table 11 (15 veri kumesi + Avg), yuzde.
PAPER_TABLE11 = {
    "DH-Llama3-it": [0.00, 28.00, 38.22, 54.74, 51.60, 12.81, 32.73, 15.45, 51.11, 36.53, 31.00, 50.87, 57.17, 38.53, 48.16, 36.46],
    "DS-Qwen3": [76.67, 94.67, 92.00, 36.86, 25.60, 64.35, 55.88, 60.19, 89.07, 71.27, 59.33, 70.56, 79.90, 38.53, 50.97, 64.39],
    "DS-Qwen": [40.00, 87.87, 88.00, 53.65, 42.40, 40.95, 44.12, 50.33, 69.51, 47.60, 34.33, 64.05, 34.55, 29.35, 33.62, 50.69],
    "Fin-R1": [15.56, 75.33, 66.67, 68.81, 76.40, 7.51, 33.69, 18.29, 61.91, 48.93, 26.33, 68.58, 61.73, 36.81, 51.46, 47.87],
    "GLM-Z1": [62.22, 95.60, 94.22, 61.57, 60.80, 60.13, 53.48, 48.15, 83.83, 66.33, 53.67, 68.41, 70.26, 34.13, 44.43, 63.82],
    "Intern-S1-mini": [78.89, 91.20, 63.56, 45.87, 42.00, 25.24, 58.27, 79.34, 84.07, 54.80, 44.00, 70.96, 68.27, 37.19, 49.78, 59.56],
    "Llama-3.1-it": [8.89, 49.47, 44.44, 61.84, 61.60, 17.03, 23.95, 13.46, 60.56, 48.67, 25.00, 53.60, 67.33, 33.75, 46.86, 41.10],
    "UltraMedical": [0.00, 41.20, 25.33, 54.74, 52.40, 12.68, 14.37, 14.88, 41.42, 41.47, 26.00, 54.36, 69.63, 33.65, 42.27, 34.96],
    "Llama-Nemo": [46.67, 90.53, 47.11, 61.64, 60.40, 44.98, 30.28, 23.03, 26.98, 41.27, 34.00, 30.84, 40.63, 29.92, 38.22, 43.10],
    "MiMo-RL": [0.00, 24.67, 12.89, 57.06, 50.40, 5.99, 30.01, 2.65, 32.84, 20.73, 4.00, 17.19, 30.31, 28.11, 39.08, 23.73],
    "MiniCPM": [71.11, 93.60, 95.56, 34.81, 30.80, 61.96, 30.01, 60.28, 87.78, 69.13, 51.33, 67.71, 65.86, 32.98, 50.81, 60.25],
    "NVIDIA-Nemo": [71.11, 93.60, 95.56, 43.62, 46.80, 64.73, 56.15, 70.62, 87.22, 69.13, 50.33, 71.20, 74.03, 38.53, 46.22, 65.26],
    "OpenThinker": [40.00, 85.33, 63.56, 12.29, 8.00, 43.28, 11.28, 17.16, 44.57, 42.20, 28.33, 61.44, 53.25, 24.00, 32.49, 37.81],
    "Qwen-Coder": [4.44, 64.80, 66.67, 75.49, 76.40, 27.63, 34.91, 20.76, 59.14, 44.47, 34.67, 63.47, 49.27, 39.10, 51.73, 47.50],
    "Qwen3-8B": [73.33, 93.47, 92.89, 53.92, 58.40, 67.57, 54.28, 75.36, 83.83, 67.73, 54.00, 74.51, 77.80, 39.58, 53.51, 68.01],
    "Cogito-v1": [0.00, 50.00, 53.33, 51.81, 69.20, 15.90, 42.68, 23.41, 71.23, 57.80, 38.67, 63.36, 64.97, 38.82, 54.05, 46.35],
    "Gemma-2-it": [2.22, 46.27, 52.44, 61.77, 67.20, 16.85, 35.92, 9.19, 62.84, 53.67, 28.00, 65.91, 64.29, 39.58, 51.24, 43.83],
    "Glm-4-chat": [3.33, 48.00, 47.56, 64.30, 72.00, 16.72, 37.41, 13.18, 48.02, 46.60, 25.67, 57.32, 60.99, 38.53, 55.78, 42.36],
    "Granite-3.3-it": [10.00, 68.40, 57.33, 36.11, 48.80, 13.12, 33.37, 21.90, 30.37, 44.13, 31.00, 62.02, 60.73, 36.33, 49.51, 40.21],
    "Internlm3-it": [8.89, 69.87, 56.44, 60.61, 62.40, 20.82, 34.06, 26.16, 63.21, 56.00, 33.00, 61.85, 66.75, 36.52, 50.05, 47.11],
    "Dataset Oracle": [78.89, 95.60, 95.56, 75.49, 76.40, 67.57, 58.27, 79.34, 89.07, 71.27, 59.33, 74.51, 79.90, 39.58, 55.78, 73.10],
    "Oracle": [87.78, 98.67, 100.00, 93.65, 96.80, 79.68, 77.43, 99.91, 99.32, 93.93, 97.00, 88.21, 98.06, 76.48, 87.62, 91.64],
    "Random Router": [15.56, 70.67, 68.44, 54.06, 58.40, 34.51, 36.94, 35.55, 61.42, 51.47, 43.33, 58.13, 59.95, 35.85, 47.51, 48.79],
}

# Table 11'in yonlendirici satirlari (yalniz makalenin ic tutarlilik denetimi icin; bu repoda
# yeniden uretilmedi).
PAPER_ROUTERS = {
    "RouterDC": [80.00, 89.47, 57.78, 63.00, 69.60, 49.72, 48.21, 76.87, 71.67, 55.80, 33.34, 66.84, 66.33, 39.71, 51.57, 61.33],
    "EmbedLLM": [81.11, 94.67, 93.78, 69.42, 73.20, 64.16, 57.76, 77.35, 88.03, 69.20, 63.00, 71.11, 75.81, 38.37, 51.62, 71.24],
    "GraphRouter": [77.78, 92.93, 93.78, 66.62, 74.00, 65.49, 58.83, 80.76, 85.74, 66.73, 53.33, 73.10, 74.66, 39.23, 51.30, 70.29],
    "Model-SAT": [70.00, 93.87, 93.34, 73.11, 76.40, 67.26, 61.07, 79.24, 89.75, 70.00, 61.33, 73.33, 79.32, 38.09, 52.11, 71.88],
    "Avengers": [71.11, 93.20, 94.22, 76.04, 75.20, 65.17, 61.49, 77.25, 90.31, 70.00, 59.33, 73.98, 79.42, 37.80, 54.54, 71.94],
}

# Tablodaki sayilar iki ondalikla yuvarlanmis; ayni deger en fazla 0,005 farkla cikar.
TOLERANCE = 0.005 + 1e-9
# Avg denetimi: 15 yuvarlanmis hucrenin ortalamasi ve yuvarlanmis Avg, her biri en fazla 0,005 sapar.
AVG_TOLERANCE = 0.01 + 1e-9


def per_dataset(values, datasets):
    return pd.Series(values).groupby(np.asarray(datasets)).mean()


def git_state():
    # Git durumu calismanin basinda okunur (E05'ten beri kural).
    def run(*args):
        return subprocess.run(["git", *args], cwd=THESIS, capture_output=True, text=True).stdout.strip()

    return {"commit": run("rev-parse", "HEAD"), "dirty": bool(run("status", "--porcelain", "--untracked-files=no")),
            "untracked": run("status", "--porcelain", "--untracked-files=all").count("??"),
            "submodule_llmrouterbench": run("-C", "../external/LLMRouterBench", "rev-parse", "HEAD")}


def main():
    require_utf8_mode("check_llmrouterbench_table11.py")
    started = datetime.now().astimezone().isoformat(timespec="seconds")
    git = git_state()
    models = candidate_models()
    if sorted(ABBREV.values()) != models:
        raise ValueError("Table 7 aday listesi config'teki 20 modelle ayni degil")

    loader, records = load_records()
    frame = build_routing_frame(records, models)

    counts = frame.groupby("dataset_id").size()
    unique_prompts = frame.groupby("dataset_id")["prompt"].nunique()
    sizes = {
        d: {"ours_queries": int(counts.get(d, 0)), "ours_unique_prompts": int(unique_prompts.get(d, 0)),
            "paper_table9": PAPER_TABLE9_SIZE[d]}
        for _, d in COLUMNS
    }

    saved = pd.read_csv(E03_SPLITS, usecols=["seed", *KEY])

    S = frame[models].to_numpy(dtype=float)
    keys = pd.MultiIndex.from_frame(frame[KEY])
    per_seed_model = {}
    per_seed_oracle = {}
    per_seed_dataset_oracle = {}
    per_seed_random_expected = {}
    split_info = {}
    for seed in SPLIT_SEEDS:
        test = test_keys(loader, records, seed)
        mask = keys.isin(pd.MultiIndex.from_tuples(sorted(test)))
        e03 = set(map(tuple, saved.loc[saved.seed == seed, KEY].itertuples(index=False, name=None)))
        split_info[str(seed)] = {"test_queries": int(mask.sum()), "same_as_e03_saved_split": e03 == test}
        sub = S[mask]
        datasets = frame.loc[mask, "dataset_id"].to_numpy()
        per_seed_model[seed] = pd.DataFrame({m: per_dataset(sub[:, j], datasets) for j, m in enumerate(models)})
        per_seed_oracle[seed] = per_dataset(sub.max(axis=1), datasets)
        per_seed_dataset_oracle[seed] = per_seed_model[seed].max(axis=1)
        per_seed_random_expected[seed] = per_dataset(sub.mean(axis=1), datasets)

    model_mean = sum(per_seed_model.values()) / len(SPLIT_SEEDS)  # veri kumesi x model
    oracle_mean = sum(per_seed_oracle.values()) / len(SPLIT_SEEDS)
    ours_dataset_oracle = sum(per_seed_dataset_oracle.values()) / len(SPLIT_SEEDS)
    random_expected = sum(per_seed_random_expected.values()) / len(SPLIT_SEEDS)
    paper_style_dataset_oracle = model_mean.max(axis=1)

    order = [d for _, d in COLUMNS]
    rows = {}
    max_diff = 0.0
    outside = []
    for abbrev, name in ABBREV.items():
        ours = [100 * model_mean.loc[d, name] for d in order]
        ours.append(float(np.mean(ours)))
        diff = [abs(a - b) for a, b in zip(ours, PAPER_TABLE11[abbrev])]
        max_diff = max(max_diff, max(diff[:-1]))
        outside += [{"model": abbrev, "column": col, "ours": round(ours[i], 4), "paper": PAPER_TABLE11[abbrev][i]}
                    for i, (col, _) in enumerate(COLUMNS) if diff[i] > TOLERANCE]
        rows[abbrev] = {"ours": [round(x, 4) for x in ours], "paper": PAPER_TABLE11[abbrev],
                        "max_abs_diff_datasets": round(max(diff[:-1]), 4), "abs_diff_avg": round(diff[-1], 4)}

    def summary_row(series, label):
        ours = [100 * series.loc[d] for d in order]
        ours.append(float(np.mean(ours)))
        paper = PAPER_TABLE11.get(label)
        out = {"ours": [round(x, 4) for x in ours]}
        if paper:
            diff = [abs(a - b) for a, b in zip(ours, paper)]
            out.update({"paper": paper, "max_abs_diff_datasets": round(max(diff[:-1]), 4),
                        "abs_diff_avg": round(diff[-1], 4)})
        return out

    result = {
        "source": "arXiv:2601.07206v1, Appendix Table 11 (PDF p. 18), accessed 2026-11-24",
        "started": started,
        "git": git,
        "protocol": {"split": "split_by_dataset_then_prompt", "train_ratio": TRAIN_RATIO, "seeds": SPLIT_SEEDS},
        "columns": [c for c, _ in COLUMNS] + ["Avg"],
        "total_queries_ours": int(len(frame)),
        "total_queries_paper_table9": sum(PAPER_TABLE9_SIZE.values()),
        "dataset_sizes": sizes,
        "splits": split_info,
        "tolerance": TOLERANCE,
        "models": rows,
        "models_max_abs_diff_datasets": round(max_diff, 4),
        "models_all_within_tolerance": bool(max_diff <= TOLERANCE),
        "model_cells_compared": len(ABBREV) * len(COLUMNS),
        "model_cells_outside_tolerance": outside,
        "oracle": summary_row(oracle_mean, "Oracle"),
        "dataset_oracle_paper_definition": summary_row(paper_style_dataset_oracle, "Dataset Oracle"),
        "dataset_oracle_ours_per_seed": summary_row(ours_dataset_oracle, None),
        # Makalenin Random Router'i orneklenmis tek bir rastgele secimdir; bizimki beklenen degerdir.
        "random_expected_ours": summary_row(random_expected, None),
        "random_router_paper": {"paper": PAPER_TABLE11["Random Router"]},
        # Makalenin kendi ic tutarliligi: her satirda 15 hucrenin ortalamasi ile basilan Avg.
        "paper_avg_column_check": {
            label: {"mean_of_15": round(float(np.mean(v[:15])), 4), "printed_avg": v[15],
                    "consistent": bool(abs(np.mean(v[:15]) - v[15]) <= AVG_TOLERANCE)}
            for label, v in {**PAPER_TABLE11, **PAPER_ROUTERS}.items()
        },
    }

    OUTPUT.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("Toplam sorgu (bizim / Table 9):", result["total_queries_ours"], "/", result["total_queries_paper_table9"])
    for d, s in sizes.items():
        if s["ours_queries"] != s["paper_table9"]:
            print("  boyut farki:", d, s)
    print("Bolmeler E03'un kayitli bolmeleriyle ayni:", {k: v["same_as_e03_saved_split"] for k, v in split_info.items()})
    print("20 model x 15 veri kumesi, en buyuk mutlak fark:", result["models_max_abs_diff_datasets"],
          "(tolerans", TOLERANCE, ")")
    print("Tolerans disindaki hucreler:", outside)
    for abbrev, r in rows.items():
        print(f"  {abbrev:15s} bizim Avg {r['ours'][-1]:.2f}  makale {r['paper'][-1]:.2f}  "
              f"en buyuk fark {r['max_abs_diff_datasets']:.4f}")
    for label in ("oracle", "dataset_oracle_paper_definition", "dataset_oracle_ours_per_seed", "random_expected_ours"):
        r = result[label]
        extra = f"  makale {r['paper'][-1]:.2f}  en buyuk fark {r['max_abs_diff_datasets']:.4f}" if "paper" in r else ""
        print(f"  {label:32s} bizim Avg {r['ours'][-1]:.2f}{extra}")
    print("Makalede Avg sutunu 15 hucrenin ortalamasiyla tutarsiz satirlar:",
          {k: v for k, v in result["paper_avg_column_check"].items() if not v["consistent"]})
    print("Yazildi:", OUTPUT)


if __name__ == "__main__":
    main()
