"""Export flat, machine-readable result files (``results/``) recomputed from the per-query records."""

from __future__ import annotations

import csv
from pathlib import Path

from . import data as D
from . import records as R
from .metrics import gain_at_b, gap_at_o

DESCRIPTION = {
    "random_expected": "Random choice, expected value (mean of the 20 candidates' outcomes)",
    "best_outer": "Best Single: candidate with the highest training-split accuracy (Qwen3-8B in every split)",
    "best_fit": "Best Single chosen on the ~85% fitting partition (used by the fallback)",
    "knn_prefix": "E05 TF-IDF kNN, k=32, first 423 tokens",
    "knn_headtail": "E05 TF-IDF kNN, k=32, head+tail 423-token view",
    "e05_hybrid": "E05 hybrid: kNN + category x difficulty table",
    "E06_A_raw": "E06-A frozen encoder + success head (laptop GPU)", "E06_B_raw": "E06-B LoRA r=8 + head (laptop GPU)",
    "E06_A_gate": "E06-A with Best-Single fallback", "E06_B_gate": "E06-B with Best-Single fallback",
    "F423_raw": "E07 F423 frozen, 423-token view", "F423_gate": "F423 with fallback",
    "Ffull_raw": "E07 Ffull frozen, full input", "Ffull_gate": "Ffull with fallback",
    "D423_raw": "E07-A (= D423): full fine-tuning, 423-token view", "D423_gate": "E07-A with fallback",
    "Dfull_raw": "E07 Dfull: full fine-tuning, full input", "Dfull_gate": "Dfull with fallback",
    "E07B": "E07-B: E07-A blended with TF-IDF kNN (weight on inner validation)",
    "oracle": "per-query Oracle", "dataset_oracle_split": "Dataset Oracle chosen within each split (hindsight)",
    "fair_avengers": "E08 fair arm: Avengers", "fair_embedllm": "E08 fair arm: EmbedLLM",
    "fair_graphrouter": "E08 fair arm: GraphRouter (receives the dataset task description)",
    "ctrl_gte_knn": "E08 control: kNN on frozen gte-Qwen2-7B embeddings",
    "ctrl_gte_head": "E08 control: E06-style success head on frozen gte embeddings",
    "rep_avengers:routed": "E08 replication: Avengers (published settings)",
    "rep_embedllm_d1024:peak": "E08 replication: EmbedLLM, best test epoch (published selection)",
    "rep_embedllm_d1024:last": "E08 replication: EmbedLLM, last epoch",
    "rep_embedllm_d1024:peak_noisefree": "EmbedLLM best epoch, evaluated without training-time input noise",
    "rep_embedllm_d1024:last_noisefree": "EmbedLLM last epoch, evaluated without training-time input noise",
    "rep_graphrouter:peak": "E08 replication: GraphRouter, best test checkpoint (published selection)",
    "rep_graphrouter:last": "E08 replication: GraphRouter, last epoch",
}


def _w(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    return path


def write_all(root: Path | None = None) -> list[Path]:
    root = root or (R.ROOT / "results")
    bs = D.official("best_outer")["per_dataset"]
    orc = D.official("oracle")["per_dataset"]
    agg, per_split, per_ds, transfer = [], [], [], []
    for label, desc in DESCRIPTION.items():
        m = D.split_metrics(label)
        if all(s in m for s in R.OFFICIAL):
            o = D.official(label)
            agg.append({"method": label, "description": desc,
                        "dataset_avg_mean_pct": f"{100 * o['dataset_avg_mean']:.4f}",
                        "dataset_avg_sd_pct": f"{100 * o['dataset_avg_sd']:.4f}",
                        "sample_avg_mean_pct": f"{100 * o['sample_avg_mean']:.4f}",
                        "sample_avg_sd_pct": f"{100 * o['sample_avg_sd']:.4f}",
                        "gain_at_b_pct": f"{100 * gain_at_b(o['per_dataset'], bs, R.DATASETS):.4f}",
                        "gap_at_o_pct": f"{100 * gap_at_o(o['per_dataset'], orc, R.DATASETS):.4f}"})
            for d in R.DATASETS:
                per_ds.append({"method": label, "dataset": d, "five_split_mean_pct": f"{100 * o['per_dataset'][d]:.4f}"})
        for s, v in m.items():
            row = {"method": label, "split": s, "n_test": v["n"], "correct": f"{v['correct']:.4g}",
                   "sample_avg_pct": f"{100 * v['sample_avg']:.4f}", "dataset_avg_pct": f"{100 * v['dataset_avg']:.4f}"}
            (transfer if s in R.TRANSFER else per_split).append(row)
    do = D.dataset_oracle_paper_definition()
    for d in R.DATASETS:
        per_ds.append({"method": "dataset_oracle_llmrouterbench_definition", "dataset": d,
                       "five_split_mean_pct": f"{100 * do[d]:.4f}"})
    return [_w(root / "aggregate/official_split_means.csv", agg),
            _w(root / "per_split/split_metrics.csv", per_split),
            _w(root / "per_dataset/five_split_per_dataset_accuracy.csv", per_ds),
            _w(root / "transfer/transfer_accuracy.csv", transfer)]
