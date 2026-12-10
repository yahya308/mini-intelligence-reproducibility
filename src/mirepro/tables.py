"""Regenerate the manuscript's result tables from the recorded per-query outputs.

Outputs (``tables/``): Markdown for reading, CSV for machine use, and LaTeX ``tabular`` bodies in the manuscript's
row order. Table numbers may change in the final manuscript; the files are therefore named by content:

* main_results           main comparison (Dataset-Avg, Sample-Avg, Gain@B, Gap@O)
* preregistered_contrasts preregistered contrasts and their split counts
* e08_replication        E08 replication arm vs the published values
* e08_fair_contrasts     E07-A minus each matched router/control (fair arm)
* transfer               held-out LiveCodeBench and ARC-Challenge accuracy
* per_dataset            five-split mean accuracy per dataset
* information_ladder     staged experiment E01-E07
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from . import data as D
from . import records as R
from .metrics import gain_at_b, gap_at_o

PUBLISHED = [("RouterDC", 0.6133, True), ("GraphRouter", 0.7029, True), ("EmbedLLM", 0.7124, True),
             ("MODEL-SAT", 0.7188, True), ("Avengers", 0.7194, False)]  # (name, Dataset-Avg, peak-on-test dagger)

MAIN_ROWS = [
    ("Reference points", [("Random (expected value)", "random_expected"), ("Best Single (Qwen3-8B)", "best_outer")]),
    ("E08 fair arm and controls", [("Avengers", "fair_avengers"), ("EmbedLLM", "fair_embedllm"),
                                   ("GraphRouter (receives task description)", "fair_graphrouter"),
                                   ("gte-kNN (control)", "ctrl_gte_knn"), ("gte + success head (control)", "ctrl_gte_head")]),
    ("Our routers", [("TF-IDF kNN, k=32 (E05)", "knn_prefix"), ("Frozen encoder (E06-A, laptop GPU)", "E06_A_raw"),
                     ("LoRA r=8 (E06-B, laptop GPU)", "E06_B_raw"), ("Frozen, 423 tokens (F423)", "F423_raw"),
                     ("Frozen, full input (Ffull)", "Ffull_raw"), ("Fine-tuned, full (Dfull)", "Dfull_raw"),
                     ("Fine-tuned, 423 (E07-A)", "D423_raw"), ("kNN blend (E07-B)", "E07B")]),
]


def _w_csv(path: Path, rows: list[dict]):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def _w_md(path: Path, title: str, note: str, header: list[str], rows: list[list]):
    lines = [f"# {title}", "", note, "", "| " + " | ".join(header) + " |",
             "|" + "|".join(["---"] + ["---:"] * (len(header) - 1)) + "|"]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def f2(x):
    return "" if x is None else f"{100 * x:.2f}"


def main_results():
    bs = D.official("best_outer")["per_dataset"]
    orc = D.official("oracle")["per_dataset"]
    out = []
    for group, rows in MAIN_ROWS:
        for name, label in rows:
            o = D.official(label)
            out.append({"group": group, "router": name, "dataset_avg": f2(o["dataset_avg_mean"]),
                        "dataset_sd": "" if label == "random_expected" else f2(o["dataset_avg_sd"]),
                        "sample_avg": f2(o["sample_avg_mean"]), "sample_sd": f2(o["sample_avg_sd"]),
                        "gain_at_b_pct": f2(gain_at_b(o["per_dataset"], bs, R.DATASETS)),
                        "gap_at_o_pct": f2(gap_at_o(o["per_dataset"], orc, R.DATASETS)), "source": label})
    for name, v, dagger in PUBLISHED:
        out.insert(2 + PUBLISHED.index((name, v, dagger)), {
            "group": "Published reference scores (Li et al., unpaired)", "router": name + (" (peak on test set)" if dagger else ""),
            "dataset_avg": f"{100 * v:.2f}", "dataset_sd": "", "sample_avg": "", "sample_sd": "", "gain_at_b_pct": "",
            "gap_at_o_pct": "", "source": "published (LLMRouterBench Table 11 arXiv v1 / Table 13 Findings)"})
    do = D.dataset_oracle_paper_definition()
    out.append({"group": "Oracle references", "router": "Dataset Oracle (LLMRouterBench definition)",
                "dataset_avg": f2(np.mean(list(do.values()))), "dataset_sd": "", "sample_avg": "", "sample_sd": "",
                "gain_at_b_pct": f2(gain_at_b(do, bs, R.DATASETS)), "gap_at_o_pct": f2(gap_at_o(do, orc, R.DATASETS)),
                "source": "outcome matrix (per dataset: best five-split mean)"})
    o = D.official("oracle")
    out.append({"group": "Oracle references", "router": "Oracle (per query)", "dataset_avg": f2(o["dataset_avg_mean"]),
                "dataset_sd": f2(o["dataset_avg_sd"]), "sample_avg": f2(o["sample_avg_mean"]),
                "sample_sd": f2(o["sample_avg_sd"]), "gain_at_b_pct": f2(gain_at_b(o["per_dataset"], bs, R.DATASETS)),
                "gap_at_o_pct": f2(gap_at_o(o["per_dataset"], orc, R.DATASETS)), "source": "oracle"})
    return out


def transfer():
    rows = [("Best Single (Qwen3-8B)", "best_outer"), ("TF-IDF kNN (E05)", "E07B_knn_prefix"),
            ("F423 (frozen, 423)", "F423_raw"), ("Ffull (frozen, full)", "Ffull_raw"),
            ("E07-A (full FT, 423)", "D423_raw"), ("Dfull (full FT, full)", "Dfull_raw"),
            ("Dfull + Best-Single fallback", "Dfull_gate"), ("E07-B (kNN blend)", "E07B"),
            ("Avengers, re-run (fair arm)", "fair_avengers"), ("gte-kNN (control)", "ctrl_gte_knn"),
            ("gte + success head (control)", "ctrl_gte_head")]
    out = []
    for name, label in rows:
        m = D.split_metrics(label)
        lcb, arc = m.get("livecodebench"), m.get("arcc")
        out.append({"router": name, "livecodebench_pct": f2(lcb["sample_avg"]) if lcb else "",
                    "livecodebench_correct": int(lcb["correct"]) if lcb else "", "livecodebench_n": lcb["n"] if lcb else "",
                    "arc_challenge_pct": f2(arc["sample_avg"]) if arc else "",
                    "arc_challenge_correct": int(arc["correct"]) if arc else "", "arc_challenge_n": arc["n"] if arc else "",
                    "source": label})
    out.append({"router": "EmbedLLM, GraphRouter", "livecodebench_pct": "not run", "livecodebench_correct": "",
                "livecodebench_n": "", "arc_challenge_pct": "not run", "arc_challenge_correct": "", "arc_challenge_n": "",
                "source": "cut before any run by E08 Değişiklik 1"})
    return out


def per_dataset():
    labels = [("Best Single (Qwen3-8B)", "best_outer"), ("E07-A", "D423_raw"), ("Avengers (fair)", "fair_avengers"),
              ("EmbedLLM (fair)", "fair_embedllm"), ("GraphRouter (fair)", "fair_graphrouter"),
              ("gte-kNN", "ctrl_gte_knn"), ("gte + head", "ctrl_gte_head"), ("Random (expected)", "random_expected"),
              ("Oracle (per query)", "oracle")]
    do = D.dataset_oracle_paper_definition()
    out = []
    for d in R.DATASETS:
        row = {"dataset": R.DATASET_LABEL[d], "dataset_id": d}
        for name, label in labels:
            row[name] = f2(D.official(label)["per_dataset"][d])
        row["Dataset Oracle (LLMRouterBench def.)"] = f2(do[d])
        out.append(row)
    return out


def ladder():
    from .paper_values import _e03_col_official, e05_means
    rows = []
    for stage, col in [("E01", "e01_strict_zero_shot"), ("E02a", "e02a_recorded"), ("E03", "e03_123_soft_gated")]:
        (sm, ss), (dm, dsd) = _e03_col_official(col)
        rows.append((stage, sm, ss, dm, dsd, f"thesis/experiments/03_benchmark_informed/artifacts/per_query_scores.csv :: {col}"))
    from .metrics import dataset_avg, mean_sd
    s5, d5 = [], []
    for seed in R.OFFICIAL:
        means, _, ds = e05_means()[seed]
        s5.append(means["D"].mean())
        d5.append(dataset_avg(means["D"], ds))
    rows.append(("E05-D", *mean_sd(s5), *mean_sd(d5), "thesis/experiments/05_difficulty_routing/artifacts/test_routes.csv.gz :: D (mean of 3 option orders)"))
    for stage, label, src in [("kNN", "knn_prefix", "E07 comparison_scores :: knn_prefix (E05 TF-IDF kNN, head view)"),
                              ("E06-A", "E06_A_routes", "thesis/experiments/06_model_success_prediction/artifacts/e06_routes.csv.gz :: A_raw"),
                              ("E07-A", "D423_raw", "thesis/experiments/07_deep_finetune_long_context/artifacts/comparison_scores.csv.gz :: D423_raw")]:
        o = D.official(label)
        rows.append((stage, o["sample_avg_mean"], o["sample_avg_sd"], o["dataset_avg_mean"], o["dataset_avg_sd"], src))
    return [{"stage": r[0], "sample_avg": f2(r[1]), "sample_sd": f2(r[2]), "dataset_avg": f2(r[3]),
             "dataset_sd": f2(r[4]), "source": r[5]} for r in rows]


def e08_replication():
    rep = R.summary("e08")["replication"]
    names = {"rep_avengers": "Avengers", "rep_embedllm_d1024": "EmbedLLM", "rep_graphrouter": "GraphRouter"}
    out = []
    for key, name in names.items():
        r = rep[key]
        c = r["code_prompt_level"]
        last = r.get("code_last_dataset_avg_mean")
        verdict = {"yeniden üretildi": "reproduced", "kısmen": "partly", "üretilemedi": "not reproduced"}.get(
            c["verdict"], c["verdict"])
        out.append({"router": name, "published": f"{r['paper_dataset_avg']:.2f}", "rerun": f"{c['dataset_avg_mean']:.2f}",
                     "delta_pp": f"{c['diff_points']:+.2f}", "last_epoch": f"{last:.2f}" if last is not None else "n/a",
                     "verdict": verdict,
                     "source": f"thesis/experiments/08_baseline_routers/results/summary.json :: replication.{key}"})
    return out


def write_all(outdir: Path | None = None) -> list[Path]:
    from . import statistics as S
    outdir = outdir or (R.ROOT / "tables")
    outdir.mkdir(parents=True, exist_ok=True)
    written = []

    mr = main_results()
    _w_csv(outdir / "main_results.csv", mr)
    _w_md(outdir / "main_results.md", "Main results on the five official splits",
          "Accuracy in %, mean and population SD over the five official splits (seeds 42, 999, 2024, 2025, 3407). "
          "Recomputed from per-query records by `src/mirepro/tables.py`. Published values are unpaired.",
          ["Group", "Router", "Dataset-Avg", "SD", "Sample-Avg", "SD", "Gain@B (%)", "Gap@O (%)"],
          [[r["group"], r["router"], r["dataset_avg"], r["dataset_sd"], r["sample_avg"], r["sample_sd"],
            r["gain_at_b_pct"], r["gap_at_o_pct"]] for r in mr])
    written += [outdir / "main_results.csv", outdir / "main_results.md"]

    st = S.run(write=True)
    pre = st["preregistered"]
    _w_csv(outdir / "preregistered_contrasts.csv", [{k: (f"{v:.2f}" if isinstance(v, float) else v)
                                                     for k, v in r.items() if "split" not in k} for r in pre])
    _w_md(outdir / "preregistered_contrasts.md", "Preregistered and secondary contrasts (five official splits)",
          "Mean paired difference in percentage points; +/- = number of splits whose 95% paired-bootstrap interval "
          "lies above/below zero; robust = at least 3 of 5 splits in one direction. Re-run by `scripts/run_statistics.py`.",
          ["Contrast", "Sample Δ (pp)", "+/-", "robust", "Dataset Δ (pp)", "+/-", "robust"],
          [[r["contrast"], f"{r['sample_mean_pp']:+.2f}", f"{r['sample_ci_above_zero']} / {r['sample_ci_below_zero']}",
            r["sample_robust"], f"{r['dataset_mean_pp']:+.2f}",
            f"{r['dataset_ci_above_zero']} / {r['dataset_ci_below_zero']}", r["dataset_robust"]] for r in pre])
    written += [outdir / "preregistered_contrasts.csv", outdir / "preregistered_contrasts.md"]

    t = transfer()
    _w_csv(outdir / "transfer.csv", t)
    _w_md(outdir / "transfer.md", "Accuracy on held-out datasets",
          "LiveCodeBench: the router is refitted and validated on the other 14 datasets; all 1,055 LiveCodeBench "
          "records are the test set. ARC-Challenge: fitted and validated on the 15 benchmark datasets; 1,172 test records.",
          ["Router", "LiveCodeBench (%)", "correct / n", "ARC-Challenge (%)", "correct / n"],
          [[r["router"], r["livecodebench_pct"], f"{r['livecodebench_correct']} / {r['livecodebench_n']}" if r["livecodebench_n"] else "",
            r["arc_challenge_pct"], f"{r['arc_challenge_correct']} / {r['arc_challenge_n']}" if r["arc_challenge_n"] else ""]
           for r in t])
    written += [outdir / "transfer.csv", outdir / "transfer.md"]

    pdset = per_dataset()
    _w_csv(outdir / "per_dataset.csv", pdset)
    hdr = [k for k in pdset[0] if k != "dataset_id"]
    _w_md(outdir / "per_dataset.md", "Five-split mean accuracy per dataset (%)",
          "Recomputed from per-query records; Dataset Oracle = per dataset the candidate with the best five-split mean.",
          hdr, [[r[k] for k in hdr] for r in pdset])
    written += [outdir / "per_dataset.csv", outdir / "per_dataset.md"]

    lad = ladder()
    _w_csv(outdir / "information_ladder.csv", lad)
    _w_md(outdir / "information_ladder.md", "Staged experiment E01-E07 (five official splits)",
          "Mean and population SD (%); recomputed from each stage's per-query records.",
          ["Stage", "Sample-Avg", "SD", "Dataset-Avg", "SD", "Per-query source"],
          [[r["stage"], r["sample_avg"], r["sample_sd"], r["dataset_avg"], r["dataset_sd"], r["source"]] for r in lad])
    written += [outdir / "information_ladder.csv", outdir / "information_ladder.md"]

    rep = e08_replication()
    _w_csv(outdir / "e08_replication.csv", rep)
    _w_md(outdir / "e08_replication.md", "E08 replication arm (prompt-level metric computed by each baseline's own code)",
          "Five-seed Dataset-Avg (%) under the published settings and test-set selection; verdict: <=1.0 point reproduced, "
          "1-2 partly, >2 not reproduced (preregistered). Published values: LLMRouterBench Table 11 (arXiv v1) / Table 13 (Findings).",
          ["Router", "Published", "Re-run", "Δ (pp)", "Last epoch", "Verdict"],
          [[r["router"], r["published"], r["rerun"], r["delta_pp"], r["last_epoch"], r["verdict"]] for r in rep])
    written += [outdir / "e08_replication.csv", outdir / "e08_replication.md"]

    fair = [r for r in pre if r["source_summary"] == "e08" and r["pair"].startswith("E07A-")]
    _w_md(outdir / "e08_fair_contrasts.md", "E07-A minus each matched router (E08 fair arm and controls)",
          "Primary E08 metric: Dataset-Avg. Paired 95% intervals per split; robust = >= 3 of 5 splits in one direction.",
          ["Contrast", "Dataset Δ (pp)", "+/-", "robust", "Sample Δ (pp)", "+/-", "robust"],
          [[r["contrast"], f"{r['dataset_mean_pp']:+.2f}", f"{r['dataset_ci_above_zero']} / {r['dataset_ci_below_zero']}",
            r["dataset_robust"], f"{r['sample_mean_pp']:+.2f}", f"{r['sample_ci_above_zero']} / {r['sample_ci_below_zero']}",
            r["sample_robust"]] for r in fair])
    written.append(outdir / "e08_fair_contrasts.md")
    return written
