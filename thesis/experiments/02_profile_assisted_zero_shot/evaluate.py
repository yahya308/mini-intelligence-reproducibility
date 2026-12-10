"""E02 puanlama (CPU): E01, E02a ve E02b'yi ayni sorgularda karsilastirir.

GPU gerektirmez; run.py ciktilarini (artifacts/) ve benchmark skorlarini kullanir.

Kullanim:
  python -X utf8 evaluate.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

EXPERIMENT_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXPERIMENT_DIR.parents[2]

sys.path.insert(0, str(REPO_ROOT / "thesis"))

from shared.benchmark import (
    KEY,
    SPLIT_SEEDS,
    TRAIN_RATIO,
    build_routing_frame,
    candidate_models,
    load_records,
    require_utf8_mode,
    test_keys,
)

require_utf8_mode("evaluate.py")

from e02_design import ORDER_SEEDS, load_profiles, profile_candidates

E01_PER_QUERY = (
    REPO_ROOT / "thesis" / "experiments" / "01_strict_zero_shot"
    / "artifacts" / "per_query.csv"
)
ARTIFACTS_DIR = EXPERIMENT_DIR / "artifacts"
RESULTS_DIR = EXPERIMENT_DIR / "results"

BOOTSTRAP_SAMPLES = 2000
BOOTSTRAP_SEED = 0

# Yalnizca analiz icin: dataset'in beklenen gorev turu. Laya'ya verilmez.
# E02a'nin tur tahminini ve "tur kusursuz bilinseydi" tavanini olcmek icin.
DATASET_TASK_TYPE = {
    "aime": "math",
    "math500": "math",
    "mathbench": "math",
    "humaneval": "code",
    "mbpp": "code",
    "livecodebench": "code",
    "medqa": "medical",
    "finqa": "finance",
    "gpqa": "science",
    "kandk": "logic",
    "korbench": "logic",
    "bbh": "logic",
    "emorynlp": "emotion",
    "meld": "emotion",
    "mmlupro": "general",
}


# ============================================================
# YARDIMCILAR
# ============================================================

def expected_scores(S, model_index, candidate_lists):
    """Her sorgu icin aday modellerden esit olasilikla secimin beklenen skoru."""
    out = np.empty(len(S))

    for i, candidates in enumerate(candidate_lists):
        out[i] = S[i, [model_index[m] for m in candidates]].mean()

    return out


def subset_metrics(frame, S, models, methods, mask):
    datasets = frame.loc[mask, "dataset_id"].to_numpy()
    sub = S[mask]

    def dataset_avg(values):
        return float(pd.Series(values).groupby(datasets).mean().mean())

    model_means = sub.mean(axis=0)
    best = int(model_means.argmax())

    dataset_oracle = np.empty(mask.sum())
    for d in np.unique(datasets):
        rows = datasets == d
        dataset_oracle[rows] = sub[rows, sub[rows].mean(axis=0).argmax()]

    references = {
        "random_expected": sub.mean(axis=1),
        "best_single": sub[:, best],
        "dataset_oracle": dataset_oracle,
        "query_oracle": sub.max(axis=1),
    }

    result = {
        "queries": int(mask.sum()),
        "best_single_model": models[best],
    }

    for name, values in {**{k: v[mask] for k, v in methods.items()}, **references}.items():
        result[name] = {
            "sample_avg": float(values.mean()),
            "dataset_avg": dataset_avg(values),
        }

    return result


def paired_bootstrap(a, b):
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    diff = a - b
    means = [
        diff[rng.integers(0, len(diff), len(diff))].mean()
        for _ in range(BOOTSTRAP_SAMPLES)
    ]
    low, high = np.percentile(means, [2.5, 97.5])

    return {"mean": float(diff.mean()), "ci95": [float(low), float(high)]}


def pct(x):
    return f"{x * 100:.2f}"


def markdown_table(headers, rows):
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(["---"] + ["---:"] * (len(headers) - 1)) + "|",
    ]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]

    return "\n".join(lines)


# ============================================================
# MAIN
# ============================================================

def main():
    models = candidate_models()
    profiles = load_profiles()
    model_index = {m: i for i, m in enumerate(models)}

    print("LLMRouterBench yukleniyor...", flush=True)
    loader, records = load_records()
    frame = build_routing_frame(records, models).drop(columns=["prompt"])
    S = frame[models].to_numpy()

    def aligned(path):
        df = pd.read_csv(path)
        merged = frame[KEY].merge(df, on=KEY, how="left", validate="one_to_one")
        if len(merged) != len(frame) or merged.isna().any().any():
            raise RuntimeError(f"{path.name} sorgulari benchmark ile eslesmiyor")
        return merged

    # ---------------- E01 (referans) ----------------
    e01 = aligned(E01_PER_QUERY)
    e01_scores = S[np.arange(len(S)), e01["laya_model"].map(model_index).to_numpy()]

    if not np.allclose(e01_scores, e01["laya_score"].to_numpy()):
        raise RuntimeError("E01 skorlari benchmark skorlariyla tutmuyor")

    # ---------------- E02a ----------------
    e02a = aligned(ARTIFACTS_DIR / "e02a_per_query.csv")
    table = profile_candidates(profiles, models)

    order_cols = [f"task_type_o{i}" for i in range(len(ORDER_SEEDS))]
    e02a_orders = {
        col: expected_scores(S, model_index, e02a[col].map(table))
        for col in order_cols
    }
    e02a_scores = np.mean(list(e02a_orders.values()), axis=0)

    oracle_type = frame["dataset_id"].map(DATASET_TASK_TYPE)
    e02a_type_ceiling = expected_scores(S, model_index, oracle_type.map(table))

    # ---------------- E02b ----------------
    e02b = aligned(ARTIFACTS_DIR / "e02b_per_query.csv")
    e02b_scores = S[np.arange(len(S)), e02b["selected_model"].map(model_index).to_numpy()]

    methods = {
        "e01_strict_zero_shot": e01_scores,
        "e02a_task_type_profiles": e02a_scores,
        **{f"e02a_order_{i}": e02a_orders[c] for i, c in enumerate(order_cols)},
        "e02b_per_model_fit": e02b_scores,
        "e02a_type_ceiling": e02a_type_ceiling,
    }

    # ---------------- Tum sorgular + resmi test bolmeleri ----------------
    full_mask = np.ones(len(frame), dtype=bool)
    full = subset_metrics(frame, S, models, methods, full_mask)

    keys = list(frame[KEY].itertuples(index=False, name=None))
    per_seed = {}

    for seed in SPLIT_SEEDS:
        test = test_keys(loader, records, seed)
        mask = np.array([k in test for k in keys])
        per_seed[seed] = subset_metrics(frame, S, models, methods, mask)

    metric_names = [k for k in per_seed[SPLIT_SEEDS[0]] if isinstance(per_seed[SPLIT_SEEDS[0]][k], dict)]
    test_summary = {
        name: {
            "sample_avg_mean": float(np.mean([per_seed[s][name]["sample_avg"] for s in SPLIT_SEEDS])),
            "sample_avg_std": float(np.std([per_seed[s][name]["sample_avg"] for s in SPLIT_SEEDS])),
            "dataset_avg_mean": float(np.mean([per_seed[s][name]["dataset_avg"] for s in SPLIT_SEEDS])),
        }
        for name in metric_names
    }

    best_full = S[:, model_index[full["best_single_model"]]]
    random_full = S.mean(axis=1)

    comparisons = {
        f"{m}_minus_{ref}": paired_bootstrap(methods[m], ref_values)
        for m in ["e02a_task_type_profiles", "e02b_per_model_fit"]
        for ref, ref_values in [
            ("random_expected", random_full),
            ("e01_strict_zero_shot", e01_scores),
            ("best_single", best_full),
        ]
    }

    # ---------------- Dataset bazli (tum sorgular) ----------------
    by_dataset = pd.DataFrame({
        "dataset_id": frame["dataset_id"],
        "e01": e01_scores,
        "e02a": e02a_scores,
        "e02b": e02b_scores,
        "random": random_full,
        "best_single": best_full,
    }).groupby("dataset_id").mean()

    # ---------------- Tani: E02a ----------------
    type_agreement = {
        col: float((e02a[col] == oracle_type).mean()) for col in order_cols
    }
    order_agreement = {
        f"o0_vs_{col}": float((e02a[order_cols[0]] == e02a[col]).mean())
        for col in order_cols[1:]
    }
    type_by_dataset = pd.crosstab(
        frame["dataset_id"], e02a[order_cols[0]], normalize="index"
    )

    # ---------------- Tani: E02b ----------------
    selection = e02b["selected_model"].value_counts().reindex(models, fill_value=0)
    share = selection / len(frame)
    profile_words = pd.Series({m: len(profiles[m]["routing_description"].split()) for m in models})
    tag_counts = pd.Series({m: len(profiles[m]["capability_tags"]) for m in models})
    p_fit = e02b[models]
    max_p = p_fit.max(axis=1)

    e02b_top_by_dataset = (
        pd.crosstab(frame["dataset_id"], e02b["selected_model"], normalize="index")
        .apply(lambda r: f"{r.idxmax()} ({r.max():.0%})", axis=1)
    )

    # ---------------- Kaydet ----------------
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    summary = {
        "protocol": {
            "queries": int(len(frame)),
            "candidate_models": len(models),
            "split": f"split_by_dataset_then_prompt, train_ratio={TRAIN_RATIO}",
            "split_seeds": SPLIT_SEEDS,
            "bootstrap_samples": BOOTSTRAP_SAMPLES,
            "notes": [
                "E02a skoru: 3 secenek sirasinin ortalamasi; aday modeller arasinda esit olasilikli secimin beklenen skoru.",
                "e02a_type_ceiling: tur dataset'ten kusursuz bilinseydi profil tablosunun skoru (yalnizca analiz).",
                "Best Single ve Dataset Oracle her degerlendirme kumesinin kendi icinde secilir (E01 ile ayni tanim).",
            ],
        },
        "test_split_mean_over_seeds": test_summary,
        "test_split_per_seed": {str(s): v for s, v in per_seed.items()},
        "all_queries": full,
        "all_queries_paired_bootstrap": comparisons,
        "all_queries_by_dataset": by_dataset.round(4).to_dict(orient="index"),
        "e02a": {
            "profile_table": table,
            "agreement_with_dataset_task_type": type_agreement,
            "agreement_between_orders": order_agreement,
            "predicted_type_share": e02a[order_cols[0]].value_counts(normalize=True).round(4).to_dict(),
        },
        "e02b": {
            "selection_counts": selection.sort_values(ascending=False).astype(int).to_dict(),
            "never_selected": sorted(m for m in models if selection[m] == 0),
            "top_choice_by_dataset": e02b_top_by_dataset.to_dict(),
            "mean_p_fit": p_fit.mean().round(4).sort_values(ascending=False).to_dict(),
            "max_p_fit_mean": float(max_p.mean()),
            "share_queries_max_p_fit_below_0_5": float((max_p < 0.5).mean()),
            "spearman_selection_share_vs_profile_words": float(share.corr(profile_words, method="spearman")),
            "spearman_selection_share_vs_tag_count": float(share.corr(tag_counts, method="spearman")),
        },
    }

    with open(RESULTS_DIR / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=4, ensure_ascii=False)

    scores_out = frame[KEY].copy()
    for name, values in methods.items():
        scores_out[name] = np.round(values, 4)
    scores_out.to_csv(ARTIFACTS_DIR / "per_query_scores.csv", index=False)

    # ---------------- Markdown tablolar ----------------
    labels = {
        "e01_strict_zero_shot": "E01 Strict Zero-Shot (sadece ad)",
        "e02a_task_type_profiles": "E02a Tur -> profil tablosu",
        "e02b_per_model_fit": "E02b Model basina evet/hayir",
        "random_expected": "Random Expected",
        "best_single": "Best Single",
        "dataset_oracle": "Dataset Oracle",
        "query_oracle": "Query Oracle",
        "e02a_type_ceiling": "(Analiz) E02a, tur kusursuz bilinseydi",
    }

    main_rows = [
        [
            labels[k],
            pct(full[k]["sample_avg"]),
            pct(test_summary[k]["sample_avg_mean"]) + " ± " + pct(test_summary[k]["sample_avg_std"]),
            pct(test_summary[k]["dataset_avg_mean"]),
        ]
        for k in labels
    ]

    order_rows = [
        [f"Sira {i}", pct(full[f"e02a_order_{i}"]["sample_avg"]), pct(type_agreement[c])]
        for i, c in enumerate(order_cols)
    ]

    comparison_rows = [
        [k, f"{v['mean'] * 100:+.2f}", f"[{v['ci95'][0] * 100:+.2f}, {v['ci95'][1] * 100:+.2f}]"]
        for k, v in comparisons.items()
    ]

    dataset_rows = [
        [d, *(pct(by_dataset.loc[d, c]) for c in by_dataset.columns), e02b_top_by_dataset[d]]
        for d in by_dataset.index
    ]

    table_rows = [[c, ", ".join(table[c])] for c in table]

    selection_rows = [
        [m, int(selection[m]), f"{share[m]:.2%}", profile_words[m], tag_counts[m]]
        for m in selection.sort_values(ascending=False).index
    ]

    type_rows = [
        [d, *(f"{type_by_dataset.loc[d].get(t, 0):.0%}" for t in type_by_dataset.columns)]
        for d in type_by_dataset.index
    ]

    md = "\n\n".join([
        "# E02 sonuc tablolari (evaluate.py tarafindan uretildi)",
        "## Ana sonuclar\n\n" + markdown_table(
            ["Yontem", "Tum sorgular (%)", "Test, 5 seed (%)", "Test Dataset-Avg (%)"], main_rows
        ),
        "## Paired bootstrap farklari (tum sorgular, puan)\n\n" + markdown_table(
            ["Karsilastirma", "Fark", "%95 GA"], comparison_rows
        ),
        "## E02a secenek sirasi\n\n" + markdown_table(
            ["Sira", "Sample-Avg (%)", "Dataset turuyle uyum (%)"], order_rows
        ),
        "## E02a profil tablosu (tur -> aday modeller)\n\n" + markdown_table(
            ["Tur", "Aday modeller"], table_rows
        ),
        "## E02a: dataset bazinda tahmin edilen tur (sira 0)\n\n" + markdown_table(
            ["Dataset", *type_by_dataset.columns], type_rows
        ),
        "## Dataset bazli sonuclar (tum sorgular)\n\n" + markdown_table(
            ["Dataset", *by_dataset.columns, "E02b en cok secilen"], dataset_rows
        ),
        "## E02b secim dagilimi\n\n" + markdown_table(
            ["Model", "Secilme", "Oran", "Profil kelime", "Etiket sayisi"], selection_rows
        ),
    ])

    with open(RESULTS_DIR / "tables.md", "w", encoding="utf-8") as f:
        f.write(md + "\n")

    print(md)


if __name__ == "__main__":
    main()
