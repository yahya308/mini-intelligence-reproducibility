"""E03 puanlama (CPU): tabloyu egitim bolmesinden ogrenir, test bolmesinde olcer.

GPU gerektirmez; run.py ciktisini (artifacts/e03_laya_types.csv), E01 ve E02
kayitlarini ve benchmark skorlarini kullanir.

Kullanim:
  python -X utf8 evaluate.py
"""

import json
import sys
from collections import Counter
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

from shared.metrics import (
    BOOTSTRAP_SAMPLES,
    dataset_avg,
    markdown_table,
    paired_bootstrap,
    pct,
    reference_scores,
)

from e03_design import (
    CV_FOLDS,
    DATASET_TASK_TYPE,
    MAIN_VARIANT,
    N_MIN,
    ORDER_SEEDS,
    TYPES,
    VARIANTS,
    fit_table,
    learn_router,
    load_profiles,
    profile_candidates,
    route,
    choose,
)

EXPERIMENTS_DIR = EXPERIMENT_DIR.parent
E01_PER_QUERY = EXPERIMENTS_DIR / "01_strict_zero_shot" / "artifacts" / "per_query.csv"
E02A_LAYA = EXPERIMENTS_DIR / "02_profile_assisted_zero_shot" / "artifacts" / "e02a_per_query.csv"
E02_SCORES = EXPERIMENTS_DIR / "02_profile_assisted_zero_shot" / "artifacts" / "per_query_scores.csv"

LAYA_TYPES = EXPERIMENT_DIR / "artifacts" / "e03_laya_types.csv"
ARTIFACTS_DIR = EXPERIMENT_DIR / "artifacts"
RESULTS_DIR = EXPERIMENT_DIR / "results"

N_ORDERS = len(ORDER_SEEDS)

LABELS = {
    "e01_strict_zero_shot": "E01 · sadece model adları",
    "e02a_recorded": "E02a · profil tablosu (kayıtlı sonuç)",
    "e02a_same_laya": "E02a · profil tablosu (E03'ün Laya çıktısıyla)",
    "e03_1_hard": "E03 · Fikir 1: öğrenilmiş tablo (sert karar)",
    "e03_12_soft": "E03 · Fikir 1+2: + yumuşak karar",
    "e03_13_hard_gated": "E03 · Fikir 1+3: + güvenli geri dönüş",
    "e03_123_soft_gated": "E03 · Fikir 1+2+3 (ana sonuç)",
    "best_single_train": "Best Single (eğitimde seçilen)",
    "random_expected": "Random Expected",
    "best_single": "Best Single (test içinde seçilen)",
    "dataset_oracle": "Dataset Oracle",
    "query_oracle": "Query Oracle",
    "analysis_type_oracle": "(Analiz) Tür kusursuz + öğrenilmiş tablo",
    "analysis_dataset_router": "(Analiz) Dataset kusursuz + öğrenilmiş tablo",
}

COMPARISONS = [
    ("e03_123_soft_gated", "e02a_recorded"),
    ("e03_123_soft_gated", "best_single_train"),
    ("e03_123_soft_gated", "e01_strict_zero_shot"),
    ("e03_123_soft_gated", "random_expected"),
    ("e03_1_hard", "e02a_recorded"),
    ("e03_1_hard", "best_single_train"),
    ("e03_123_soft_gated", "e03_1_hard"),
]


def main():
    models = candidate_models()
    model_index = {m: i for i, m in enumerate(models)}
    type_index = {t: i for i, t in enumerate(TYPES)}
    profiles = load_profiles()

    print("LLMRouterBench yukleniyor...", flush=True)
    loader, records = load_records()
    frame = build_routing_frame(records, models).drop(columns=["prompt"])
    S = frame[models].to_numpy()
    datasets = frame["dataset_id"].to_numpy()
    n_queries = len(frame)

    def aligned(path):
        df = pd.read_csv(path)
        merged = frame[KEY].merge(df, on=KEY, how="left", validate="one_to_one")
        if len(merged) != n_queries or merged.isna().any().any():
            raise RuntimeError(f"{path.name} sorgulari benchmark ile eslesmiyor")
        return merged

    laya = aligned(LAYA_TYPES)
    e01 = aligned(E01_PER_QUERY)
    e02a = aligned(E02A_LAYA)
    e02_scores = aligned(E02_SCORES)

    # ---------------- Laya ciktilari (3 sira) ----------------
    groups = [laya[f"task_type_o{o}"].map(type_index).to_numpy() for o in range(N_ORDERS)]
    probs = [laya[[f"p_o{o}_{t}" for t in TYPES]].to_numpy() for o in range(N_ORDERS)]

    # ---------------- Sabit (egitim gerektirmeyen) yontemler ----------------
    e01_scores = S[np.arange(n_queries), e01["laya_model"].map(model_index).to_numpy()]
    e02a_recorded = e02_scores["e02a_task_type_profiles"].to_numpy()

    candidates = profile_candidates(profiles, models)
    expected_by_type = np.column_stack([
        S[:, [model_index[m] for m in candidates[t]]].mean(axis=1) for t in TYPES
    ])
    e02a_same_laya = np.mean(
        [expected_by_type[np.arange(n_queries), g] for g in groups], axis=0
    )

    oracle_type_groups = pd.Series(datasets).map(DATASET_TASK_TYPE).map(type_index).to_numpy()
    dataset_names = sorted(set(datasets))
    dataset_groups = pd.Series(datasets).map({d: i for i, d in enumerate(dataset_names)}).to_numpy()

    # ---------------- Seed bazinda: egitimde ogren, testte olc ----------------
    keys = list(frame[KEY].itertuples(index=False, name=None))

    per_seed = {}
    comparisons = {f"{a}_minus_{b}": {} for a, b in COMPARISONS}
    learned_tables = {}
    routed_counts = Counter()
    changed = {v: [] for v in VARIANTS if v != "e03_1_hard"}
    long_scores = []
    by_dataset_rows = []

    for seed in SPLIT_SEEDS:
        test_set = test_keys(loader, records, seed)
        test = np.array([k in test_set for k in keys])
        train = ~test

        variant_scores = {v: np.zeros(n_queries) for v in VARIANTS}
        learned_tables[str(seed)] = {}

        for o in range(N_ORDERS):
            router = learn_router(S, groups[o], train, len(TYPES), seed)

            choices = {
                v: route(router, groups[o], probs[o], cfg["soft"], cfg["gated"])
                for v, cfg in VARIANTS.items()
            }

            for v, choice in choices.items():
                variant_scores[v] += S[np.arange(n_queries), choice] / N_ORDERS

            routed_counts.update(models[i] for i in choices[MAIN_VARIANT][test])

            # Fikir 2 ve 3, sert karara gore kac test sorgusunda farkli model secti?
            for v in VARIANTS:
                if v != "e03_1_hard":
                    changed[v].append(float((choices[v][test] != choices["e03_1_hard"][test]).mean()))

            ungated = choose(router["A"], router["best"])
            gated = choose(router["A_gated"], router["best"])

            learned_tables[str(seed)][f"order_{o}"] = {
                "best_single": models[router["best"]],
                "types": {
                    t: {
                        "train_queries": int(router["n"][i]),
                        "specialist": models[ungated[i]],
                        "specialist_train_acc": round(float(router["A"][i, ungated[i]]), 4),
                        "best_single_train_acc": round(float(router["A"][i, router["best"]]), 4),
                        "cv_gain": round(float(router["cv_gain"][i]), 4),
                        "gate_passed": bool(router["gate"][i]),
                        "final_model": models[gated[i]],
                    }
                    for i, t in enumerate(TYPES)
                },
            }

        bs_train = int(S[train].mean(axis=0).argmax())

        A_type, _, _, best_type = fit_table(S, oracle_type_groups, train, len(TYPES))
        A_ds, _, _, best_ds = fit_table(S, dataset_groups, train, len(dataset_names))

        references, bs_test = reference_scores(S[test], datasets[test])

        methods = {
            "e01_strict_zero_shot": e01_scores[test],
            "e02a_recorded": e02a_recorded[test],
            "e02a_same_laya": e02a_same_laya[test],
            **{v: s[test] for v, s in variant_scores.items()},
            "best_single_train": S[test, bs_train],
            **references,
            "analysis_type_oracle": S[np.arange(n_queries), choose(A_type[oracle_type_groups], best_type)][test],
            "analysis_dataset_router": S[np.arange(n_queries), choose(A_ds[dataset_groups], best_ds)][test],
        }

        per_seed[str(seed)] = {
            "test_queries": int(test.sum()),
            "best_single_model_train": models[bs_train],
            "best_single_model_test": models[bs_test],
            **{
                name: {
                    "sample_avg": float(values.mean()),
                    "dataset_avg": dataset_avg(values, datasets[test]),
                }
                for name, values in methods.items()
            },
        }

        for a, b in COMPARISONS:
            comparisons[f"{a}_minus_{b}"][str(seed)] = paired_bootstrap(methods[a], methods[b])

        seed_scores = frame.loc[test, KEY].copy()
        seed_scores.insert(0, "seed", seed)
        for name in ["e01_strict_zero_shot", "e02a_recorded", *VARIANTS, "best_single_train"]:
            seed_scores[name] = np.round(methods[name], 4)
        long_scores.append(seed_scores)

        by_dataset_rows.append(
            pd.DataFrame({
                "dataset_id": datasets[test],
                "e02a": methods["e02a_recorded"],
                "e03": methods[MAIN_VARIANT],
                "best_single": methods["best_single_train"],
                "dataset_oracle": methods["dataset_oracle"],
            }).groupby("dataset_id").mean().assign(seed=seed)
        )

        print(
            f"seed {seed}: E02a {pct(methods['e02a_recorded'].mean())} | "
            f"E03 {pct(methods[MAIN_VARIANT].mean())} | "
            f"Best Single {pct(methods['best_single_train'].mean())}",
            flush=True,
        )

    # ---------------- Ozet ----------------
    method_names = [k for k in LABELS if k in per_seed[str(SPLIT_SEEDS[0])]]

    test_summary = {
        name: {
            "sample_avg_mean": float(np.mean([per_seed[str(s)][name]["sample_avg"] for s in SPLIT_SEEDS])),
            "sample_avg_std": float(np.std([per_seed[str(s)][name]["sample_avg"] for s in SPLIT_SEEDS])),
            "dataset_avg_mean": float(np.mean([per_seed[str(s)][name]["dataset_avg"] for s in SPLIT_SEEDS])),
        }
        for name in method_names
    }

    comparison_summary = {
        name: {
            "mean_over_seeds": float(np.mean([c["mean"] for c in by_seed.values()])),
            "seeds_ci_above_zero": sum(c["ci95"][0] > 0 for c in by_seed.values()),
            "seeds_ci_below_zero": sum(c["ci95"][1] < 0 for c in by_seed.values()),
            "per_seed": by_seed,
        }
        for name, by_seed in comparisons.items()
    }

    # Ogrenilen tablonun seed ve siralar arasindaki kararliligi.
    stability = {}
    for t in TYPES:
        finals = Counter(
            learned_tables[s][o]["types"][t]["final_model"]
            for s in learned_tables for o in learned_tables[s]
        )
        passed = sum(
            learned_tables[s][o]["types"][t]["gate_passed"]
            for s in learned_tables for o in learned_tables[s]
        )
        model, count = finals.most_common(1)[0]
        stability[t] = {
            "most_common_final_model": model,
            "share": count / sum(finals.values()),
            "gate_passed_share": passed / sum(finals.values()),
            "all_final_models": dict(finals),
        }

    total_routed = sum(routed_counts.values())
    routing_share = {m: c / total_routed for m, c in routed_counts.most_common()}

    # Laya tur tahmininde ne kadar emin? (Fikir 2'nin etkisini yorumlamak icin)
    max_p = np.concatenate([p.max(axis=1) for p in probs])
    decision_diagnostics = {
        "changed_vs_hard_share": {v: float(np.mean(c)) for v, c in changed.items()},
        "laya_type_max_probability_mean": float(max_p.mean()),
        "laya_type_max_probability_median": float(np.median(max_p)),
        "laya_type_max_probability_below_0_5_share": float((max_p < 0.5).mean()),
        "laya_type_max_probability_above_0_9_share": float((max_p > 0.9).mean()),
    }

    # Laya ciktisi E02a ile ayni mi? (yeniden uretilebilirlik)
    reproducibility = {
        f"order_{o}_same_type_as_e02a": float((laya[f"task_type_o{o}"] == e02a[f"task_type_o{o}"]).mean())
        for o in range(N_ORDERS)
    }
    p_diff = np.abs(
        laya[[f"p_o0_{t}" for t in TYPES]].to_numpy() - e02a[[f"p_{t}" for t in TYPES]].to_numpy()
    )
    reproducibility["order_0_max_abs_probability_diff"] = float(p_diff.max())
    reproducibility["order_0_mean_abs_probability_diff"] = float(p_diff.mean())

    by_dataset = pd.concat(by_dataset_rows).groupby(level=0).mean().drop(columns="seed")

    summary = {
        "protocol": {
            "queries": n_queries,
            "candidate_models": len(models),
            "split": f"split_by_dataset_then_prompt, train_ratio={TRAIN_RATIO}",
            "split_seeds": SPLIT_SEEDS,
            "option_orders": N_ORDERS,
            "n_min": N_MIN,
            "cv_folds": CV_FOLDS,
            "bootstrap_samples": BOOTSTRAP_SAMPLES,
            "main_variant": MAIN_VARIANT,
            "notes": [
                "Tum tablolar ve kararlar yalnizca egitim bolmesinden (%70) ogrenildi; sonuclar test bolmesinde (%30).",
                "E03 skorlari 3 secenek sirasinin ortalamasi (E02a ile ayni).",
                "Analiz satirlari dataset etiketini kullanir; yalnizca tavan olcmek icindir.",
                "Best Single (test icinde secilen) ve Dataset Oracle E01/E02 ile ayni tanimdir.",
            ],
        },
        "test_split_mean_over_seeds": test_summary,
        "test_split_per_seed": per_seed,
        "comparisons_paired_bootstrap": comparison_summary,
        "table_stability": stability,
        "main_variant_routing_share": routing_share,
        "decision_diagnostics": decision_diagnostics,
        "reproducibility_vs_e02a": reproducibility,
        "by_dataset_mean_over_seeds": by_dataset.round(4).to_dict(orient="index"),
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    with open(RESULTS_DIR / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=4, ensure_ascii=False)

    with open(RESULTS_DIR / "learned_tables.json", "w", encoding="utf-8") as f:
        json.dump(learned_tables, f, indent=4, ensure_ascii=False)

    pd.concat(long_scores).to_csv(ARTIFACTS_DIR / "per_query_scores.csv", index=False)

    # ---------------- Markdown tablolar ----------------
    main_rows = [
        [
            LABELS[k],
            pct(test_summary[k]["sample_avg_mean"]) + " ± " + pct(test_summary[k]["sample_avg_std"]),
            pct(test_summary[k]["dataset_avg_mean"]),
        ]
        for k in method_names
    ]

    comparison_rows = [
        [
            f"{LABELS[a]} − {LABELS[b]}",
            f"{comparison_summary[f'{a}_minus_{b}']['mean_over_seeds'] * 100:+.2f}",
            f"{comparison_summary[f'{a}_minus_{b}']['seeds_ci_above_zero']}/{len(SPLIT_SEEDS)}",
            f"{comparison_summary[f'{a}_minus_{b}']['seeds_ci_below_zero']}/{len(SPLIT_SEEDS)}",
        ]
        for a, b in COMPARISONS
    ]

    example = learned_tables[str(SPLIT_SEEDS[0])]["order_0"]["types"]
    table_rows = [
        [
            t,
            example[t]["train_queries"],
            example[t]["specialist"],
            pct(example[t]["specialist_train_acc"]),
            pct(example[t]["best_single_train_acc"]),
            f"{example[t]['cv_gain'] * 100:+.2f}",
            "geçti" if example[t]["gate_passed"] else "geçmedi",
            example[t]["final_model"],
        ]
        for t in TYPES
    ]

    stability_rows = [
        [t, s["most_common_final_model"], f"{s['share']:.0%}", f"{s['gate_passed_share']:.0%}"]
        for t, s in stability.items()
    ]

    routing_rows = [[m, f"{share:.2%}"] for m, share in routing_share.items()]

    dataset_rows = [
        [d, *(pct(by_dataset.loc[d, c]) for c in by_dataset.columns)]
        for d in by_dataset.index
    ]

    repro_rows = [[k, f"{v:.4f}"] for k, v in reproducibility.items()]

    diagnostic_rows = [
        [f"{LABELS[v]}: sert karardan farklı model seçilen test sorgusu", f"{share:.2%}"]
        for v, share in decision_diagnostics["changed_vs_hard_share"].items()
    ] + [
        ["Laya tür olasılığı (en yüksek), ortalama", f"{decision_diagnostics['laya_type_max_probability_mean']:.3f}"],
        ["Laya tür olasılığı (en yüksek), medyan", f"{decision_diagnostics['laya_type_max_probability_median']:.3f}"],
        ["En yüksek olasılığı 0,5'in altında olan sorgu", f"{decision_diagnostics['laya_type_max_probability_below_0_5_share']:.2%}"],
        ["En yüksek olasılığı 0,9'un üstünde olan sorgu", f"{decision_diagnostics['laya_type_max_probability_above_0_9_share']:.2%}"],
    ]

    md = "\n\n".join([
        "# E03 sonuç tabloları (evaluate.py tarafından üretildi)",
        "## Ana sonuçlar (test bölmesi, 5 seed)\n\n" + markdown_table(
            ["Yöntem", "Sample-Avg (%)", "Dataset-Avg (%)"], main_rows
        ),
        "## Eşleştirilmiş bootstrap farkları (seed başına, puan)\n\n" + markdown_table(
            ["Karşılaştırma", "Ortalama fark", "GA > 0 olan seed", "GA < 0 olan seed"],
            comparison_rows,
        ),
        f"## Öğrenilen tablo örneği (seed {SPLIT_SEEDS[0]}, sıra 0)\n\n" + markdown_table(
            ["Tür", "Eğitim sorgusu", "Uzman model", "Uzman doğruluk (%)",
             "Best Single doğruluk (%)", "CV kazancı (puan)", "Geri dönüş testi", "Son karar"],
            table_rows,
        ),
        "## Tablonun kararlılığı (5 seed × 3 sıra)\n\n" + markdown_table(
            ["Tür", "En sık son karar", "Oran", "Uzmanın geçtiği oran"], stability_rows
        ),
        "## E03 (ana sonuç) test sorgularını nereye yönlendirdi\n\n" + markdown_table(
            ["Model", "Oran"], routing_rows
        ),
        "## Fikir 2 ve 3 kararı ne kadar değiştirdi\n\n" + markdown_table(
            ["Ölçüt", "Değer"], diagnostic_rows
        ),
        "## Dataset bazlı (test, 5 seed ortalaması)\n\n" + markdown_table(
            ["Dataset", *by_dataset.columns], dataset_rows
        ),
        "## Laya çıktısının E02a ile tutarlılığı\n\n" + markdown_table(
            ["Ölçüt", "Değer"], repro_rows
        ),
    ])

    with open(RESULTS_DIR / "tables.md", "w", encoding="utf-8") as f:
        f.write(md + "\n")

    print(md)


if __name__ == "__main__":
    main()
