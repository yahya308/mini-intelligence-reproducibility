"""Train and evaluate E04 on the original E03 splits and cached LAYA scores."""

import json
import subprocess
import sys
from datetime import datetime, timezone
from hashlib import file_digest
from pathlib import Path

import numpy as np
import pandas as pd

from routing import rank_categories, top_k_weights

EXPERIMENT_DIR = Path(__file__).resolve().parent
E03_DIR = EXPERIMENT_DIR.parent / "03_benchmark_informed"
THESIS_DIR = EXPERIMENT_DIR.parents[1]
REPO_ROOT = THESIS_DIR.parent
sys.path[:0] = [str(THESIS_DIR), str(E03_DIR)]

from shared.benchmark import (
    CONFIG,
    KEY,
    SPLIT_SEEDS,
    TRAIN_RATIO,
    build_routing_frame,
    candidate_models,
    load_records,
    require_utf8_mode,
    test_keys,
)
from shared.metrics import BOOTSTRAP_SAMPLES, dataset_avg, markdown_table, paired_bootstrap
from e03_design import MAIN_VARIANT, ORDER_SEEDS, TYPES, choose, learn_router, route, task_type_order

LAYA_TYPES = E03_DIR / "artifacts" / "e03_laya_types.csv"
E03_SCORES = E03_DIR / "artifacts" / "per_query_scores.csv"
HARD = "e03_1_hard"
METHODS = {"E04-A": 1, "E04-B": 3, "E04-C": 5}
LABELS = {HARD: "E03 · tek kategori", MAIN_VARIANT: "E03 · ana sonuç"}
COMPARISONS = [
    *((method, baseline) for method in METHODS for baseline in LABELS),
    ("E04-C", "E04-B"),
]


def load_laya_inputs(keys):
    laya = keys.merge(pd.read_csv(LAYA_TYPES), on=KEY, how="outer", validate="one_to_one")
    if len(laya) != len(keys) or laya.isna().any().any():
        raise RuntimeError("E03 LAYA cache does not match the benchmark queries")
    laya = laya.set_index(KEY).reindex(pd.MultiIndex.from_frame(keys))

    inputs = []
    for index, seed in enumerate(ORDER_SEEDS):
        scores = laya[[f"p_o{index}_{category}" for category in TYPES]].to_numpy()
        first = pd.Categorical(laya[f"task_type_o{index}"], categories=TYPES).codes
        if (first < 0).any():
            raise RuntimeError(f"Unknown LAYA category in option order {index}")
        order = task_type_order(seed)
        ranked = rank_categories(scores, first, [order.index(category) for category in TYPES])
        inputs.append((scores, first, ranked))
    return inputs


def check_e03_scores(recorded, test_frame, scores):
    aligned = pd.MultiIndex.from_frame(test_frame[["seed", *KEY]])
    if not aligned.isin(recorded.index).all() or len(aligned) != len(recorded.loc[aligned[0][0]]):
        raise RuntimeError(f"Seed {aligned[0][0]} does not match E03 test membership")
    for baseline in LABELS:
        if not np.array_equal(np.round(scores[baseline], 4), recorded.loc[aligned, baseline]):
            raise RuntimeError(f"Seed {aligned[0][0]} does not reproduce {baseline}")


def run_info():
    def git(*args):
        try:
            return subprocess.check_output(["git", *args], cwd=REPO_ROOT, text=True).strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    def fingerprint(path):
        with path.open("rb") as source:
            return file_digest(source, "sha256").hexdigest()

    paths = [Path(__file__), EXPERIMENT_DIR / "routing.py", CONFIG, LAYA_TYPES, E03_SCORES]
    status = git("status", "--porcelain")
    return {
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "git": {"commit": git("rev-parse", "HEAD"), "dirty": None if status is None else bool(status)},
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "laya_source": "cached E03 inference, LAYA 0.3.20",
        "sha256": {path.relative_to(REPO_ROOT).as_posix(): fingerprint(path) for path in paths},
    }


def write_tables(path, summary):
    means = summary["test_split_mean_over_seeds"]
    by_seed = summary["test_split_per_seed"]
    comparisons = summary["comparisons_paired_bootstrap"]
    distribution = summary["model_selection"]
    methods = [*METHODS, *LABELS]
    names = [LABELS.get(name, name) for name in methods]
    main_rows = []
    for name, label in zip(methods, names):
        metric = means[name]
        main_rows.append([
            label,
            f"{metric['sample_avg_mean']:.2%} ± {100 * metric['sample_avg_std']:.2f} puan",
            f"{metric['dataset_avg_mean']:.2%}",
            *[f"{100 * (metric['sample_avg_mean'] - means[b]['sample_avg_mean']):+.2f}" for b in LABELS],
        ])

    sections = [
        "# E04 sonuçları",
        "## Beş bölmenin ortalaması",
        markdown_table(["Yöntem", "Sample-Avg ± SS", "Dataset-Avg", "Δ E03 tek kategori (puan)", "Δ E03 ana (puan)"], main_rows),
        "## Bölme bazında Sample-Avg",
        markdown_table(["Seed", "Eğitim", "Test", *names], [
            [seed, row["train_queries"], row["test_queries"], *[f"{row[m]['sample_avg']:.2%}" for m in methods]]
            for seed, row in by_seed.items()
        ]),
        "## Eşleştirilmiş bootstrap",
        "Her bölmede 2.000 yeniden örnekleme ile %95 güven aralığı hesaplandı.",
        markdown_table(["Karşılaştırma", "Fark (puan)", "GA > 0 olan bölme", "GA < 0 olan bölme"], [
            [f"{a} − {LABELS.get(b, b)}", f"{100 * c['mean_over_seeds']:+.2f}",
             f"{c['seeds_ci_above_zero']}/{len(SPLIT_SEEDS)}", f"{c['seeds_ci_below_zero']}/{len(SPLIT_SEEDS)}"]
            for (a, b), c in zip(COMPARISONS, comparisons.values())
        ]),
        "## Seçilen modeller",
        f"Her yöntemin paydası {distribution['decisions_per_method']} seçimdir. "
        "Her bölmenin her test sorgusu üç seçenek sırasında ayrı ayrı sayılır.",
        markdown_table(["Model", *METHODS], [
            [model, *[f"{distribution[m][model]['count']} ({distribution[m][model]['share']:.2%})" for m in METHODS]]
            for model in sorted(distribution["E04-A"], key=lambda m: -distribution["E04-A"][m]["count"])
        ]),
    ]
    path.write_text("\n\n".join(sections) + "\n", encoding="utf-8")


def main():
    require_utf8_mode("evaluate.py")
    info = run_info()
    models = candidate_models()
    model_names = np.array(models)
    print("LLMRouterBench yükleniyor...", flush=True)
    loader, records = load_records()
    frame = build_routing_frame(records, models)
    keys = frame[KEY]
    key_tuples = list(keys.itertuples(index=False, name=None))
    scores = frame[models].to_numpy()
    laya = load_laya_inputs(keys)
    recorded = pd.read_csv(E03_SCORES, usecols=["seed", *KEY, *LABELS]).set_index(["seed", *KEY], verify_integrity=True)
    if set(recorded.index.get_level_values("seed")) != set(SPLIT_SEEDS):
        raise RuntimeError("The configured split seeds do not match the recorded E03 splits")

    per_seed = {}
    comparison_rows = {f"{a}_minus_{b}": {} for a, b in COMPARISONS}
    counts = {method: np.zeros(len(models), dtype=int) for method in METHODS}
    route_frames = []
    table_frames = []
    for seed in SPLIT_SEEDS:
        test_set = test_keys(loader, records, seed)
        test = np.array([key in test_set for key in key_tuples])
        train = ~test
        train_scores = scores[train]
        test_frame = keys.loc[test].assign(seed=seed)
        test_datasets = test_frame["dataset_id"].to_numpy()
        test_rows = np.arange(test.sum())
        order_scores = {name: [] for name in [*METHODS, *LABELS]}

        for order, (probabilities, first, ranked) in enumerate(laya):
            # E03's ungated table is shared by A, B and C. Its gated table is
            # used only to reproduce the separately reported E03 main result.
            router = learn_router(train_scores, first[train], np.ones(train.sum(), dtype=bool), len(TYPES), seed)
            table = router["A"]
            test_probabilities = probabilities[test]
            test_ranked = ranked[test]
            choices = {
                method: choose(top_k_weights(test_probabilities, test_ranked, k) @ table, router["best"])
                for method, k in METHODS.items()
            }
            choices[HARD] = route(router, first[test], test_probabilities, soft=False, gated=False)
            choices[MAIN_VARIANT] = route(router, first[test], test_probabilities, soft=True, gated=True)
            if not np.array_equal(choices["E04-A"], choices[HARD]):
                raise RuntimeError(f"E04-A diverged from E03 hard routing (seed {seed}, order {order})")

            table_frames.append(pd.DataFrame(table, columns=models).assign(
                seed=seed, option_order=order, category=TYPES, train_queries=router["n"],
            ))
            test_scores = scores[test]
            routes = test_frame.assign(option_order=order)
            for method, selected in choices.items():
                answer_scores = test_scores[test_rows, selected]
                order_scores[method].append(answer_scores)
                if method in METHODS:
                    routes[f"{method}_model"] = model_names[selected]
                    routes[f"{method}_score"] = answer_scores
                    counts[method] += np.bincount(selected, minlength=len(models))
            route_frames.append(routes)

        averages = {method: np.mean(rows, axis=0) for method, rows in order_scores.items()}
        check_e03_scores(recorded, test_frame, averages)
        per_seed[str(seed)] = {
            "train_queries": int(train.sum()),
            "test_queries": int(test.sum()),
            **{method: {"sample_avg": float(values.mean()), "dataset_avg": dataset_avg(values, test_datasets)}
               for method, values in averages.items()},
        }
        for a, b in COMPARISONS:
            comparison_rows[f"{a}_minus_{b}"][str(seed)] = paired_bootstrap(averages[a], averages[b])
        print(f"Seed {seed} · " + " | ".join(f"{m} {averages[m].mean():.2%}" for m in METHODS), flush=True)

    means = {}
    for method in [*METHODS, *LABELS]:
        sample = [row[method]["sample_avg"] for row in per_seed.values()]
        means[method] = {
            "sample_avg_mean": float(np.mean(sample)),
            "sample_avg_std": float(np.std(sample)),
            "dataset_avg_mean": float(np.mean([row[method]["dataset_avg"] for row in per_seed.values()])),
        }
    decisions = sum(row["test_queries"] for row in per_seed.values()) * len(ORDER_SEEDS)
    summary = {
        "protocol": {
            "benchmark": "LLMRouterBench performance",
            "queries": len(frame),
            "datasets": sorted(frame["dataset_id"].unique()),
            "models": models,
            "categories": TYPES,
            "split": "split_by_dataset_then_prompt",
            "train_ratio": TRAIN_RATIO,
            "split_seeds": SPLIT_SEEDS,
            "option_orders": [task_type_order(seed) for seed in ORDER_SEEDS],
            "top_k": METHODS,
            "bootstrap_samples": BOOTSTRAP_SAMPLES,
            "e03_verified_test_seed_query_pairs": len(recorded),
        },
        "test_split_mean_over_seeds": means,
        "test_split_per_seed": per_seed,
        "comparisons_paired_bootstrap": {
            name: {
                "mean_over_seeds": float(np.mean([row["mean"] for row in rows.values()])),
                "seeds_ci_above_zero": sum(row["ci95"][0] > 0 for row in rows.values()),
                "seeds_ci_below_zero": sum(row["ci95"][1] < 0 for row in rows.values()),
                "per_seed": rows,
            }
            for name, rows in comparison_rows.items()
        },
        "model_selection": {
            "decisions_per_method": decisions,
            **{method: {model: {"count": int(n), "share": float(n / decisions)}
                        for model, n in zip(models, totals)}
               for method, totals in counts.items()},
        },
    }

    results = EXPERIMENT_DIR / "results"
    artifacts = EXPERIMENT_DIR / "artifacts"
    results.mkdir(exist_ok=True)
    artifacts.mkdir(exist_ok=True)
    for name, data in [("summary", summary), ("run_info", info)]:
        (results / f"{name}.json").write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    table_columns = ["seed", "option_order", "category", "train_queries", *models]
    route_columns = ["seed", "option_order", *KEY, *[f"{m}_{field}" for m in METHODS for field in ("model", "score")]]
    pd.concat(table_frames)[table_columns].to_csv(results / "learned_tables.csv", index=False, lineterminator="\n")
    pd.concat(route_frames)[route_columns].to_csv(artifacts / "test_routes.csv", index=False, lineterminator="\n")
    write_tables(results / "tables.md", summary)
    print("E03 bölmeleri ve kayıtlı test puanları doğrulandı.", flush=True)
    print("E04 sonuçları kaydedildi.", flush=True)


if __name__ == "__main__":
    main()
