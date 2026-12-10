"""Train and evaluate E04 on the original E03 splits and cached LAYA scores."""

import json
import subprocess
import sys
from datetime import datetime, timezone
from hashlib import file_digest
from pathlib import Path

import numpy as np
import pandas as pd

from routing import fit_weighted_table, rank_categories, top_k_weights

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
from shared.metrics import BOOTSTRAP_SAMPLES, BOOTSTRAP_SEED, dataset_avg, markdown_table, paired_bootstrap
from e03_design import MAIN_VARIANT, ORDER_SEEDS, TYPES, choose, learn_router, route, task_type_order

LAYA_TYPES = E03_DIR / "artifacts" / "e03_laya_types.csv"
E03_SCORES = E03_DIR / "artifacts" / "per_query_scores.csv"
ARCHIVED_ROUTES = EXPERIMENT_DIR / "archive" / "hard_training" / "artifacts" / "test_routes.csv"
ROUTE_KEY = ["seed", "option_order", *KEY]
IMPLEMENTATION = "weighted_training_v2"
HARD = "e03_1_hard"
METHODS = {"E04-A": 1, "E04-B": 3, "E04-C": 5}
LABELS = {HARD: "E03 · tek kategori", MAIN_VARIANT: "E03 · ana sonuç"}
ARCHIVED_METHODS = {method: f"archived_{method}" for method in METHODS}
METRICS = ["sample_avg", "dataset_avg"]
COMPARISONS = [
    *((method, baseline) for method in METHODS for baseline in [*LABELS, ARCHIVED_METHODS[method]]),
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


def paired_dataset_bootstrap(a, b, datasets):
    """Resample paired differences within each dataset and give datasets equal weight."""
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    diff = a - b
    dataset_diffs = [diff[datasets == dataset] for dataset in np.unique(datasets)]
    means = np.zeros(BOOTSTRAP_SAMPLES)
    for values in dataset_diffs:
        indices = rng.integers(0, len(values), size=(BOOTSTRAP_SAMPLES, len(values)))
        means += values[indices].mean(axis=1) / len(dataset_diffs)
    return {
        "mean": float(np.mean([values.mean() for values in dataset_diffs])),
        "ci95": np.percentile(means, [2.5, 97.5]).tolist(),
    }


def run_info():
    def git(*args):
        try:
            return subprocess.check_output(["git", *args], cwd=REPO_ROOT, text=True).strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    def fingerprint(path):
        with path.open("rb") as source:
            return file_digest(source, "sha256").hexdigest()

    paths = [
        Path(__file__), EXPERIMENT_DIR / "routing.py", CONFIG, LAYA_TYPES, E03_SCORES, ARCHIVED_ROUTES,
        E03_DIR / "e03_design.py", EXPERIMENT_DIR.parent / "02_profile_assisted_zero_shot" / "e02_design.py",
        THESIS_DIR / "shared" / "benchmark.py", THESIS_DIR / "shared" / "metrics.py",
        REPO_ROOT / "external" / "LLMRouterBench" / "baselines" / "data_loader.py",
    ]
    status = git("status", "--porcelain")
    return {
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "implementation": IMPLEMENTATION,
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

    def comparison_label(a, b):
        return f"{a} − {LABELS.get(b, b)}" if b != ARCHIVED_METHODS.get(a) else f"{a} · güncel − arşiv"

    def bootstrap_table(metric):
        rows = []
        for a, b in COMPARISONS:
            stats = comparisons[metric][f"{a}_minus_{b}"]
            rows.append([
                comparison_label(a, b), f"{100 * stats['mean_over_seeds']:+.2f}",
                ", ".join(map(str, stats["seeds_ci_above_zero"])) or "—",
                ", ".join(map(str, stats["seeds_ci_below_zero"])) or "—",
            ])
        return markdown_table(["Karşılaştırma", "Fark (puan)", "GA > 0 olan seed’ler", "GA < 0 olan seed’ler"], rows)

    archive_rows = []
    for method, archived in ARCHIVED_METHODS.items():
        old = means[archived]
        new = means[method]
        archive_rows.append([
            method, f"{old['sample_avg_mean']:.2%}", f"{new['sample_avg_mean']:.2%}",
            f"{100 * (new['sample_avg_mean'] - old['sample_avg_mean']):+.2f}",
            f"{old['dataset_avg_mean']:.2%}", f"{new['dataset_avg_mean']:.2%}",
            f"{100 * (new['dataset_avg_mean'] - old['dataset_avg_mean']):+.2f}",
        ])

    sections = [
        "# E04 sonuçları · ağırlıklı eğitim ve yönlendirme",
        "## Beş bölmenin ortalaması",
        markdown_table(["Yöntem", "Sample-Avg ± SS", "Dataset-Avg", "Δ E03 tek kategori (puan)", "Δ E03 ana (puan)"], main_rows),
        "## Önceki E04 ile karşılaştırma",
        markdown_table(["Yöntem", "Arşiv Sample-Avg", "Güncel Sample-Avg", "Δ (puan)", "Arşiv Dataset-Avg", "Güncel Dataset-Avg", "Δ (puan)"], archive_rows),
        "## Bölme bazında Sample-Avg",
        markdown_table(["Seed", "Eğitim", "Test", *names], [
            [seed, row["train_queries"], row["test_queries"], *[f"{row[m]['sample_avg']:.2%}" for m in methods]]
            for seed, row in by_seed.items()
        ]),
        "## Eşleştirilmiş bootstrap",
        "Her bölmede 2.000 yeniden örnekleme ile %95 güven aralığı hesaplandı. "
        "Dataset-Avg için eşleştirilmiş farklar her veri kümesi içinde yeniden örneklendi.",
        "### Sample-Avg",
        bootstrap_table("sample_avg"),
        "### Dataset-Avg",
        bootstrap_table("dataset_avg"),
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

    archives = pd.read_csv(ARCHIVED_ROUTES).set_index(ROUTE_KEY, verify_integrity=True)
    if len(archives) != len(recorded) * len(ORDER_SEEDS):
        raise RuntimeError("Archived E04 routing decisions do not match E03 test membership")

    methods = [*METHODS, *LABELS, *ARCHIVED_METHODS.values()]
    per_seed = {}
    comparison_rows = {metric: {f"{a}_minus_{b}": {} for a, b in COMPARISONS} for metric in METRICS}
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
        order_scores = {name: [] for name in methods}
        fit_mask = np.ones(len(train_scores), dtype=bool)
        test_scores = scores[test]

        for order, (probabilities, first, ranked) in enumerate(laya):
            # Replay E03 from training scores and the original, unnormalized LAYA cache.
            router = learn_router(train_scores, first[train], fit_mask, len(TYPES), seed)
            choices = {
                HARD: route(router, first[test], probabilities[test], soft=False, gated=False),
                MAIN_VARIANT: route(router, first[test], probabilities[test], soft=True, gated=True),
            }
            for method, k in METHODS.items():
                weights = top_k_weights(probabilities, ranked, k)
                train_weights = weights[train]
                table, support = fit_weighted_table(train_scores, train_weights)
                choices[method] = choose(weights[test] @ table, router["best"])
                table_frames.append(pd.DataFrame(table, columns=models).assign(
                    method=method, seed=seed, option_order=order, category=TYPES,
                    train_queries=np.count_nonzero(train_weights, axis=0), train_weight=support,
                ))

            routes = test_frame.assign(option_order=order)
            prior = archives.loc[pd.MultiIndex.from_frame(routes[ROUTE_KEY])]
            if not np.array_equal(choices["E04-A"], choices[HARD]) or not np.array_equal(
                model_names[choices["E04-A"]], prior["E04-A_model"]
            ):
                raise RuntimeError(f"E04-A diverged from archived E04-A or E03 hard (seed {seed}, order {order})")
            for method, selected in choices.items():
                answer_scores = test_scores[test_rows, selected]
                order_scores[method].append(answer_scores)
                if method in METHODS:
                    order_scores[ARCHIVED_METHODS[method]].append(prior[f"{method}_score"].to_numpy())
                    routes[f"{method}_model"] = model_names[selected]
                    routes[f"{method}_score"] = answer_scores
                    counts[method] += np.bincount(selected, minlength=len(models))
            route_frames.append(routes)

        averages = {method: np.mean(rows, axis=0) for method, rows in order_scores.items()}
        check_e03_scores(recorded, test_frame, averages)
        if not np.array_equal(averages["E04-A"], averages[ARCHIVED_METHODS["E04-A"]]):
            raise RuntimeError(f"Seed {seed} does not reproduce archived E04-A scores")
        per_seed[str(seed)] = {
            "train_queries": int(train.sum()),
            "test_queries": int(test.sum()),
            **{method: {"sample_avg": float(values.mean()), "dataset_avg": dataset_avg(values, test_datasets)}
               for method, values in averages.items()},
        }
        for a, b in COMPARISONS:
            comparison = f"{a}_minus_{b}"
            comparison_rows["sample_avg"][comparison][str(seed)] = paired_bootstrap(averages[a], averages[b])
            comparison_rows["dataset_avg"][comparison][str(seed)] = paired_dataset_bootstrap(averages[a], averages[b], test_datasets)
        print(f"Seed {seed} · " + " | ".join(f"{m} {averages[m].mean():.2%}" for m in METHODS), flush=True)

    means = {}
    for method in methods:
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
            "implementation": IMPLEMENTATION,
            "training": "separate normalized top-k weighted means per method, split and option order",
            "zero_scores": "one-hot on the recorded LAYA winner",
            "zero_category_weight": "per-model global mean on training questions",
            "bootstrap_samples": BOOTSTRAP_SAMPLES,
            "e03_verified_test_seed_query_pairs": len(recorded),
        },
        "test_split_mean_over_seeds": means,
        "test_split_per_seed": per_seed,
        "comparisons_paired_bootstrap": {
            metric: {
                name: {
                    "mean_over_seeds": float(np.mean([row["mean"] for row in rows.values()])),
                    "seeds_ci_above_zero": [int(seed) for seed, row in rows.items() if row["ci95"][0] > 0],
                    "seeds_ci_below_zero": [int(seed) for seed, row in rows.items() if row["ci95"][1] < 0],
                    "per_seed": rows,
                }
                for name, rows in comparisons.items()
            }
            for metric, comparisons in comparison_rows.items()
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
    table_columns = ["method", "seed", "option_order", "category", "train_queries", "train_weight", *models]
    route_columns = [*ROUTE_KEY, *[f"{m}_{field}" for m in METHODS for field in ("model", "score")]]
    pd.concat(table_frames)[table_columns].to_csv(results / "learned_tables.csv", index=False, lineterminator="\n")
    pd.concat(route_frames)[route_columns].to_csv(artifacts / "test_routes.csv", index=False, lineterminator="\n")
    write_tables(results / "tables.md", summary)
    print("E03 bölmeleri ve kayıtlı test puanları doğrulandı.", flush=True)
    print("E04 sonuçları kaydedildi.", flush=True)


if __name__ == "__main__":
    main()
