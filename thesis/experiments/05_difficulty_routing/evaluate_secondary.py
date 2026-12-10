"""Evaluate the prespecified kNN mixtures and the LiveCodeBench transfer split."""

import json
import os
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd

# Import E05's evaluate module first: routing.py puts the E03 folder (which has its own evaluate.py) on sys.path.
from evaluate import (CODE_FILES, E04_ROUTES, FOLD_SEEDING, INPUT_FILES, KNN_ROUTES, PREDICTIONS, ROUTE_KEY,
                      VIEW_LABELS, aligned, checked_models, finish_info, run_info, seed_list, strength_label)
from bench_inputs import EXPERIMENT, KEY, candidate_models, load_frame, load_test_masks
from knn_baseline import K, TOKENIZER_REVISION, load_tokenizer, neighbor_scores, prepare_texts
from routing import FOLDS, LEVELS, MIN_SUPPORT, STRENGTHS, TYPES, fit_cells, grouped_folds, model_choices, score_table, select_strength
from shared.benchmark import SPLIT_SEEDS, require_utf8_mode
from shared.metrics import BOOTSTRAP_SAMPLES, BOOTSTRAP_SEED, dataset_avg, markdown_table, paired_bootstrap


# Prefer more kNN weight if inner-validation scores tie.
KNN_WEIGHTS = (1., .75, .5, .25, 0.)
HYBRIDS = {"hybrid_category": np.inf, "hybrid_difficulty": 30.}
HELD_DATASET = "livecodebench"
TRANSFER_FOLD_SEED = 42
METHOD_ORDER = ["knn_headtail", "hybrid_category", "hybrid_difficulty", "prefix_category", "prefix_difficulty",
                "headtail_category", "headtail_difficulty", "best_single"]
COMPARISONS = [("hybrid_difficulty", "hybrid_category"), ("hybrid_category", "knn_headtail"),
               ("hybrid_difficulty", "knn_headtail"), ("hybrid_category", "prefix_category"),
               ("hybrid_difficulty", "prefix_category"), ("knn_headtail", "prefix_category")]
TRANSFER_COMPARISONS = [*COMPARISONS, ("prefix_difficulty", "prefix_category"),
                        ("headtail_difficulty", "prefix_category"), ("headtail_difficulty", "headtail_category"),
                        ("headtail_category", "prefix_category")]
REFERENCES = {"knn_headtail": "the standalone kNN baseline (knn_scores.csv head_tail_model)",
              "prefix_category": "E04-A (04_top_k_category_routing/artifacts/test_routes.csv)"}
LABELS = {"prefix_category": "A · baş, kategori", "prefix_difficulty": "B · baş, kategori × zorluk",
          "headtail_category": "C · baş+son, kategori", "headtail_difficulty": "D · baş+son, kategori × zorluk",
          "knn_headtail": "kNN · baş+son", "hybrid_category": "Karışım · kNN + kategori",
          "hybrid_difficulty": "Karışım · kNN + kategori × zorluk", "best_single": "Best Single (eğitim)"}
TIE_RULES = {
    "hybrids_and_knn_headtail": "highest (kNN-weighted) estimate; estimates within 1e-10 go to the highest train "
                                "prior (mean train accuracy), then the lowest model index; same rule as the "
                                "standalone kNN baseline",
    "table_arms": "prefix/headtail category and difficulty arms use e03_design.choose: highest table estimate; "
                  "the train Best Single gets +1e-9, other exact ties go to the lowest model index",
    "knn_weight": "highest pooled inner-CV mean; exact ties go to the higher kNN weight (order 1, .75, .5, .25, 0)",
    "category_prior_strength": "transfer only; highest pooled inner-CV mean; exact ties go to the stronger "
                               "category prior (order category_only, 300, 100, 30, 0)",
}


@dataclass
class SplitInputs:
    scores: np.ndarray
    signals: dict
    prompts: np.ndarray
    texts: np.ndarray
    keys: pd.DataFrame
    model_names: np.ndarray


def encode_columns(frame, view, signal, names):
    columns = [f"{view}_{signal}_o{i}" for i in range(3)]
    codes = [pd.Categorical(frame[col], categories=names).codes for col in columns]
    if np.min(codes) < 0:
        raise ValueError(f"Unknown label in {columns}")
    return np.asarray(codes, dtype=int)


def break_ties(values, prior):
    tied = np.isclose(values, values.max(axis=-1, keepdims=True), atol=1e-10, rtol=0)
    return np.where(tied, prior, -np.inf).argmax(axis=-1)


def tables_for_split(scores, cats, levels, train, test):
    estimates = {method: [] for method in HYBRIDS}
    for cat, level in zip(cats, levels, strict=True):
        fit = fit_cells(scores[train], cat[train], level[train])
        for method, strength in HYBRIDS.items():
            table = score_table(fit, strength)
            estimates[method].append(table[cat[test], level[test]])
    return {method: np.stack(values) for method, values in estimates.items()}


def combined_choices(knn, table, weight, prior):
    return break_ties(weight * knn + (1 - weight) * table, prior)


def validate_weights(scores, cats, levels, texts, train, folds):
    totals = {method: np.zeros(len(KNN_WEIGHTS)) for method in HYBRIDS}
    for fold in range(FOLDS):
        fit, held = train[folds != fold], train[folds == fold]
        lexical = neighbor_scores(texts[fit], scores[fit], texts[held])
        tables = tables_for_split(scores, cats, levels, fit, held)
        prior = scores[fit].mean(axis=0)
        for method, table in tables.items():
            for i, weight in enumerate(KNN_WEIGHTS):
                choices = combined_choices(lexical, table, weight, prior)
                totals[method][i] += scores[held, choices].sum()
    return {m: KNN_WEIGHTS[values.argmax()] for m, values in totals.items()}, {
        m: (values / (len(train) * len(cats))).tolist() for m, values in totals.items()
    }


def evaluate_split(data, train, test, seed, transfer=False, expected=None):
    """Route one outer split. ``expected`` maps methods to saved model indices, checked before inner kNN validation."""
    scores, signals, texts = data.scores, data.signals, data.texts
    cat, level = signals["headtail"]
    folds = grouped_folds(data.prompts[train], seed)
    prior = scores[train].mean(axis=0)
    lexical = neighbor_scores(texts[train], scores[train], texts[test])
    choices = {"knn_headtail": break_ties(lexical, prior)}
    cv_strengths = {}
    for view, (cats, levels) in signals.items():
        hard_only = []
        with_difficulty = []
        if transfer:
            strength, curve = select_strength(scores[train], cats[:, train], levels[:, train], folds)
            cv_strengths[view] = dict(selected=strength_label(strength),
                                      mean_by_strength=dict(zip(map(strength_label, STRENGTHS), curve)))
        for c, d in zip(cats, levels, strict=True):
            fit = fit_cells(scores[train], c[train], d[train])
            hard_only.append(model_choices(fit, np.inf)[c[test], d[test]])
            if transfer:
                with_difficulty.append(model_choices(fit, strength)[c[test], d[test]])
        choices[f"{view}_category"] = np.stack(hard_only)
        if transfer:
            choices[f"{view}_difficulty"] = np.stack(with_difficulty)
    choices["best_single"] = np.full(len(test), prior.argmax())
    # Fail fast: these routes must reproduce saved runs before the expensive inner kNN-weight validation.
    for method, reference in (expected or {}).items():
        if not np.array_equal(choices[method], reference):
            raise RuntimeError(f"{method} failed to reproduce {REFERENCES[method]} at {seed=}")
    weights, cv = validate_weights(scores, cat, level, texts, train, folds)
    for method, table in tables_for_split(scores, cat, level, train, test).items():
        choices[method] = combined_choices(lexical, table, weights[method], prior)
    choices = {method: choices[method] for method in METHOD_ORDER if method in choices}
    achieved = {m: scores[test, indices].reshape(-1, len(test)).mean(axis=0)
                for m, indices in choices.items()}
    routes = data.keys.iloc[test].copy()
    for method, values in achieved.items():
        routes[method] = values
    for method, indices in choices.items():
        if indices.ndim == 1:
            routes[f"{method}_model"] = data.model_names[indices]
        else:
            for order, row in enumerate(indices):
                routes[f"{method}_model_o{order}"] = data.model_names[row]
    baseline = achieved["prefix_category"]
    stats = {
        method: {"sample_avg": float(values.mean()), "dataset_avg": dataset_avg(values, routes.dataset_id),
                 "diff_vs_prefix_category": paired_bootstrap(values, baseline),
                 "diff_vs_knn": paired_bootstrap(values, achieved["knn_headtail"])}
        for method, values in achieved.items()
    }
    comparisons = {f"{a}-{b}": {"sample": paired_bootstrap(achieved[a], achieved[b]),
                                "dataset_diff": stats[a]["dataset_avg"] - stats[b]["dataset_avg"]}
                   for a, b in (TRANSFER_COMPARISONS if transfer else COMPARISONS)}
    return routes, {"n_train": len(train), "n_test": len(test), "fold_seed": seed, "weights": weights,
                    "inner_cv": cv, "cv_strengths": cv_strengths, "metrics": stats, "comparisons": comparisons,
                    "difficulty_minus_category_hybrid":
                    paired_bootstrap(achieved["hybrid_difficulty"], achieved["hybrid_category"])}


def aggregate(splits):
    """Mean ± std over official splits and seeds whose paired 95% interval excludes zero."""
    first = next(iter(splits.values()))
    means = {}
    for method in first["metrics"]:
        sample = [s["metrics"][method]["sample_avg"] for s in splits.values()]
        dataset = [s["metrics"][method]["dataset_avg"] for s in splits.values()]
        means[method] = {"sample_avg": float(np.mean(sample)), "dataset_avg": float(np.mean(dataset)),
                         "sample_std": float(np.std(sample)), "dataset_std": float(np.std(dataset))}
    comparisons = {}
    for name in first["comparisons"]:
        rows = {seed: s["comparisons"][name] for seed, s in splits.items()}
        comparisons[name] = {
            "sample_mean": float(np.mean([row["sample"]["mean"] for row in rows.values()])),
            "dataset_mean": float(np.mean([row["dataset_diff"] for row in rows.values()])),
            "positive_seeds": [int(seed) for seed, row in rows.items() if row["sample"]["ci95"][0] > 0],
            "negative_seeds": [int(seed) for seed, row in rows.items() if row["sample"]["ci95"][1] < 0],
        }
    weights = {method: {int(seed): s["weights"][method] for seed, s in splits.items()} for method in HYBRIDS}
    return means, comparisons, weights


def comparison_label(name):
    a, b = name.split("-")
    return f"{LABELS[a]} − {LABELS[b]}"


def interval(stats):
    low, high = stats["ci95"]
    return f"{100 * stats['mean']:+.2f} [{100 * low:+.2f}, {100 * high:+.2f}]"


def weight_curve(values):
    return " · ".join(f"{weight:g}: {value:.3%}" for weight, value in zip(KNN_WEIGHTS, values))


def report(result):
    means, comparisons = result["means"], result["comparisons"]
    transfer, protocol = result["transfer"], result["protocol"]
    shown = [m for m in METHOD_ORDER if m in means]
    mean_rows = [[LABELS[m], f"{means[m]['sample_avg']:.2%} ± {100 * means[m]['sample_std']:.2f}",
                  f"{means[m]['dataset_avg']:.2%} ± {100 * means[m]['dataset_std']:.2f}"] for m in shown]
    comparison_rows = [[comparison_label(name), f"{100 * row['sample_mean']:+.2f}", f"{100 * row['dataset_mean']:+.2f}",
                        seed_list(row["positive_seeds"]), seed_list(row["negative_seeds"])]
                       for name, row in comparisons.items()]
    weight_rows = [[seed, *[f"{split['weights'][m]:g}" for m in HYBRIDS],
                    *[weight_curve(split["inner_cv"][m]) for m in HYBRIDS]] for seed, split in result["per_seed"].items()]
    transfer_methods = [m for m in METHOD_ORDER if m in transfer["metrics"]]
    transfer_rows = [[LABELS[m], f"{transfer['metrics'][m]['sample_avg']:.2%}",
                      interval(transfer["metrics"][m]["diff_vs_prefix_category"]),
                      interval(transfer["metrics"][m]["diff_vs_knn"])] for m in transfer_methods]
    transfer_pairs = [[comparison_label(name), interval(row["sample"])] for name, row in transfer["comparisons"].items()]
    strengths = list(map(strength_label, STRENGTHS))
    strength_rows = [[VIEW_LABELS[view], row["selected"], *[f"{row['mean_by_strength'][s]:.3%}" for s in strengths]]
                     for view, row in transfer["cv_strengths"].items()]
    transfer_weights = [[LABELS[m], f"{transfer['weights'][m]:g}", weight_curve(transfer["inner_cv"][m])] for m in HYBRIDS]
    sections = [
        "# E05 ikincil analizler",
        "## kNN karışımları · beş resmî bölmenin ortalaması",
        "Karışımlar baş+son görünümünü kullanır: kNN'nin model başarı tahmini ile Laya tablosunun tahmini "
        "`w · kNN + (1 − w) · tablo` olarak birleştirilir. Kategori karışımı kategori tablosunu, kategori × zorluk "
        "karışımı 30 sözde gözlemle kategoriye çekilmiş kategori × zorluk tablosunu kullanır (30'dan az eğitim örneği "
        "olan hücrede kategori ortalaması). `w` her bölmenin eğitim sorgularında beş katlı doğrulamayla seçilir. "
        "Karışımlar ve kNN eşitlikte eğitimdeki ortalama başarısı yüksek modeli seçer; A–D tablo kolları "
        "eğitimdeki Best Single'ı, o da yoksa en küçük model sırasını seçer.",
        markdown_table(["Yöntem", "Sample-Avg ± SS (puan)", "Dataset-Avg ± SS (puan)"], mean_rows),
        "Resmî bölmelerde A'nın seçimleri E04-A'nın kayıtlı seçimleriyle, kNN'nin seçimleri tek başına kNN "
        "taban çizgisinin kayıtlı seçimleriyle birebir aynıdır (doğrulandı).",
        "## Temel karşılaştırmalar",
        "Sample-Avg farkları her bölmede 2.000 eşleştirilmiş sorgu örneklemiyle test edilir. "
        "GA > 0 ve GA < 0 sütunları %95 aralığı sıfırı dışarıda bırakan bölmeleri gösterir. "
        "Dataset-Avg farkı yalnız ortalama olarak verilir.",
        markdown_table(["Kıyas", "Δ Sample-Avg (puan)", "Δ Dataset-Avg (puan)", "GA > 0", "GA < 0"], comparison_rows),
        "## Seçilen kNN ağırlıkları",
        "Eğitim içi doğrulamada her ağırlığın havuzlanmış ortalama sorgu başarısı da verilir. "
        "Eşitlikte daha yüksek kNN ağırlığı seçilir.",
        markdown_table(["Seed", "w · kategori", "w · kategori × zorluk", "Doğrulama · kategori",
                        "Doğrulama · kategori × zorluk"], weight_rows),
        "## Veri kümesi dışı kontrol · LiveCodeBench",
        f"Model seçimleri diğer 14 veri kümesinin {transfer['n_train']} sorgusundan öğrenilir ve LiveCodeBench'in "
        f"{transfer['n_test']} sorgusuna uygulanır. Eğitim içi doğrulamanın kat tohumu {transfer['fold_seed']}'dir. "
        "Eğitim verisi resmî bölmelerden farklı olduğu için buradaki A, E04-A'nın kendisi değil, aynı kuralın "
        "bu eğitim kümesindeki karşılığıdır. Tek veri kümesi olduğundan Dataset-Avg Sample-Avg'ye eşittir.",
        markdown_table(["Yöntem", "Sample-Avg", "Δ A (puan) [%95 GA]", "Δ kNN (puan) [%95 GA]"], transfer_rows),
        "### Kategori ortalamasına verilen ağırlık",
        markdown_table(["Görünüm", "Seçilen", *strengths], strength_rows),
        "### Seçilen kNN ağırlıkları",
        markdown_table(["Karışım", "w", "Doğrulama"], transfer_weights),
        "### Karşılaştırmalar",
        markdown_table(["Kıyas", "Δ Sample-Avg (puan) [%95 GA]"], transfer_pairs),
        f"Bootstrap: {protocol['bootstrap_samples']} örneklem, tohum {protocol['bootstrap_seed']}.",
    ]
    return "\n\n".join(sections) + "\n"


def main():
    require_utf8_mode("evaluate_secondary.py")
    clock = perf_counter()
    info = run_info("evaluate_secondary.py", [EXPERIMENT / "evaluate.py", *CODE_FILES], INPUT_FILES)
    info["tokenizers"] = metadata.version("tokenizers")
    frame = load_frame()
    models = candidate_models()
    scores = frame[models].to_numpy(dtype=float)
    if not np.isin(scores, [0., 1.]).all():
        raise ValueError("Performance score matrix must be binary and complete")
    labels = pd.read_csv(PREDICTIONS).set_index(KEY)
    if not labels.index.is_unique or len(frame) != len(labels):
        raise ValueError("Invalid E05 prediction keys")
    labels = labels.loc[pd.MultiIndex.from_frame(frame[KEY])]
    signals = {view: (encode_columns(labels, view, "category", TYPES),
                      encode_columns(labels, view, "difficulty", LEVELS)) for view in ("prefix", "headtail")}
    prompts = frame.prompt.to_numpy()
    texts = np.asarray(prepare_texts(prompts, load_tokenizer())["head_tail"], dtype=object)
    keys = frame[KEY]
    data = SplitInputs(scores, signals, prompts, texts, keys, np.asarray(models))
    comparison = pd.read_csv(KNN_ROUTES)
    e04 = pd.read_csv(E04_ROUTES, usecols=[*ROUTE_KEY, "E04-A_model", "E04-A_score"])
    for checkpoint in (comparison, e04):
        if set(checkpoint.seed) != set(SPLIT_SEEDS):
            raise ValueError("Baseline split seeds differ from the protocol")
    routes = []
    splits = {}
    verified = {"knn_headtail": 0, "prefix_category": 0}
    for seed, mask in load_test_masks(frame).items():
        train, test = np.flatnonzero(~mask), np.flatnonzero(mask)
        test_keys, scores_test = keys.iloc[test], scores[test]
        neighbors = aligned(comparison.loc[comparison.seed == seed], test_keys, KEY)
        expected = {"knn_headtail": checked_models(neighbors, "head_tail_model", "head_tail_score", scores_test, models)}
        e04_orders = []
        for order in range(3):
            order_keys = test_keys.assign(seed=seed, option_order=order)
            prior = aligned(e04.loc[(e04.seed == seed) & (e04.option_order == order)], order_keys, ROUTE_KEY)
            e04_orders.append(checked_models(prior, "E04-A_model", "E04-A_score", scores_test, models))
        expected["prefix_category"] = np.stack(e04_orders)
        rows, splits[seed] = evaluate_split(data, train, test, seed, expected=expected)
        rows.insert(0, "seed", seed)
        ref = neighbors["head_tail_score"].to_numpy()
        if not np.array_equal(rows.knn_headtail.to_numpy(), ref):
            raise RuntimeError("kNN endpoint failed to reproduce the standalone baseline")
        for method, reference in expected.items():
            verified[method] += reference.size
        routes.append(rows)
        print("Completed official split", seed, splits[seed]["weights"], flush=True)
    means, comparisons, weights = aggregate(splits)
    holdout = frame.dataset_id.eq(HELD_DATASET).to_numpy()
    transfer_rows, transfer = evaluate_split(data, np.flatnonzero(~holdout), np.flatnonzero(holdout),
                                             seed=TRANSFER_FOLD_SEED, transfer=True)
    print("Completed LiveCodeBench transfer", transfer["weights"], transfer["cv_strengths"], flush=True)
    protocol = {
        "queries": len(frame), "models": models, "split_seeds": SPLIT_SEEDS, "option_orders": 3,
        "hybrid_view": "headtail", "hybrid_tables": {m: strength_label(s) for m, s in HYBRIDS.items()},
        "knn": {"k": K, "tokenizer_revision": TOKENIZER_REVISION, "text": "head_tail (first 211 + last 212 tokens)"},
        "knn_weights": list(KNN_WEIGHTS), "min_train_queries": MIN_SUPPORT, "inner_folds": FOLDS,
        "fold_seeding": f"{FOLD_SEEDING} The same folds select the kNN weight. "
                        f"The LiveCodeBench transfer uses fold seed {TRANSFER_FOLD_SEED}.",
        "tie_rules": TIE_RULES,
        "transfer": {"held_out_dataset": HELD_DATASET, "fold_seed": TRANSFER_FOLD_SEED,
                     "train_queries": transfer["n_train"], "test_queries": transfer["n_test"],
                     "category_prior_strengths": list(map(strength_label, STRENGTHS)),
                     "note": "prefix_category is the A rule refit on 14 datasets, not E04-A"},
        "bootstrap_samples": BOOTSTRAP_SAMPLES, "bootstrap_seed": BOOTSTRAP_SEED,
        "verified_knn_routes": verified["knn_headtail"], "verified_e04_routes": verified["prefix_category"],
    }
    result = {"protocol": protocol, "knn_weights": KNN_WEIGHTS, "means": means, "comparisons": comparisons,
              "selected_knn_weights": weights, "per_seed": splits, "transfer_dataset": HELD_DATASET,
              "transfer": transfer}
    finish_info(info, clock, scores)
    targets = {"hybrid_scores.csv.gz": "artifacts", "transfer_scores.csv.gz": "artifacts",
               "secondary_summary.json": "results", "secondary_tables.md": "results",
               "secondary_run_info.json": "results"}
    with TemporaryDirectory(dir=EXPERIMENT, prefix=".evaluate-secondary-") as folder:
        stage = Path(folder)
        pd.concat(routes).to_csv(stage / "hybrid_scores.csv.gz", index=False,
                                 compression={"method": "gzip", "mtime": 0}, lineterminator="\n")
        transfer_rows.to_csv(stage / "transfer_scores.csv.gz", index=False,
                             compression={"method": "gzip", "mtime": 0}, lineterminator="\n")
        (stage / "secondary_summary.json").write_text(
            json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
        (stage / "secondary_tables.md").write_text(report(result), encoding="utf-8")
        (stage / "secondary_run_info.json").write_text(
            json.dumps(info, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
        for file, folder_name in targets.items():
            os.replace(stage / file, EXPERIMENT / folder_name / file)
    print(json.dumps(means, indent=2))
    print(f"Saved E05 secondary results in {info['elapsed_seconds']:.0f} s", flush=True)


if __name__ == "__main__":
    main()
