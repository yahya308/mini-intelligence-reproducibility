"""Validate E06 routes, score them against the original matrix and compare paired queries."""

import json
import os
from datetime import datetime, timezone
from hashlib import sha256
from importlib import metadata
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from data import E05, EXPERIMENT, FRESH_DATASET, KEY, SPLIT_SEEDS, TRANSFER_DATASET, candidate_models, load_data
from knn_baseline import load_tokenizer, prepare_texts, select_models
from shared.metrics import BOOTSTRAP_SAMPLES, BOOTSTRAP_SEED, dataset_avg, markdown_table
from provenance import loaded_sources, start_record

ARMS = ["A_raw", "B_raw", "A_gate", "B_gate"]
REFERENCES = ["best_outer", "best_fit", "knn_prefix", "knn_headtail", "e05_hybrid"]
LABELS = {
    "A_raw": "A · dondurulmuş", "B_raw": "B · kısmi fine-tuning",
    "A_gate": "A · eşikli", "B_gate": "B · eşikli",
    "best_outer": "Best Single · dış eğitim", "best_fit": "Best Single · ağırlıkların eğitildiği altküme",
    "knn_prefix": "E05 kNN · baş", "knn_headtail": "E05 kNN · baş+son",
    "e05_hybrid": "E05 hibrit · baş+son",
}
# Transfer table rows: E05 methods re-run here are not E05 results (see REFERENCE_SOURCES).
TRANSFER_LABELS = {
    **LABELS,
    "knn_prefix": "E05 kNN · baş (iki kümede yeniden uygulandı)",
    "knn_headtail": "E05 kNN · baş+son (ARC'de yeniden uygulandı)",
    "e05_hybrid": "E05 hibrit · baş+son (ARC için yeniden uygulandı)",
}
RECOMPUTED_KNN = "recomputed in E06 with E05 knn_baseline.select_models on the E06 transfer training rows"
REFERENCE_SOURCES = {
    "official_splits": {"best_outer": "computed in E06, checked equal to E05 artifacts/hybrid_scores.csv.gz best_single",
                        "knn_prefix": "E05 artifacts/knn_scores.csv", "knn_headtail": "E05 artifacts/knn_scores.csv",
                        "e05_hybrid": "E05 artifacts/hybrid_scores.csv.gz"},
    TRANSFER_DATASET: {"best_outer": "computed in E06, checked equal to E05 artifacts/transfer_scores.csv.gz best_single",
                       "knn_prefix": RECOMPUTED_KNN, "knn_headtail": "E05 artifacts/transfer_scores.csv.gz",
                       "e05_hybrid": "E05 artifacts/transfer_scores.csv.gz"},
    FRESH_DATASET: {"best_outer": "computed in E06", "knn_prefix": RECOMPUTED_KNN, "knn_headtail": RECOMPUTED_KNN,
                    "e05_hybrid": "E06 compare_e05_arc.py: E05 hybrid refit without ARC, applied to ARC "
                                  "(artifacts/arc_e05_hybrid.csv)"},
}
ARTIFACTS = EXPERIMENT / "artifacts"
ROUTES = ARTIFACTS / "e06_routes.csv.gz"
PROBS = ARTIFACTS / "e06_probabilities.npz"
TRAIN_INFO = EXPERIMENT / "results/training_info.json"
E05_ARTIFACTS = E05 / "artifacts"
ARC_HYBRID = ARTIFACTS / "arc_e05_hybrid.csv"


def align_rows(rows, keys):
    """Require exactly one archived result for each requested test query, in requested order."""
    ix = pd.MultiIndex.from_frame(keys[KEY])
    source = rows.set_index(KEY)
    if not ix.is_unique or not source.index.is_unique or len(source) != len(ix) or not ix.isin(source.index).all():
        raise ValueError("Saved route keys differ from the test population")
    return source.loc[ix].reset_index()


def checked_outcomes(matrix, models, selected, expected=None):
    indices = pd.Index(models).get_indexer(selected)
    if (indices < 0).any() or len(indices) != matrix.shape[0]:
        raise ValueError("Invalid selected model or row count")
    achieved = matrix[np.arange(len(indices)), indices]
    if expected is not None and not np.array_equal(achieved, expected):
        raise ValueError("Saved route scores disagree with the raw outcomes")
    return achieved


def hybrid_outcomes(rows, matrix, models):
    by_order = [checked_outcomes(matrix, models, rows[f"hybrid_difficulty_model_o{i}"]) for i in range(3)]
    achieved = np.mean(by_order, axis=0)
    if not np.allclose(achieved, rows.hybrid_difficulty, atol=1e-15, rtol=0):
        raise ValueError("E05 hybrid score disagrees with its selected models")
    return achieved


def lexical_outcomes(texts, frame, train, test, models, view):
    documents = texts[view]
    y = frame[models].to_numpy()
    selected = select_models([documents[i] for i in train], y[train], [documents[i] for i in test])
    return y[test, selected]


def reference_outcomes(label, frame, train, test, models, texts, archives):
    test_frame = frame.iloc[test]
    matrix = test_frame[models].to_numpy()
    train_best = int(frame.iloc[train][models].mean().to_numpy().argmax())
    values = {"best_outer": matrix[:, train_best]}
    if label in (TRANSFER_DATASET, FRESH_DATASET):
        values["knn_prefix"] = lexical_outcomes(texts, frame, train, test, models, "prefix")
        if label == FRESH_DATASET:
            values["knn_headtail"] = lexical_outcomes(texts, frame, train, test, models, "head_tail")
            values["e05_hybrid"] = hybrid_outcomes(align_rows(archives["arc_hybrid"], test_frame), matrix, models)
            return values, models[train_best]
        old = align_rows(archives["transfer"], test_frame)
        values["knn_headtail"] = checked_outcomes(matrix, models, old.knn_headtail_model, old.knn_headtail)
    else:
        old = align_rows(archives["hybrid"].query("seed == @label"), test_frame)
        knn = align_rows(archives["knn"].query("seed == @label"), test_frame)
        values["knn_prefix"] = checked_outcomes(matrix, models, knn.prefix_model, knn.prefix_score)
        values["knn_headtail"] = checked_outcomes(matrix, models, knn.head_tail_model, knn.head_tail_score)
    values["e05_hybrid"] = hybrid_outcomes(old, matrix, models)
    if not np.array_equal(values["best_outer"], old.best_single):
        raise ValueError(f"E05 outer-training Best Single mismatch in {label}")
    return values, models[train_best]


def paired_comparisons(values, datasets):
    """Paired bootstrap intervals for sample-weighted and equal-dataset-weighted gains."""
    pairs = [("B_raw", "A_raw"), ("A_gate", "A_raw"), ("B_gate", "B_raw"), ("B_gate", "A_gate")]
    pairs.extend((arm, ref) for arm in ARMS for ref in REFERENCES if ref in values)
    diff = np.column_stack([values[arm] - values[ref] for arm, ref in pairs])
    groups = [diff[datasets == ds] for ds in np.unique(datasets)]

    def bootstrap(groups):
        rng = np.random.default_rng(BOOTSTRAP_SEED)
        draws = np.zeros((BOOTSTRAP_SAMPLES, len(pairs)))
        for group in groups:
            n = len(group)
            # A count vector represents resampling n query IDs with replacement.
            # The same sampled queries apply to every method in a paired comparison.
            for offset in range(0, BOOTSTRAP_SAMPLES, 100):
                block = draws[offset:offset + 100]
                counts = rng.multinomial(n, np.full(n, 1 / n), size=len(block))
                block += counts @ group / (n * len(groups))
        return np.percentile(draws, [2.5, 97.5], axis=0)

    micro = bootstrap([diff])
    macro = micro if len(groups) == 1 else bootstrap(groups)
    micro_mean = diff.mean(axis=0)
    macro_mean = np.mean([group.mean(axis=0) for group in groups], axis=0)
    return {
        arm + "-" + ref: {"sample_diff": micro_mean[i], "sample_ci95": micro[:, i].tolist(),
                           "dataset_diff": macro_mean[i], "dataset_ci95": macro[:, i].tolist()}
        for i, (arm, ref) in enumerate(pairs)
    }


def probability_metrics(probabilities, outcomes):
    if probabilities.shape != outcomes.shape or not np.isfinite(probabilities).all():
        raise ValueError("Invalid probability matrix shape or values")
    if (probabilities < 0).any() or (probabilities > 1).any():
        raise ValueError("Predictions must lie in [0, 1]")
    p = np.clip(probabilities.astype(float), 1e-12, 1-1e-12)
    log_loss = -(outcomes * np.log(p) + (1 - outcomes) * np.log1p(-p))
    return {"brier": float(np.mean((probabilities - outcomes)**2)), "log_loss": float(log_loss.mean())}


def gating_effect(routes, arm, values):
    raw = values[f"{arm}_raw"]
    gate = values[f"{arm}_gate"]
    changed = routes[f"{arm}_raw_model"] != routes[f"{arm}_gate_model"]
    if not (routes.loc[changed, f"{arm}_gate_model"] == routes.loc[changed, "best_model"]).all():
        raise ValueError("Fallback chose a model other than its fit-only Best Single")
    result = {"changed_model": int(changed.sum()), "gained": int((gate > raw).sum()),
              "lost": int((gate < raw).sum()), "n": len(gate)}
    indicator = f"{arm}_fallback"
    if indicator in routes:
        if not routes[indicator].isin([True, False]).all() or (changed & ~routes[indicator].astype(bool)).any():
            raise ValueError("Invalid fallback indicator")
        result["triggered"] = int(routes[indicator].sum())
    return result


def evaluate():
    from train import inner_partition

    frame, splits = load_data()
    models = candidate_models()
    texts = prepare_texts(frame.prompt.tolist(), load_tokenizer())
    predictions = pd.read_csv(ROUTES, dtype={"split_id": str})
    archives = {
        "hybrid": pd.read_csv(E05_ARTIFACTS / "hybrid_scores.csv.gz", dtype={"seed": str}),
        "transfer": pd.read_csv(E05_ARTIFACTS / "transfer_scores.csv.gz"),
        "knn": pd.read_csv(E05_ARTIFACTS / "knn_scores.csv", dtype={"seed": str}),
        "arc_hybrid": pd.read_csv(ARC_HYBRID),
    }
    if set(predictions.split_id) != set(splits):
        raise ValueError("Predictions do not cover exactly the seven E06 splits")
    training = json.loads(TRAIN_INFO.read_text(encoding="utf8"))
    for path in (ROUTES, PROBS):
        if sha256(path.read_bytes()).hexdigest() != training["outputs_sha256"][path.name]:
            raise ValueError(f"Mismatched training artifact {path.name}")
    with np.load(PROBS, allow_pickle=False) as arrays:
        if arrays["model_names"].tolist() != models:
            raise ValueError("Probability matrix candidate order differs from benchmark")
        for column in ["split_id", *KEY]:
            if not np.array_equal(arrays[column], predictions[column].to_numpy()):
                raise ValueError(f"Probability matrix and saved route keys disagree on {column}")
        probs = {arm: arrays[arm] for arm in ("A", "B")}
    if any(prob.shape != (len(predictions), len(models)) for prob in probs.values()):
        raise ValueError("Prediction rows or candidates missing")
    predictions["_prob_row"] = np.arange(len(predictions))
    all_rows = []
    summaries = {}
    for label, (train, test) in splits.items():
        test_frame = frame.iloc[test]
        routes = align_rows(predictions.loc[predictions.split_id == label], test_frame)
        matrix = test_frame[models].to_numpy()
        values, outer_best = reference_outcomes(label, frame, train, test, models, texts, archives)
        for arm in ARMS:
            values[arm] = checked_outcomes(matrix, models, routes[f"{arm}_model"], routes[f"{arm}_score"])
        fit, validation = inner_partition(train, frame.prompt.to_numpy(), int(label) if label.isdigit() else 42)
        fit_best = frame.iloc[fit][models].mean().idxmax()
        metadata = training["per_split"][label]
        if (not routes.best_model.eq(fit_best).all() or fit_best != metadata["fit_best_model"]
                or outer_best != metadata["outer_train_best_model"]):
            raise ValueError(f"Best Single disagrees with its fitting population on {label}")
        values["best_fit"] = checked_outcomes(matrix, models, routes.best_model, routes.best_score)
        probability_stats = {}
        for arm in probs:
            p = probs[arm][routes._prob_row]
            probability_stats[arm] = probability_metrics(p, matrix)
            raw = p.argmax(axis=1)
            fit_index = models.index(fit_best)
            selected_threshold = metadata["arms"][arm]["threshold"]
            threshold = np.inf if selected_threshold == "always_fallback" else float(selected_threshold)
            fallback = p.max(axis=1) - p[:, fit_index] < threshold
            for suffix, choices in (("raw", raw), ("gate", np.where(fallback, fit_index, raw))):
                if not np.array_equal(np.asarray(models)[choices], routes[f"{arm}_{suffix}_model"]):
                    raise ValueError(f"{arm} {suffix} choices disagree with saved probabilities on {label}")
            if not np.array_equal(fallback, routes[f"{arm}_fallback"]):
                raise ValueError(f"{arm} fallback count disagrees with saved probabilities on {label}")
        datasets = test_frame.dataset_id.to_numpy()
        metrics = {name: {"sample_avg": score.mean(), "dataset_avg": dataset_avg(score, datasets)}
                   for name, score in values.items()}
        summaries[label] = {
            "n_outer_train": len(train), "n_fit": len(fit), "n_validation": len(validation),
            "n_test": len(test), "best_outer_model": outer_best,
            "best_fit_model": routes.best_model.iloc[0], "metrics": metrics,
            "paired": paired_comparisons(values, datasets), "probabilities": probability_stats,
            "fallback": {arm: gating_effect(routes, arm, values) for arm in probs},
        }
        all_rows.append(routes[["split_id", *KEY]].assign(**values))
    official = [summaries[str(seed)] for seed in SPLIT_SEEDS]
    methods = official[0]["metrics"]
    means = {m: {metric: float(np.mean([s["metrics"][m][metric] for s in official]))
                 for metric in ("sample_avg", "dataset_avg")} for m in methods}
    if not (np.isclose(means["knn_prefix"]["sample_avg"], 0.693106, atol=0.000005) and
            np.isclose(means["e05_hybrid"]["sample_avg"], 0.697301, atol=0.000005)):
        raise ValueError("Saved E05 baselines differ from the published results")
    inputs = [ROUTES, PROBS, TRAIN_INFO, ARC_HYBRID, E05_ARTIFACTS / "hybrid_scores.csv.gz",
              E05_ARTIFACTS / "transfer_scores.csv.gz", E05_ARTIFACTS / "knn_scores.csv"]
    out = {"official_means": means, "per_split": summaries, "reference_sources": REFERENCE_SOURCES,
           "bootstrap": {"draws": BOOTSTRAP_SAMPLES, "seed": BOOTSTRAP_SEED, "unit": "query",
                         "dataset_avg": "stratified resampling within each dataset"},
           "input_sha256": {p.name: sha256(p.read_bytes()).hexdigest() for p in inputs}}
    return out, pd.concat(all_rows, ignore_index=True)


def report(summary):
    means = summary["official_means"]
    per_split = summary["per_split"]
    sections = ["# E06 değerlendirme", "## Beş resmî bölmenin ortalaması",
                markdown_table(["Yöntem", "Sample-Avg", "Dataset-Avg"],
                               [[LABELS[m], f"{means[m]['sample_avg']:.2%}", f"{means[m]['dataset_avg']:.2%}"]
                                for m in ARMS + REFERENCES])]
    rows = []
    for seed in SPLIT_SEEDS:
        result = per_split[str(seed)]
        stats = result["paired"]["B_raw-A_raw"]
        ci = stats["sample_ci95"]
        rows.append([seed, result["n_test"], *[f"{result['metrics'][m]['sample_avg']:.2%}" for m in ARMS],
                     f"{100*stats['sample_diff']:+.2f}", f"[{100*ci[0]:+.2f}, {100*ci[1]:+.2f}]"])
    sections.extend(["## Birincil eşleştirilmiş kıyas",
                     markdown_table(["Tohum", "Sorgu", "A", "B", "Eşikli A", "Eşikli B",
                                     "B − A (puan)", "%95 GA"], rows)])
    rows = []
    for m in ARMS + REFERENCES:
        row = [TRANSFER_LABELS[m]]
        for label in (TRANSFER_DATASET, FRESH_DATASET):
            metrics = per_split[label]["metrics"].get(m)
            row.append("—" if metrics is None else f"{metrics['sample_avg']:.2%}")
        rows.append(row)
    sections.extend(["## Eğitim dışında bırakılan veri kümeleri", markdown_table(["Yöntem", "LiveCodeBench", "ARC-Challenge"], rows),
                     "Her iki aktarım kümesinde tek veri kümesi bulunduğundan Sample-Avg ve Dataset-Avg aynıdır.",
                     "“Yeniden uygulandı” işaretli değerler E05 sonucu değildir; E05 yöntemi bu deneyde aynı aktarım "
                     "eğitim kümesiyle yeniden çalıştırıldı. LiveCodeBench'teki E05 kNN · baş+son ve E05 hibrit "
                     "değerleri E05'in kayıtlı aktarım çıktısından okunur.",
                     "## Eşiğin değiştirdiği kararlar"])
    rows = []
    for label, result in per_split.items():
        for arm, gate in result["fallback"].items():
            rows.append([label, arm, gate["n"], gate.get("triggered", "—"), gate["changed_model"], gate["gained"], gate["lost"]])
    sections.append(markdown_table(["Bölme", "Kol", "Sorgu", "Eşik tetiklendi", "Model değişti", "Düzeltti", "Bozdu"], rows))
    sections.append("Tüm yöntemlerin sorgu ve veri kümesi ağırlıklı eşleştirilmiş farkları, %95 aralıklar ve 20 adayın başarı tahminleri üzerinde ortalanmış Brier ve log kayıpları summary.json dosyasındadır. Beş resmî test bölmesi örtüşür.")
    return "\n\n".join(sections) + "\n"


def main():
    info = start_record("evaluate.py")
    summary, rows = evaluate()
    info.update(finished_utc=datetime.now(timezone.utc).isoformat(), loaded_source_sha256=loaded_sources(),
                versions={name: metadata.version(name) for name in ("numpy", "pandas", "scikit-learn", "torch")},
                inputs_sha256=summary["input_sha256"])
    results = EXPERIMENT / "results"
    results.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=EXPERIMENT) as tmp:
        stage = Path(tmp)
        (stage / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf8")
        (stage / "tables.md").write_text(report(summary), encoding="utf8")
        (stage / "run_info.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf8")
        rows.to_csv(stage / "comparison_scores.csv.gz", index=False, compression={"method":"gzip","mtime":0}, lineterminator="\n")
        os.replace(stage / "summary.json", results / "summary.json")
        os.replace(stage / "tables.md", results / "tables.md")
        os.replace(stage / "run_info.json", results / "run_info.json")
        os.replace(stage / "comparison_scores.csv.gz", ARTIFACTS / "comparison_scores.csv.gz")
    print(report(summary))


if __name__ == "__main__":
    main()
