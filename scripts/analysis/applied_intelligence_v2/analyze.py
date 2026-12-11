"""Recompute the V2 exploratory analyses using only verified cached outcomes and probabilities."""

import argparse
from hashlib import sha256
import json
import lzma
import os
from pathlib import Path
import sys
from time import perf_counter
import warnings

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

EXPERIMENTS = Path("thesis/experiments")
E07 = EXPERIMENTS / "07_deep_finetune_long_context"
E08 = EXPERIMENTS / "08_baseline_routers"
KEY = ["dataset_id", "split", "record_index"]
RUN_KEY = ["split_id", *KEY]
MATCHED = {
    "Avengers": "fair_avengers", "EmbedLLM": "fair_embedllm",
    "gte-kNN": "ctrl_gte_knn", "gte + success head": "ctrl_gte_head",
    "GraphRouter": "fair_graphrouter",
}
BASELINE = "TF-IDF classifier + lookup"
REFERENCES = ["Best Single", "True label (outer training)", "True label (fitting)", "E05 TF-IDF kNN", "E07-A"]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def index_hash(indices):
    return sha256(np.asarray(indices, dtype="<i8").tobytes()).hexdigest()


def save(out, name, rows):
    pd.DataFrame(rows).to_csv(out / (name + ".csv"), index=False, float_format="%.10g")


def score_table(path):
    frame = pd.read_csv(path, dtype={"split_id": str}).set_index(RUN_KEY)
    require(frame.index.is_unique, f"Duplicate route keys in {path.name}")
    return frame


def metrics_frame(scores, datasets):
    return pd.DataFrame(scores).assign(dataset=datasets).groupby("dataset", sort=True).mean()


def per_run_metrics(scores, datasets, split):
    grouped = metrics_frame(scores, datasets)
    return [{"split_id": split, "method": name, "dataset_avg_pct": 100 * grouped[name].mean(),
             "sample_avg_pct": 100 * np.mean(values)} for name, values in scores.items()]


def lookup(labels, datasets, source, targets, models):
    by_dataset = metrics_frame({m: labels[source, i] for i, m in enumerate(models)}, datasets[source])
    best = by_dataset.to_numpy().argmax(axis=1)
    model_by_dataset = dict(zip(by_dataset.index, best, strict=True))
    return np.asarray([model_by_dataset[dataset] for dataset in targets])


def percentile_rows(intervals, split):
    return [
        {"split_id": split, "contrast": name, "metric": metric, "difference_pp": 100 * values[metric + "_diff"],
         "lower_95_pp": 100 * values[metric + "_ci95"][0], "upper_95_pp": 100 * values[metric + "_ci95"][1]}
        for name, values in intervals.items() for metric in ("dataset", "sample")
    ]


def calibration(probabilities, outcomes, run, view, n_bins):
    p, y = probabilities.ravel().astype(float), outcomes.ravel()
    require(np.isfinite(p).all() and np.all((p >= 0) & (p <= 1)), f"Invalid probability in {run}")
    bin_id = np.minimum((n_bins * p).astype(int), n_bins - 1)
    cells = []
    ece = 0.
    for b in range(n_bins):
        mask = bin_id == b
        count = int(mask.sum())
        predicted = p[mask].mean() if count else np.nan
        observed = y[mask].mean() if count else np.nan
        if count:
            ece += count * abs(predicted - observed) / len(p)
        cells.append({"run": run, "view": view, "bin": b + 1, "bin_left": b / n_bins,
                      "bin_right": (b + 1) / n_bins, "count": count, "mean_predicted": predicted,
                      "observed": observed})
    clipped = np.clip(p, 1e-12, 1 - 1e-12)
    log_loss = -(y * np.log(clipped) + (1 - y) * np.log1p(-clipped)).mean()
    return {"run": run, "view": view, "n_predictions": len(p), "ece": ece,
            "brier": ((p - y) ** 2).mean(), "log_loss": log_loss,
            "mean_predicted": p.mean(), "observed": y.mean()}, cells


def take_positions(test, probabilities, records, models, split):
    mask = probabilities["split_id"] == split
    keyed = pd.MultiIndex.from_arrays([probabilities[key][mask] for key in KEY], names=KEY)
    take = keyed.get_indexer(pd.MultiIndex.from_frame(records.iloc[test][KEY]))
    require(keyed.is_unique and np.all(take >= 0) and len(keyed) == len(test), f"Probability keys in {split}")
    require(list(probabilities["model_names"]) == models, "Candidate order mismatch")
    return probabilities["probabilities"][mask][take]


def fixed_run_intervals(deltas, datasets, prompts, config):
    """Stratified prompt-cluster bootstrap for the average of five fixed, paired split means."""
    rng = np.random.default_rng(config["conditional_seed"])
    names = list(MATCHED)
    n_draws = config["conditional_draws"]
    draws = np.zeros((n_draws, len(names)))
    point = np.zeros(len(names))
    all_datasets = np.unique(np.concatenate([datasets[test] for test, _ in deltas.values()]))
    for dataset in all_datasets:
        blocks = [(test[datasets[test] == dataset], delta[datasets[test] == dataset])
                  for test, delta in deltas.values()]
        cluster_prompts = sorted({prompts[row] for test, _ in blocks for row in test})
        ids = {prompt: i for i, prompt in enumerate(cluster_prompts)}
        n_clusters = len(ids)
        # A draw's weight for a prompt is reused for every appearance in every split.
        numerators = np.zeros((n_clusters, len(blocks), len(names)))
        denominators = np.zeros((n_clusters, len(blocks)))
        for fold, (test, delta) in enumerate(blocks):
            index = [ids[prompts[row]] for row in test]
            np.add.at(numerators[:, fold], index, delta)
            np.add.at(denominators[:, fold], index, 1)
            point += delta.mean(axis=0)
        probabilities = np.full(n_clusters, 1 / n_clusters)
        for start in range(0, n_draws, 100):
            chunk = draws[start:start + 100]
            weights = rng.multinomial(n_clusters, probabilities, size=len(chunk))
            counts = weights @ denominators
            require(np.all(counts > 0), "Empty split-by-dataset cell in conditional bootstrap draw")
            sums = (weights @ numerators.reshape(n_clusters, -1)).reshape(len(chunk), len(blocks), len(names))
            chunk += (sums / counts[:, :, None]).sum(axis=1)
    factor = 100 / (len(deltas) * len(all_datasets))
    point *= factor
    draws *= factor
    tail = config["conditional_family_alpha"] / (2 * len(names))
    lo, hi = np.quantile(draws, [tail, 1 - tail], axis=0)
    margin = config["illustrative_margin_pp"]
    return [{"contrast": "E07-A - " + name, "dataset_avg_difference_pp": point[i],
             "simultaneous_lower_pp": lo[i], "simultaneous_upper_pp": hi[i],
             "illustrative_margin_pp": margin, "interval_inside_margin": lo[i] > -margin and hi[i] < margin,
             "lower_bound_above_negative_margin": lo[i] > -margin}
            for i, name in enumerate(names)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, type=Path, help="Public reproducibility checkout")
    input_mode = parser.add_mutually_exclusive_group(required=True)
    input_mode.add_argument("--inputs", type=Path, help="Local E07 export (refits only the small text classifier)")
    input_mode.add_argument("--cached-dir", type=Path, help="Published prompt-free inputs (verifies without fitting)")
    parser.add_argument("--validation-cache", type=Path, help="Optional directory containing the original D423 run NPZs")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.json"))
    args = parser.parse_args()
    config = read_json(args.config)
    args.out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(args.repo / "src"))
    from mirepro.bootstrap import paired_ci

    start = perf_counter()
    stages = {}
    e07, e08 = args.repo / E07, args.repo / E08
    artifacts = e07 / "artifacts"
    files = {}

    def track(path, expected=None):
        actual = digest(path)
        require(expected is None or actual == expected, f"SHA-256 mismatch for {path.name}")
        files[path.name if path.suffix != ".json" or path.parent.name != "D423" else "D423/" + path.name] = actual

    manifest_path = e07 / "results/inputs_manifest.json"
    probability_manifest_path = e07 / "results/probs_D423.json"
    probability_path = artifacts / "probs_D423.npz"
    result_paths = [artifacts / "routes.csv.gz", artifacts / "comparison_scores.csv.gz",
                    e08 / "artifacts/routes_e08.csv.gz", e07 / "results/summary.json"]
    for path in [manifest_path, probability_manifest_path, *result_paths]:
        track(path)
    manifest = read_json(manifest_path)
    saved_classifier = None
    if args.cached_dir:
        cache = args.cached_dir
        cache_manifest = cache / "SHA256.json"
        track(cache_manifest)
        supplied = read_json(cache_manifest)
        require(supplied["original_input_json_sha256"] == manifest["json_sha256"], "Wrong cached input provenance")
        for artifact in ("verification_inputs.json.xz", "classifier_labels.csv.gz", "classifier_fit_diagnostics.csv"):
            track(cache / artifact, supplied["sha256"][artifact])
        data = json.loads(lzma.decompress((cache / "verification_inputs.json.xz").read_bytes()))
        saved_classifier = score_table(cache / "classifier_labels.csv.gz")
        fit_diagnostics = pd.read_csv(cache / "classifier_fit_diagnostics.csv", dtype={"split_id": str}).set_index("split_id")
        if args.validation_cache is None:
            args.validation_cache = cache / "validation"
    else:
        raw = lzma.decompress(args.inputs.read_bytes())
        require(sha256(raw).hexdigest() == manifest["json_sha256"], "Original E07 input JSON hash mismatch")
        track(args.inputs)
        data = json.loads(raw)
    models = data["models"]
    records = pd.DataFrame({key: data["rows"][key] for key in KEY})
    require(not records.duplicated().any(), "Duplicate benchmark row key")
    datasets = records.dataset_id.to_numpy()
    clusters = np.asarray(data["rows"]["cluster" if args.cached_dir else "prompt"], dtype=object)
    labels = np.asarray([list(row) for row in data["rows"]["labels"]], dtype=np.int8)
    require(labels.shape == (len(records), 20) and np.isin(labels, [0, 1]).all(), "Invalid outcome matrix")
    prob_manifest = read_json(probability_manifest_path)
    track(probability_path, prob_manifest["sha256"])
    with np.load(probability_path, allow_pickle=False) as archive:
        probabilities = {key: archive[key] for key in archive.files}
    routes, comparison, e08_routes = map(score_table, result_paths[:3])
    e07_summary = read_json(result_paths[3])
    print("Verified input export and cached test probabilities", flush=True)
    stages["input_verification"] = perf_counter() - start

    official, transfer = config["official_splits"], config["transfer_splits"]
    summary_rows, classifier_rows, split_rows, picked_rows, confusions = [], [], [], [], []
    fallback_rows, margin_grid, cal_rows, cal_bins, official_probs = [], [], [], [], []
    paired_rows, specialization, transfer_rows, run_rows = [], [], [], []
    deltas, test_sets = {}, {}
    official_accuracy = {}
    abs_policy_rows = []
    for split in official + transfer:
        split_start = perf_counter()
        part = data["splits"][split]
        fit, valid, test, train = (np.asarray(part[k]) for k in ("fit", "valid", "test", "train"))
        run_path = e07 / "results/runs/D423" / (split + ".json")
        track(run_path)
        run = read_json(run_path)
        require(run["run_hash"] == prob_manifest["run_hashes"][split], f"Mismatched run record {split}")
        count, hashes = {"split_id": split}, {}
        for key, index in (("fit", fit), ("valid", valid), ("test", test), ("train", train)):
            value = index_hash(index)
            require(value == data["checks"]["index_sha256"][split][key], f"{split}: {key} index hash mismatch")
            count[key + "_n"], hashes[key + "_sha256"] = len(index), value
            if key != "train":
                require(value == run[key + "_index_sha256"], f"{split}: {key} differs from E07-A run")
        split_rows.append({**count, **hashes})
        part_sets = [set(index) for index in (fit, valid, test, train)]
        require(not (part_sets[0] & part_sets[1] or part_sets[2] & part_sets[3])
                and part_sets[0] | part_sets[1] == part_sets[3], f"Partition overlap or mismatch in {split}")
        require(not set(clusters[fit]).intersection(clusters[valid]), f"Prompt overlap in inner partition {split}")
        test_sets[split] = set(test)

        ds = datasets[test]
        row = np.arange(len(test))
        truth = labels[test]
        p = take_positions(test, probabilities, records, models, split)
        keyed = records.iloc[test].assign(split_id=split).reset_index(drop=True)
        idx = pd.MultiIndex.from_frame(keyed[RUN_KEY])
        a, c, r = routes.loc[idx], comparison.loc[idx], e08_routes.loc[idx]
        raw_pick = p.argmax(axis=1)
        fit_best, outer_best = labels[fit].mean(axis=0).argmax(), labels[train].mean(axis=0).argmax()
        raw_score = truth[row, raw_pick]
        fit_score, best_score = truth[:, fit_best], truth[:, outer_best]
        require(np.array_equal(raw_score, a.D423_raw_score) and np.array_equal(raw_score, r.E07A_score)
                and np.array_equal(np.asarray(models)[raw_pick], a.D423_raw_model)
                and np.array_equal(fit_score, c.best_fit) and np.array_equal(best_score, r.best_outer_score),
                f"Routes or cached outcomes differ on {split}")
        best_probability = p[row, raw_pick]
        margin = best_probability - p[:, fit_best]
        threshold = np.inf if run["threshold"] == "always_fallback" else float(run["threshold"])
        activated = margin < threshold
        gated = np.where(activated, fit_best, raw_pick)
        gate_score = truth[row, gated]
        require(np.array_equal(activated, a.D423_fallback) and np.array_equal(gate_score, a.D423_gate_score)
                and np.array_equal(np.asarray(models)[gated], a.D423_gate_model),
                f"Recorded fallback cannot be reproduced on {split}")
        top_idx, top_counts = np.unique(raw_pick, return_counts=True)
        dominant = np.argmax(top_counts)
        quantiles = dict(zip(("min", "p05", "p25", "median", "p75", "p95", "max"),
                             np.quantile(margin, [0, .05, .25, .5, .75, .95, 1]), strict=True))
        fallback_rows.append({"split_id": split, "n_test": len(test), "threshold": run["threshold"],
                              "best_fit_model": models[fit_best], "activated_n": activated.sum(),
                              "activation_pct": 100 * activated.mean(), "changed_n": (gated != raw_pick).sum(),
                              "wins": (gate_score > raw_score).sum(), "losses": (gate_score < raw_score).sum(),
                              "raw_pct": 100 * raw_score.mean(), "gated_pct": 100 * gate_score.mean(),
                              "raw_dataset_avg_pct": 100 * metrics_frame({"raw": raw_score}, ds).raw.mean(),
                              "gated_dataset_avg_pct": 100 * metrics_frame({"gate": gate_score}, ds).gate.mean(),
                              "dominant_raw_model": models[top_idx[dominant]],
                              "dominant_raw_pct": 100 * top_counts[dominant] / len(test),
                              "raw_distinct_models": len(top_idx), **quantiles})
        picked = keyed.assign(raw_model=np.asarray(models)[raw_pick], fit_best_model=models[fit_best],
                              p_raw=best_probability, p_fit_best=p[:, fit_best], margin=margin,
                              threshold=run["threshold"], activated=activated,
                              raw_score=raw_score, gated_score=gate_score, fit_best_score=fit_score,
                              best_outer_score=best_score)
        if args.validation_cache is not None:
            val_path = args.validation_cache / (split + ".npz")
            track(val_path, run["outputs"]["sha256"])
            with np.load(val_path, allow_pickle=False) as val_file:
                v = val_file["valid_probabilities"]
                require(np.array_equal(valid, val_file["valid_rows"])
                        and np.array_equal(test, val_file["test_rows"])
                        and np.array_equal(p, val_file["test_probabilities"]), f"Run cache misalignment in {split}")
            v_top = v.argmax(axis=1)
            v_row = np.arange(len(v))
            v_p = v[v_row, v_top]
            v_margin = v_p - v[:, fit_best]
            grid = config["recorded_margin_thresholds"]
            old_totals = [int(labels[valid, np.where(v_margin < (np.inf if t == "always_fallback" else float(t)),
                                                   fit_best, v_top)].sum()) for t in grid]
            require(old_totals == run["val_successes_by_threshold"] and grid[np.argmax(old_totals)] == run["threshold"],
                    f"Stored selection scores differ on {split}")
            absolute_grid = config["absolute_thresholds"]
            vals = [int(labels[valid, np.where(v_p < t, fit_best, v_top)].sum()) for t in absolute_grid]
            # Prefer the simplest, least active policy on ties.
            selected_t = absolute_grid[np.argmax(vals)]
            abs_active = best_probability < selected_t
            abs_pick = np.where(abs_active, fit_best, raw_pick)
            abs_score = truth[row, abs_pick]
            abs_policy_rows.append({"split_id": split, "validation_n": len(valid), "threshold": selected_t,
                                    "validation_accuracy_pct": 100 * max(vals) / len(valid),
                                    "activated_n": abs_active.sum(), "activation_pct": 100 * abs_active.mean(),
                                    "changed_n": (abs_pick != raw_pick).sum(), "wins": (abs_score > raw_score).sum(),
                                    "losses": (abs_score < raw_score).sum(), "raw_pct": 100 * raw_score.mean(),
                                    "gated_pct": 100 * gate_score.mean(), "absolute_pct": 100 * abs_score.mean(),
                                    "absolute_dataset_avg_pct": 100 * metrics_frame({"abs": abs_score}, ds)["abs"].mean()})
            picked = picked.assign(absolute_activated=abs_active, absolute_score=abs_score)
            margin_grid.extend({"split_id": split, "rule": rule, "threshold": t,
                                "validation_correct": n, "validation_n": len(valid)}
                               for rule, ts, totals in (("recorded_margin", grid, old_totals),
                                                        ("exploratory_absolute", absolute_grid, vals))
                               for t, n in zip(ts, totals, strict=True))
        picked_rows.append(picked)

        for view, x, y in (("all_candidates", p, truth), ("selected_argmax", best_probability, raw_score)):
            scored, cells = calibration(x, y, split, view, config["calibration_bins"])
            if view == "all_candidates":
                old = e07_summary["per_split"][split]["probabilities"]["D423"]
                require(abs(scored["brier"] - old["brier"]) < 1e-7
                        and abs(scored["log_loss"] - old["log_loss"]) < 1e-7,
                        f"Recomputed Brier or log loss differs on {split}")
            cal_rows.append(scored)
            cal_bins.extend(cells)
        if split in official:
            official_probs.append((p, truth, best_probability, raw_score))
            classes = np.unique(datasets[fit])
            if saved_classifier is None:
                vectorizer = TfidfVectorizer(**{**config["tfidf"], "ngram_range": tuple(config["tfidf"]["ngram_range"])})
                clf = LinearSVC(**config["classifier"])
                with warnings.catch_warnings():
                    warnings.simplefilter("error", ConvergenceWarning)
                    clf.fit(vectorizer.fit_transform(clusters[fit]), datasets[fit])
                predicted = clf.predict(vectorizer.transform(clusters[test]))
                diagnostics = {"vocabulary_n": len(vectorizer.vocabulary_), "iterations": clf.n_iter_}
            else:
                predicted = saved_classifier.loc[idx, "predicted_dataset"].to_numpy()
                diagnostics = fit_diagnostics.loc[split].to_dict()
            require(np.isin(predicted, classes).all(), f"Unrecognised predicted dataset in {split}")
            require(len(classes) == len(np.unique(ds)) == 15, f"Expected 15 classes for split {split}")
            classifier_rows.append({"split_id": split, "n_test": len(test),
                                    "classification_accuracy_pct": 100 * np.mean(predicted == ds),
                                    "macro_f1_pct": 100 * f1_score(ds, predicted, average="macro", labels=classes),
                                    **diagnostics})
            cm = confusion_matrix(ds, predicted, labels=classes)
            confusions.extend({"split_id": split, "actual": actual, "predicted": guess, "count": cm[i, j]}
                              for i, actual in enumerate(classes) for j, guess in enumerate(classes))
            predicted_lookup = lookup(labels, datasets, fit, predicted, models)
            fit_lookup = lookup(labels, datasets, fit, ds, models)
            outer_lookup = lookup(labels, datasets, train, ds, models)
            fit_model_indices = lookup(labels, datasets, fit, classes, models)
            outer_model_indices = lookup(labels, datasets, train, classes, models)
            run_rows.extend({"split_id": split, "dataset": dataset, "fitting_choice": models[fm],
                             "outer_training_choice": models[om]}
                            for dataset, fm, om in zip(classes, fit_model_indices, outer_model_indices, strict=True))
            scores = dict(zip([BASELINE, *REFERENCES],
                              [truth[row, predicted_lookup], best_score, truth[row, outer_lookup],
                               truth[row, fit_lookup], c.knn_prefix.to_numpy(), raw_score], strict=True))
            summary_rows.extend(per_run_metrics(scores, ds, split))
            keyed = keyed.assign(predicted_dataset=predicted, predicted_model=np.asarray(models)[predicted_lookup],
                                 fitting_label_model=np.asarray(models)[fit_lookup],
                                 outer_label_model=np.asarray(models)[outer_lookup])
            for method, score in scores.items():
                keyed[method] = score
            picked_rows[-1] = picked.merge(keyed, on=RUN_KEY, validate="one_to_one")
            pairs = {BASELINE + " - " + name: (BASELINE, name) for name in REFERENCES}
            paired_rows.extend(percentile_rows(paired_ci(scores, ds, pairs), split))
            official_accuracy[split] = {"E07-A": raw_score[ds == "livecodebench"].mean(),
                                        "Best Single": best_score[ds == "livecodebench"].mean()}
            deltas[split] = test, np.column_stack([raw_score - r[column + "_score"].to_numpy(dtype=np.int8)
                                                   for column in MATCHED.values()])
            ds_table = metrics_frame({**scores, "Per-query Oracle": truth.max(axis=1),
                                      **{"candidate:" + model: truth[:, i] for i, model in enumerate(models)}}, ds)
            specialization.append(ds_table)
        elif split == "livecodebench":
            held = {"E07-A": raw_score, "Best Single": best_score, "Dfull + fallback": a.Dfull_gate_score}
            held.update({m: r[MATCHED[m] + "_score"] for m in ("Avengers", "gte-kNN", "gte + success head")})
            transfer_rows.extend({"protocol": "Held-out transfer", "method": m, "accuracy_pct": 100 * np.mean(s)}
                                 for m, s in held.items())
        print(f"{split}: verified and analyzed in {perf_counter() - split_start:.2f} s", flush=True)
        stages[split] = perf_counter() - split_start

    for method in ("E07-A", "Best Single"):
        transfer_rows.append({"protocol": "Official test splits", "method": method,
                              "accuracy_pct": 100 * np.mean([v[method] for v in official_accuracy.values()])})
    all_p, all_y, selected_p, selected_y = (np.concatenate(blocks) for blocks in zip(*official_probs))
    for view, p, y in (("all_candidates", all_p, all_y), ("selected_argmax", selected_p, selected_y)):
        score, bins = calibration(p, y, "official_pooled", view, config["calibration_bins"])
        cal_rows.append(score)
        cal_bins.extend(bins)
        per_split = pd.DataFrame([r for r in cal_rows if r["run"] in official and r["view"] == view])
        cal_rows.append({"run": "official_split_mean", "view": view, "n_predictions": per_split.n_predictions.sum(),
                         **{k: per_split[k].mean() for k in ("ece", "brier", "log_loss", "mean_predicted", "observed")}})

    by_dataset = pd.concat(specialization).groupby(level=0).mean()
    by_dataset["Dataset Oracle"] = by_dataset.filter(like="candidate:").max(axis=1)
    by_dataset.drop(columns=by_dataset.filter(like="candidate:").columns, inplace=True)
    by_dataset["e07_minus_best_pp"] = 100 * (by_dataset["E07-A"] - by_dataset["Best Single"])
    by_dataset["contribution_pp"] = by_dataset["e07_minus_best_pp"] / len(by_dataset)
    by_dataset["share_of_net_gain"] = by_dataset["contribution_pp"] / by_dataset["contribution_pp"].sum()
    by_dataset["classifier_minus_fit_label_pp"] = 100 * (by_dataset[BASELINE] - by_dataset["True label (fitting)"])
    by_dataset.to_csv(args.out / "specialization_by_dataset.csv", float_format="%.10g")
    average = by_dataset.mean()
    gain = average["E07-A"] - average["Best Single"]
    specialization_summary = {
        **{name: 100 * average[name] for name in [BASELINE, *REFERENCES, "Dataset Oracle", "Per-query Oracle"]},
        "lookup_share_of_e07_net_gain_pct": 100 * (average["True label (outer training)"] - average["Best Single"]) / gain,
        "classifier_share_of_e07_net_gain_pct": 100 * (average[BASELINE] - average["Best Single"]) / gain,
        "mbpp_humaneval_share_of_e07_net_gain_pct": 100 * by_dataset.loc[["mbpp", "humaneval"], "share_of_net_gain"].sum(),
    }
    save(args.out, "specialization_summary", [specialization_summary])
    accuracy = pd.DataFrame(summary_rows)
    agg = accuracy.groupby("method", sort=False)[["dataset_avg_pct", "sample_avg_pct"]]
    pd.concat([agg.mean().add_suffix("_mean"), agg.std(ddof=0).add_suffix("_sd")], axis=1).to_csv(
        args.out / "routing_summary.csv", float_format="%.10g")
    classification = pd.DataFrame(classifier_rows)
    cls_metrics = classification[["classification_accuracy_pct", "macro_f1_pct"]]
    cls_summary = [{"metric": m, "mean_pct": cls_metrics[m].mean(), "population_sd_pp": cls_metrics[m].std(ddof=0)}
                   for m in cls_metrics.columns]
    overlap = [{"split_a": a, "split_b": b, "intersecting_test_records": len(test_sets[a] & test_sets[b])}
               for i, a in enumerate(official) for b in official[i + 1:]]
    cond_start = perf_counter()
    with threadpool_limits(limits=1):
        conditional = fixed_run_intervals(deltas, datasets, clusters, config)
    stages["conditional_bootstrap"] = perf_counter() - cond_start
    for name, output in (
        ("routing_per_split", summary_rows), ("classification_per_split", classifier_rows),
        ("classification_summary", cls_summary), ("classification_confusions", confusions),
        ("paired_baseline_intervals", paired_rows), ("conditional_intervals", conditional),
        ("partition_records", split_rows), ("test_overlap", overlap), ("lookup_models", run_rows),
        ("calibration_metrics", cal_rows), ("calibration_bins", cal_bins), ("livecodebench_protocols", transfer_rows),
        ("recorded_fallback", fallback_rows),
    ):
        save(args.out, name, output)
    if abs_policy_rows:
        save(args.out, "absolute_fallback", abs_policy_rows)
        save(args.out, "validation_threshold_grid", margin_grid)
    pd.concat(picked_rows, ignore_index=True).to_csv(args.out / "per_query.csv.gz", index=False,
                                                     compression={"method": "gzip", "mtime": 0})
    (args.out / "run_manifest.json").write_text(json.dumps({
        "file_sha256": files, "input_json_sha256": manifest["json_sha256"], "config": config,
        "python": sys.version, "stage_wall_seconds": stages, "total_wall_seconds": perf_counter() - start,
        "official_test_records": len(set.union(*(test_sets[s] for s in official))),
        "official_test_distinct_within_dataset_prompts": len({(datasets[i], clusters[i])
            for i in set.union(*(test_sets[s] for s in official))}),
        "classifier_source": "stored predictions" if args.cached_dir else "refitted from local prompts",
        "validation_cache_used": args.validation_cache is not None,
    }, indent=2) + "\n", encoding="utf-8")
    print(f"All outputs generated in {perf_counter() - start:.2f} s", flush=True)


if __name__ == "__main__":
    main()
