"""E07-A and E07-B evaluation (README "E07-A ve E07-B (20 Kasım 2026, ön kayıt)"). CPU only; no model is trained.

Steps:
  1. copy the downloaded per-run probability files (validation + test) into the gitignored .cache/runs/<arm>/,
     verify each against its run record's SHA-256 and write results/e07b_inputs_manifest.json;
  2. load E07's input context (E06 loader, verified against E06's records) and E05's prefix texts;
  3. per run: E05 TF-IDF kNN on the run's fit rows (leakage asserted), w chosen on the inner validation rows,
     E07-B and its preregistered variants, sanity checks (w = 1 is E07-A, w = 0 is E05's kNN routing, the
     fit + validation pool reproduces E05's recorded kNN);
  4. E06 paired bootstrap contrasts (E07 scoring.py), Turkish tables, summary and small artifacts.

Refuses to run on a Git tree with tracked changes (E06 provenance). Run from the repository root:

    .venv\\Scripts\\python.exe -X utf8 thesis\\experiments\\07_deep_finetune_long_context\\run_e07b.py
"""

import argparse
import os
import shutil
import sys
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from pipeline import (ARMS, E05, E06, OFFICIAL, REAL, SPLIT_ORDER, _atomic, file_sha256, read_json, save_npz,
                      utc_now, write_json)
import e07b_blend as eb  # noqa: E402
import scoring  # noqa: E402  (imports E06 evaluate, which puts E05 and the thesis folder on sys.path)
from scoring import paired_ci, subset_accuracy, summarize_pairs  # noqa: E402
from shared.metrics import BOOTSTRAP_SAMPLES, BOOTSTRAP_SEED, dataset_avg, markdown_table, reference_scores  # noqa: E402

TRANSFER = ("livecodebench", "arcc")
DOWNLOAD_NOTE = ("Modal Volume e07-runs:/l40s_full_bf16_gc2048/.cache/runs/<arm>/<split>.npz, downloaded to "
                 "%TEMP%/e07_cache_runs/<arm>/<split>.npz (20 Kasım 2026)")
REF_COLUMNS = ("best_outer", "best_fit", "knn_prefix", "knn_headtail", "e05_hybrid", "E06_A_raw", "E06_A_gate",
               "E06_B_raw", "E06_B_gate", "Dfull_raw", "Dfull_gate")
KNN_K = (eb.K_PRIMARY, *eb.K_SENSITIVITY)
LABELS = {
    "A_raw": "E07-A · D423 ham", "A_gate": "E07-A · eşikli",
    "knn": "kNN · baş, k = 32, fit havuzu", "knn_fv": "kNN · baş, k = 32, fit + doğrulama havuzu",
    "B_raw": "E07-B · karışım (birincil)", "B_gate": "E07-B · eşikli (b)", "B_bce": "E07-B · w BCE ile (a)",
    "B_fv": "E07-B · test komşuları fit + doğrulama",
    **{f"B_k{k}": f"E07-B · k = {k} (d)" for k in eb.K_SENSITIVITY},
    **{f"knn_k{k}": f"kNN · baş, k = {k}, fit havuzu" for k in eb.K_SENSITIVITY},
    "E06_A_raw": "E06-A (kayıtlı)", "E06_B_raw": "E06-B (kayıtlı; Mini-Intelligence v1)",
    "E06_A_gate": "E06-A · eşikli (kayıtlı)", "E06_B_gate": "E06-B · eşikli (kayıtlı)",
    "Dfull_raw": "Dfull · derin, tam", "Dfull_gate": "Dfull · eşikli",
    "best_outer": "Best Single · dış eğitim", "best_fit": "Best Single · %85 eğitim kısmı",
    "knn_prefix": "E05 kNN · baş (kayıtlı)", "knn_headtail": "E05 kNN · baş+son", "e05_hybrid": "E05 hibrit",
    "oracle": "Oracle (sorgu bazında)", "dataset_oracle": "Dataset-Oracle (test kümesinde)",
}
MAIN_METHODS = ("A_raw", "A_gate", "knn", "knn_fv", "B_raw", "B_gate", "B_bce", "B_fv",
                *(f"B_k{k}" for k in eb.K_SENSITIVITY), *(f"knn_k{k}" for k in eb.K_SENSITIVITY),
                "E06_A_raw", "E06_B_raw", "Dfull_raw", "best_outer", "knn_prefix", "knn_headtail", "e05_hybrid",
                "oracle", "dataset_oracle")
PRIMARY = {"B_raw-A_raw": ("B_raw", "A_raw")}
SECONDARY = {f"{a}-{b}": (a, b) for a, b in (
    ("B_raw", "knn_prefix"), ("B_raw", "e05_hybrid"), ("B_raw", "best_outer"), ("A_raw", "E06_B_raw"),
    ("B_raw", "E06_B_raw"), ("A_raw", "E06_A_raw"), ("B_raw", "Dfull_raw"), ("B_gate", "A_gate"),
    ("B_gate", "B_raw"), ("B_raw", "knn"), ("A_raw", "knn"))}
EXTRA = {f"{a}-{b}": (a, b) for a, b in (
    ("B_bce", "A_raw"), ("B_fv", "A_raw"), *((f"B_k{k}", "A_raw") for k in eb.K_SENSITIVITY),
    ("B_raw", "knn_fv"), ("A_raw", "knn_prefix"), ("knn", "knn_prefix"), ("knn_fv", "knn_prefix"),
    ("A_raw", "best_outer"), ("A_gate", "best_outer"), ("B_gate", "best_outer"), ("knn", "best_outer"),
    ("knn_fv", "best_outer"), ("B_gate", "E06_B_raw"), ("A_gate", "A_raw"))}
ALL_PAIRS = {**PRIMARY, **SECONDARY, **EXTRA}
SUBSET_PAIRS = {k: ALL_PAIRS[k] for k in ("B_raw-A_raw", "B_raw-knn", "A_raw-knn")}
SUBSET_METHODS = ("A_raw", "A_gate", "knn", "knn_fv", "B_raw", "B_gate", "E06_B_raw", "best_outer")
DATASET_METHODS = ("A_raw", "knn", "knn_fv", "B_raw", "B_gate", "E06_B_raw", "best_outer", "dataset_oracle")
PROB_METHODS = ("A", "kNN", "B", "B_bce", "kNN_fv", "B_fv")


def log(message):
    print(message, flush=True)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--inputs", default="bench", help="'bench' (E06 loader over data/) or an E07 export file")
    parser.add_argument("--source-dir", type=Path, default=Path(tempfile.gettempdir()) / "e07_cache_runs",
                        help="folder with the downloaded <arm>/<split>.npz files")
    return parser.parse_args(argv)


# --------------------------------------------------------------------------------------------- inputs

def prepare_inputs(paths, source_dir):
    """Copy (if needed) and verify the 28 per-run probability files against their run records."""
    entries = []
    for arm in ARMS:
        for label in SPLIT_ORDER:
            record = read_json(paths.run_record(arm, label))
            target, expected = paths.run_outputs(arm, label), record["outputs"]["sha256"]
            copied = False
            if not (target.exists() and file_sha256(target) == expected):
                source = Path(source_dir) / arm / f"{label}.npz"
                if not source.exists():
                    raise FileNotFoundError(f"{source} missing (download it from the e07-runs volume)")
                if file_sha256(source) != expected:
                    raise ValueError(f"{source} differs from its run record's SHA-256")
                target.parent.mkdir(parents=True, exist_ok=True)
                tmp = target.with_name(f".{target.name}.{os.getpid()}.tmp")
                try:
                    shutil.copyfile(source, tmp)
                    os.replace(tmp, target)
                finally:
                    tmp.unlink(missing_ok=True)
                copied = True
            sha = file_sha256(target)
            if sha != expected:
                raise ValueError(f"{target} differs from its run record's SHA-256")
            entries.append(dict(arm=arm, split_id=label, path=paths.relative(target), sha256=sha,
                                bytes=target.stat().st_size, run_record=paths.relative(paths.run_record(arm, label)),
                                run_hash=record["run_hash"], equals_run_record_sha256=True, copied_now=copied))
    return entries


def load_e07_outputs(paths):
    """E07's evaluated per-query scores and routes, checked against run_info_eval.json."""
    info = read_json(paths.results / "run_info_eval.json")
    out = {}
    for name in ("comparison_scores.csv.gz", "routes.csv.gz"):
        if file_sha256(paths.artifacts / name) != info["outputs_sha256"][name]:
            raise ValueError(f"{name} differs from run_info_eval.json")
        out[name] = pd.read_csv(paths.artifacts / name, dtype={"split_id": str})
    summary = read_json(paths.results / "summary.json")
    if file_sha256(paths.results / "summary.json") != info["outputs_sha256"]["summary.json"]:
        raise ValueError("summary.json differs from run_info_eval.json")
    return out["comparison_scores.csv.gz"], out["routes.csv.gz"], summary


def split_rows(table, label, keys, key):
    """Rows of ``table`` for split ``label`` in the order of ``keys``."""
    rows = table[table.split_id == label].reset_index(drop=True)
    return rows.iloc[eb.key_positions(rows, keys, key)].reset_index(drop=True)


# --------------------------------------------------------------------------------------------- one run

def evaluate_split(label, part, frame, models, texts, cache, record, artifact, refs, e07_routes, e05_prefix_models,
                   key, transfer=False, log=log):
    """Everything for one run. ``cache``: the run's D423 validation/test arrays; ``artifact``: the run's rows of
    artifacts/probs_D423.npz (dict of arrays); ``refs``/``e07_routes``: E07's evaluated rows for this run in test
    order; ``e05_prefix_models``: E05's recorded kNN prefix choices (official runs) or None."""
    clock = perf_counter()
    labels64 = frame[models].to_numpy(dtype=np.float64)
    labels32 = frame[models].to_numpy(dtype=np.float32)
    fit, valid, test, train = (np.asarray(part[name]) for name in ("fit", "valid", "test", "train"))
    names = np.asarray(models)
    sanity, extra = {}, {}

    # Inputs: rows and the committed test probabilities.
    row_checks = eb.check_cache_rows(cache, part, record)
    art_keys = pd.DataFrame({k: artifact[k] for k in key})
    take = eb.key_positions(art_keys, frame.iloc[test], key)
    test_equal = bool(np.array_equal(artifact["probabilities"][take], cache["test_probabilities"]))
    if not test_equal:
        raise ValueError(f"{label}: cached D423 test probabilities differ from artifacts/probs_D423.npz")
    row_checks.update(test_probabilities_equal_probs_D423=test_equal,
                      probs_D423_rows_in_test_order=bool(np.array_equal(take, np.arange(len(test)))))
    if set(fit) & set(valid) or set(train) & set(test) or set(train) != set(fit) | set(valid):
        raise ValueError(f"{label}: fit/validation/test rows overlap or do not cover the outer training rows")
    if transfer and frame.dataset_id.iloc[train].eq(label).any():
        raise ValueError(f"{label}: the kNN pool contains rows of the held-out dataset")
    row_checks["pool_excludes_target_dataset"] = bool(not frame.dataset_id.iloc[train].eq(label).any()) if transfer else None

    y_val, y_test = labels64[valid], labels64[test]
    datasets = frame.dataset_id.iloc[test].to_numpy()
    prior_fit, prior_train = eb.pool_prior(labels64, fit), eb.pool_prior(labels64, train)
    best = int(labels32[fit].mean(axis=0).argmax())  # E06/E07 fit-set Best Single (gated fallback)
    if best != record["best_model_index"]:
        raise ValueError(f"{label}: fit Best Single differs from the D423 record")
    p_a_val, p_a_test = cache["valid_probabilities"], cache["test_probabilities"]
    queries, nv = np.concatenate([valid, test]), len(valid)

    # kNN on the fit rows (primary pool), every k; E05's functions + the mirror for the leakage assertion.
    est = {k: eb.knn_estimates(texts, labels64, fit, queries, k) for k in KNN_K}
    mirror = eb.knn_neighbors(texts, labels64, fit, queries, KNN_K)
    leakage = {}
    for k in KNN_K:
        eb.assert_no_leakage(mirror[k][0], fit, queries)
        eb.check_knn_mirror(mirror[k][1], est[k])
        leakage[f"k{k}"] = dict(neighbors_checked=int(mirror[k][0].size), outside_fit=0, query_rows=0,
                                mirror_equals_e05=True)
    select_fit = eb.knn_select(texts, labels64, fit, queries)
    # kNN with the fit + validation pool for test queries (E05's pool; sensitivity and E05 reproduction).
    est_fv = eb.knn_estimates(texts, labels64, train, test)
    mirror_fv = eb.knn_neighbors(texts, labels64, train, test)
    eb.assert_no_leakage(mirror_fv[eb.K_PRIMARY][0], train, test)
    eb.check_knn_mirror(mirror_fv[eb.K_PRIMARY][1], est_fv)
    leakage["fv_k32"] = dict(neighbors_checked=int(mirror_fv[eb.K_PRIMARY][0].size), outside_pool=0, query_rows=0,
                             mirror_equals_e05=True)
    select_fv = eb.knn_select(texts, labels64, train, test)
    p_k_val, p_k_test = est[eb.K_PRIMARY][:nv], est[eb.K_PRIMARY][nv:]
    log(f"[{label}] kNN done ({perf_counter() - clock:.0f} s): no neighbour outside the pool, mirror = E05")

    # E07-B (primary) and its variants.
    w, val_curve = eb.select_w(p_a_val, p_k_val, y_val, prior_fit)
    p_b_val, p_b_test = eb.blend(p_a_val, p_k_val, w), eb.blend(p_a_test, p_k_test, w)
    b_raw, b_raw_val = eb.route(p_b_test, prior_fit), eb.route(p_b_val, prior_fit)
    threshold, threshold_totals = eb.select_threshold(p_b_val, b_raw_val, y_val, best)
    b_gate, b_fallback = eb.gate(p_b_test, b_raw, best, threshold)
    w_bce, bce_curve = eb.select_w_bce(p_a_val, p_k_val, y_val)
    p_b_bce = eb.blend(p_a_test, p_k_test, w_bce)
    b_bce = eb.route(p_b_bce, prior_fit)
    p_b_fv = eb.blend(p_a_test, est_fv, w)
    b_fv = eb.route(p_b_fv, prior_train)
    k_variants = {}
    for k in eb.K_SENSITIVITY:
        w_k, curve_k = eb.select_w(p_a_val, est[k][:nv], y_val, prior_fit)
        k_variants[k] = dict(w=w_k, val_curve=curve_k,
                             B=eb.route(eb.blend(p_a_test, est[k][nv:], w_k), prior_fit),
                             knn=eb.route(est[k][nv:], prior_fit))

    # E07-A = the blend at w = 1; gated with E07's recorded threshold.
    a_raw = eb.route(eb.blend(p_a_test, p_k_test, 1.0), prior_fit)
    a_threshold = scoring.threshold_value(record["threshold"])
    a_gate, a_fallback = eb.gate(p_a_test, a_raw, best, a_threshold)
    knn = select_fit[nv:]

    # Sanity checks.
    e07_a = refs["D423_raw"].to_numpy()
    sanity["w1_test_choices_equal_argmax_pA"] = bool(np.array_equal(a_raw, p_a_test.argmax(axis=1)))
    sanity["w1_test_models_equal_e07_routes"] = bool(np.array_equal(names[a_raw], e07_routes["D423_raw_model"]))
    sanity["w1_test_scores_equal_e07_D423_raw"] = bool(np.array_equal(eb.outcomes(a_raw, y_test), e07_a))
    sanity["a_gate_models_equal_e07_routes"] = bool(np.array_equal(names[a_gate], e07_routes["D423_gate_model"]))
    sanity["a_gate_scores_equal_e07_D423_gate"] = bool(np.array_equal(eb.outcomes(a_gate, y_test),
                                                                       refs["D423_gate"].to_numpy()))
    sanity["w1_valid_choices_equal_argmax_pA"] = bool(np.array_equal(
        eb.route(eb.blend(p_a_val, p_k_val, 1.0), prior_fit), p_a_val.argmax(axis=1)))
    sanity["w0_choices_equal_e05_select_models_fit_pool"] = bool(np.array_equal(
        eb.route(eb.blend(np.concatenate([p_a_val, p_a_test]), est[eb.K_PRIMARY], 0.0), prior_fit), select_fit))
    sanity["w0_choices_equal_e05_select_models_fv_pool"] = bool(np.array_equal(
        eb.route(eb.blend(p_a_test, est_fv, 0.0), prior_train), select_fv))
    sanity["knn_fv_scores_equal_e07_knn_prefix"] = bool(np.array_equal(eb.outcomes(select_fv, y_test),
                                                                        refs["knn_prefix"].to_numpy()))
    if e05_prefix_models is not None:
        same = names[select_fv] == np.asarray(e05_prefix_models)
        sanity["knn_fv_models_equal_e05_knn_scores_csv"] = bool(same.all())
        extra["knn_fv_model_differences_vs_e05"] = int((~same).sum())
    a_threshold_check, a_totals = eb.select_threshold(p_a_val, p_a_val.argmax(axis=1), y_val, best)
    extra["d423_threshold_reproduced"] = bool(scoring.threshold_value(record["threshold"]) == a_threshold_check)
    extra["d423_val_successes_by_threshold_reproduced"] = a_totals == list(record["val_successes_by_threshold"])
    extra["validation_successes_at_w1_equal_threshold0_total"] = val_curve[-1] == a_totals[-1]
    must_pass = [k for k in sanity if not k.startswith("knn_fv_")]
    failed = [k for k in must_pass if not sanity[k]]
    if failed:
        raise AssertionError(f"{label}: sanity checks failed: {failed}")

    # Test outcomes of every method (test order = part["test"]).
    values = {"A_raw": eb.outcomes(a_raw, y_test), "A_gate": eb.outcomes(a_gate, y_test),
              "knn": eb.outcomes(knn, y_test), "knn_fv": eb.outcomes(select_fv, y_test),
              "B_raw": eb.outcomes(b_raw, y_test), "B_gate": eb.outcomes(b_gate, y_test),
              "B_bce": eb.outcomes(b_bce, y_test), "B_fv": eb.outcomes(b_fv, y_test)}
    for k, variant in k_variants.items():
        values[f"B_k{k}"] = eb.outcomes(variant["B"], y_test)
        values[f"knn_k{k}"] = eb.outcomes(variant["knn"], y_test)
    for name in REF_COLUMNS:
        values[name] = refs[name].to_numpy(dtype=np.float64)
    oracle, _ = reference_scores(y_test, datasets)
    values["oracle"], values["dataset_oracle"] = oracle["query_oracle"], oracle["dataset_oracle"]
    values = {k: np.asarray(v, dtype=np.float64) for k, v in values.items()}

    content = e07_routes["content_tokens"].to_numpy()
    mask = content > 423
    test_curve = []
    for w_grid in eb.W_GRID:
        scores = eb.outcomes(eb.route(eb.blend(p_a_test, p_k_test, w_grid), prior_fit), y_test)
        test_curve.append(dict(w=w_grid, sample_avg=float(scores.mean()), dataset_avg=dataset_avg(scores, datasets)))
    from evaluate import probability_metrics  # E06
    from train import threshold_name  # E06

    probabilities = {"A": probability_metrics(p_a_test.astype(np.float64), y_test),
                     "kNN": probability_metrics(p_k_test, y_test), "B": probability_metrics(p_b_test, y_test),
                     "B_bce": probability_metrics(p_b_bce, y_test), "kNN_fv": probability_metrics(est_fv, y_test),
                     "B_fv": probability_metrics(p_b_fv, y_test)}
    result = {
        "n_fit": len(fit), "n_validation": len(valid), "n_test": len(test), "n_input_differs": int(mask.sum()),
        "fit_best_model": models[best], "rows": row_checks, "leakage": leakage, "sanity": sanity, "extra_checks": extra,
        "w": w, "w_bce": w_bce, "w_k": {str(k): v["w"] for k, v in k_variants.items()},
        "validation": {"grid": list(eb.W_GRID), "successes_by_w": val_curve, "bce_by_w": bce_curve,
                       "successes_by_w_k": {str(k): v["val_curve"] for k, v in k_variants.items()},
                       "n": nv, "a_successes_by_threshold": a_totals},
        "b_threshold": threshold_name(threshold),
        "b_val_successes_by_threshold": threshold_totals, "a_threshold": record["threshold"],
        "fallback": {"B": scoring.gating_effect(b_raw, b_gate, values["B_raw"], values["B_gate"], b_fallback),
                     "A": scoring.gating_effect(a_raw, a_gate, values["A_raw"], values["A_gate"], a_fallback)},
        "test_w_curve": test_curve,
        "metrics": {name: {"sample_avg": float(v.mean()), "dataset_avg": dataset_avg(v, datasets)}
                    for name, v in values.items()},
        "paired": paired_ci(values, datasets, ALL_PAIRS),
        "probabilities": probabilities,
        "agreement": eb.agreement(a_raw, knn, b_raw, y_test),
        "input_differs": {
            "accuracy": {m: subset_accuracy(values[m], mask) for m in SUBSET_METHODS},
            "paired_subset": paired_ci({k: v[mask] for k, v in values.items()}, datasets[mask], SUBSET_PAIRS)
            if mask.any() else {},
            "paired_complement": paired_ci({k: v[~mask] for k, v in values.items()}, datasets[~mask], SUBSET_PAIRS)},
        "per_dataset": {m: {ds: float(values[m][datasets == ds].mean()) for ds in np.unique(datasets)}
                        for m in DATASET_METHODS},
        "seconds": perf_counter() - clock,
    }
    rows = frame.iloc[test][list(key)].reset_index(drop=True)
    rows.insert(0, "split_id", label)
    rows["content_tokens"] = content
    rows["input_differs"] = mask
    rows["best_model"] = models[best]
    rows["w"] = w
    for name, choice in (("A_raw", a_raw), ("A_gate", a_gate), ("knn", knn), ("knn_fv", select_fv),
                         ("B_raw", b_raw), ("B_gate", b_gate), ("B_bce", b_bce), ("B_fv", b_fv)):
        rows[f"{name}_model"] = names[choice]
    rows["B_fallback"] = b_fallback
    for name in values:
        rows[f"{name}_score"] = values[name]
    arrays = dict(p_b=p_b_test.astype(np.float32), keys=rows[["split_id", *key]])
    log(f"[{label}] w {w}, w_bce {w_bce}, B threshold {threshold}; test A {values['A_raw'].mean():.4f}, "
        f"kNN {values['knn'].mean():.4f}, B {values['B_raw'].mean():.4f} ({result['seconds']:.0f} s)")
    return result, rows, arrays


# --------------------------------------------------------------------------------------------- summary

def summarize(per_split, official):
    methods = list(per_split[official[0]]["metrics"])
    means = {m: {f"{metric}_{stat}": float(fn([per_split[s]["metrics"][m][metric] for s in official]))
                 for metric in ("sample_avg", "dataset_avg") for stat, fn in (("mean", np.mean), ("sd", np.std))}
             for m in methods}
    pairs = summarize_pairs(per_split, official)
    subset = {
        "accuracy": {m: {k: float(np.mean([per_split[s]["input_differs"]["accuracy"][m][k] for s in official]))
                         for k in ("subset", "complement")} for m in SUBSET_METHODS},
        "paired_subset": summarize_pairs({s: {"paired": per_split[s]["input_differs"]["paired_subset"]}
                                          for s in official}, official),
        "paired_complement": summarize_pairs({s: {"paired": per_split[s]["input_differs"]["paired_complement"]}
                                              for s in official}, official)}
    per_dataset = {m: {ds: float(np.mean([per_split[s]["per_dataset"][m][ds] for s in official]))
                       for ds in per_split[official[0]]["per_dataset"][m]} for m in DATASET_METHODS}
    agreement = {}
    counts = ("n", "n_agree", "n_disagree", "b_follows_a", "b_follows_knn", "b_other", "b_same_when_agree",
              "disagree_a_right_knn_wrong", "disagree_knn_right_a_wrong", "disagree_both_right",
              "disagree_both_wrong")
    for name in counts:
        agreement[name] = int(sum(per_split[s]["agreement"][name] for s in official))
    rates = ("agree_rate", "acc_when_agree", "acc_a_when_disagree", "acc_knn_when_disagree", "acc_b_when_disagree",
             "acc_b_follows_a", "acc_b_follows_knn", "acc_b_other")
    def defined_mean(rate):
        found = [per_split[s]["agreement"][rate] for s in official if per_split[s]["agreement"][rate] is not None]
        return float(np.mean(found)) if found else None

    agreement["mean_over_splits"] = {r: defined_mean(r) for r in rates}
    curve = [{"w": w, "sample_avg": float(np.mean([per_split[s]["test_w_curve"][i]["sample_avg"] for s in official])),
              "dataset_avg": float(np.mean([per_split[s]["test_w_curve"][i]["dataset_avg"] for s in official]))}
             for i, w in enumerate(eb.W_GRID)]
    probs = {m: {k: float(np.mean([per_split[s]["probabilities"][m][k] for s in official]))
                 for k in ("brier", "log_loss")} for m in PROB_METHODS}
    return {"official_means": means, "official_pairs": pairs, "official_subset": subset,
            "official_per_dataset": per_dataset, "official_agreement": agreement, "official_test_w_curve": curve,
            "official_probabilities": probs}


def build_summary(per_split, e07_summary):
    """Official means and contrasts, the sanity overview and the chosen w; ``e07_summary`` is E07's summary.json."""
    official = [s for s in OFFICIAL if s in per_split]
    S = {"per_split": per_split, "official_splits": official, **summarize(per_split, official)}
    all_sanity = {k for s in per_split.values() for k in s["sanity"]}
    S["sanity_overall"] = {k: all(per_split[s]["sanity"].get(k, True) for s in per_split) for k in sorted(all_sanity)}
    S["sanity_overall"]["no_kNN_neighbour_outside_the_pool"] = True  # asserted per run; a violation stops the run
    S["sanity_overall"]["kNN_mirror_equals_e05_neighbor_scores"] = True
    a_diffs = [abs(per_split[s]["metrics"]["A_raw"][m] - e07_summary["per_split"][s]["metrics"]["D423_raw"][m])
               for s in per_split for m in ("sample_avg", "dataset_avg")]
    S["sanity_overall"]["A_metrics_equal_e07_summary"] = max(a_diffs) == 0.0
    S["sanity_values"] = {
        "A_raw_sample_avg": S["official_means"]["A_raw"]["sample_avg_mean"],
        "A_raw_dataset_avg": S["official_means"]["A_raw"]["dataset_avg_mean"],
        "A_max_abs_diff_vs_e07_summary": max(a_diffs),
        "knn_fv_sample_avg": S["official_means"]["knn_fv"]["sample_avg_mean"],
        "knn_fv_dataset_avg": S["official_means"]["knn_fv"]["dataset_avg_mean"],
        "e05_recorded_knn_prefix_sample_avg": S["official_means"]["knn_prefix"]["sample_avg_mean"],
        "e05_recorded_knn_prefix_dataset_avg": S["official_means"]["knn_prefix"]["dataset_avg_mean"],
        "knn_fv_model_differences_vs_e05": int(sum(per_split[s]["extra_checks"].get("knn_fv_model_differences_vs_e05", 0)
                                                   for s in official)),
    }
    S["extra_checks"] = {s: r["extra_checks"] for s, r in per_split.items()}
    S["chosen_w"] = {s: {"w": r["w"], "w_bce": r["w_bce"], **{f"w_k{k}": v for k, v in r["w_k"].items()},
                         "b_threshold": r["b_threshold"]} for s, r in per_split.items()}
    return S


# --------------------------------------------------------------------------------------------- report

def pct(x):
    return "—" if x is None else f"{100 * x:.2f}"


def signed(x):
    return f"{100 * x:+.2f}"


def ci_text(ci):
    return f"[{100 * ci[0]:+.2f}; {100 * ci[1]:+.2f}]"


def pair_label(name):
    left, right = ALL_PAIRS[name]
    return f"{LABELS[left]} − {LABELS[right]}"


def fmt_w(w):
    return f"{w:.1f}".replace(".", ",")


def report(S):
    official = S["official_splits"]
    per = S["per_split"]
    transfer = [s for s in TRANSFER if s in per]
    lines = ["# E07-A ve E07-B değerlendirmesi", "",
             "E07-A = D423 (değişmeden). E07-B = E07-A ile E05 TF-IDF kNN'nin (baş, k = 32, komşular yalnız fit "
             "satırlarından) karışımı; w her çalıştırmada iç doğrulamada seçildi (README, \"E07-A ve E07-B (20 Kasım "
             "2026, ön kayıt)\"). Bootstrap: E06'nınki (2.000 örneklem, tohum 0). Sayılar yüzde.", ""]
    rows = [[name, "geçti" if ok else "**KALDI**"] for name, ok in S["sanity_overall"].items()]
    lines += ["## Sağlık denetimleri", "", markdown_table(["Denetim (yedi çalıştırma)", "Sonuç"], rows), ""]
    sv = S["sanity_values"]
    lines += [f"- w = 1, E07-A: Sample-Avg {pct(sv['A_raw_sample_avg'])}, Dataset-Avg {pct(sv['A_raw_dataset_avg'])} "
              f"(E07 `tables.md`: 70.78 / 72.40; `summary.json` ile bölme bazında en büyük fark "
              f"{sv['A_max_abs_diff_vs_e07_summary']:.1e}).",
              f"- Fit + doğrulama havuzlu kNN tek başına: Sample-Avg {pct(sv['knn_fv_sample_avg'])}, Dataset-Avg "
              f"{pct(sv['knn_fv_dataset_avg'])} (E05: 69.31 / 70.57); E05'in kayıtlı seçimlerinden farklı sorgu: "
              f"{sv['knn_fv_model_differences_vs_e05']}.", ""]
    rows = [[s, "evet" if e["d423_threshold_reproduced"] else "hayır",
             "evet" if e["d423_val_successes_by_threshold_reproduced"] else "hayır",
             e.get("knn_fv_model_differences_vs_e05", "—")] for s, e in S["extra_checks"].items()]
    lines += ["Ek denetimler (raporlanır):", "",
              markdown_table(["Bölme", "D423 eşiği doğrulamadan yeniden üretildi",
                              "D423 `val_successes_by_threshold` yeniden üretildi",
                              "kNN (fit + doğrulama) seçimi E05'ten farklı sorgu"], rows), ""]
    rows = []
    for s in [*official, *transfer]:
        r = per[s]
        rows.append([s, fmt_w(r["w"]), fmt_w(r["w_bce"]), *[fmt_w(r["w_k"][str(k)]) for k in eb.K_SENSITIVITY],
                     r["b_threshold"], r["validation"]["n"], r["validation"]["successes_by_w"][eb.W_GRID.index(r["w"])],
                     r["validation"]["successes_by_w"][-1], r["validation"]["successes_by_w"][0]])
    lines += ["## Seçilen w (iç doğrulama)", "",
              markdown_table(["Bölme", "w (birincil)", "w (BCE, a)", *[f"w (k = {k})" for k in eb.K_SENSITIVITY],
                              "B eşiği", "Doğrulama sorgusu", "Başarı: seçilen w", "Başarı: w = 1 (A)",
                              "Başarı: w = 0 (kNN)"], rows), ""]
    rows = []
    for s in [*official, *transfer]:
        rows.append([s, *[r for r in per[s]["validation"]["successes_by_w"]]])
    lines += ["### Doğrulama eğrisi (başarı sayısı, w = 0,0 … 1,0)", "",
              markdown_table(["Bölme", *[fmt_w(w) for w in eb.W_GRID]], rows), ""]
    means = S["official_means"]
    lines += ["## Beş resmî bölmenin ortalaması", "",
              markdown_table(["Yöntem", "Sample-Avg ± SS", "Dataset-Avg ± SS"],
                             [[LABELS[m], f"{pct(means[m]['sample_avg_mean'])} ± {pct(means[m]['sample_avg_sd'])}",
                               f"{pct(means[m]['dataset_avg_mean'])} ± {pct(means[m]['dataset_avg_sd'])}"]
                              for m in MAIN_METHODS]), ""]
    cols = ("A_raw", "knn", "B_raw", "B_gate", "E06_B_raw", "best_outer", "knn_prefix")
    for metric, title in (("sample_avg", "Sample-Avg"), ("dataset_avg", "Dataset-Avg")):
        lines += [f"## Bölme bazında {title} (%)", "",
                  markdown_table(["Bölme", "Test", *[LABELS[m] for m in cols]],
                                 [[s, per[s]["n_test"], *[pct(per[s]["metrics"][m][metric]) for m in cols]]
                                  for s in official]), ""]
    pairs = S["official_pairs"]
    rows = []
    for s in official:
        p = per[s]["paired"]["B_raw-A_raw"]
        rows.append([s, signed(p["sample_diff"]), ci_text(p["sample_ci95"]), signed(p["dataset_diff"]),
                     ci_text(p["dataset_ci95"])])
    p = pairs["B_raw-A_raw"]
    rows.append(["**ortalama**", f"**{signed(p['sample']['mean_diff'])}**",
                 f"GA > 0: {', '.join(p['sample']['ci_pos']) or '—'}; GA < 0: {', '.join(p['sample']['ci_neg']) or '—'}",
                 f"**{signed(p['dataset']['mean_diff'])}**",
                 f"GA > 0: {', '.join(p['dataset']['ci_pos']) or '—'}; GA < 0: {', '.join(p['dataset']['ci_neg']) or '—'}"])
    lines += ["## Birincil kıyas: E07-B − E07-A (ham)", "",
              markdown_table(["Bölme", "Δ Sample-Avg", "%95 GA", "Δ Dataset-Avg", "%95 GA"], rows), "",
              f"Karar (≥ 3/5 bölmede aynı yönde): Sample-Avg **{p['sample']['robust']}**, Dataset-Avg "
              f"**{p['dataset']['robust']}**.", ""]

    def pair_rows(names):
        out = []
        for name in names:
            q = pairs[name]
            out.append([pair_label(name), signed(q["sample"]["mean_diff"]), ", ".join(q["sample"]["ci_pos"]) or "—",
                        ", ".join(q["sample"]["ci_neg"]) or "—", q["sample"]["robust"],
                        signed(q["dataset"]["mean_diff"]), ", ".join(q["dataset"]["ci_pos"]) or "—",
                        ", ".join(q["dataset"]["ci_neg"]) or "—", q["dataset"]["robust"]])
        return out

    head = ["Kıyas", "Δ Sample-Avg", "GA > 0", "GA < 0", "Sağlam?", "Δ Dataset-Avg", "GA > 0", "GA < 0", "Sağlam?"]
    lines += ["## İkincil kıyaslar (önceden belirlenen)", "", markdown_table(head, pair_rows(SECONDARY)), "",
              "E06-B ile kıyaslar farklı donanımlar arasındadır (E07-A: bulut L40S, bf16; E06-B: yerel RTX 4070).", "",
              "## Ek kıyaslar (varyantlar ve referanslar)", "", markdown_table(head, pair_rows(EXTRA)), ""]
    rows = []
    for s in official:
        for name in SECONDARY:
            q = per[s]["paired"][name]
            rows.append([s, pair_label(name), signed(q["sample_diff"]), ci_text(q["sample_ci95"])])
    lines += ["## İkincil kıyasların bölme bazında %95 GA'ları (Sample-Avg)", "",
              markdown_table(["Bölme", "Kıyas", "Δ (puan)", "%95 GA"], rows), ""]
    curve = S["official_test_w_curve"]
    rows = [[fmt_w(c["w"]), pct(c["sample_avg"]), pct(c["dataset_avg"]),
             *[pct(per[s]["test_w_curve"][i]["sample_avg"]) for s in [*official, *transfer]]]
            for i, c in enumerate(curve)]
    lines += ["## Testte w eğrisi (c; yalnız duyarlılık, seçimde kullanılmadı)", "",
              markdown_table(["w", "Sample-Avg (5 bölme)", "Dataset-Avg (5 bölme)",
                              *[f"{s} Sample-Avg" for s in [*official, *transfer]]], rows), "",
              "w = 0 kNN tek başına (fit havuzu), w = 1 E07-A'dır.", ""]
    ag = S["official_agreement"]
    rows = []
    for s in [*official, *transfer]:
        a = per[s]["agreement"]
        rows.append([s, a["n"], pct(a["agree_rate"]), pct(a["acc_when_agree"]), a["n_disagree"],
                     pct(a["acc_a_when_disagree"]), pct(a["acc_knn_when_disagree"]), pct(a["acc_b_when_disagree"]),
                     a["b_follows_a"], a["b_follows_knn"], a["b_other"]])
    m = ag["mean_over_splits"]
    rows.append(["**5 bölme (toplam / ortalama)**", ag["n"], pct(m["agree_rate"]), pct(m["acc_when_agree"]),
                 ag["n_disagree"], pct(m["acc_a_when_disagree"]), pct(m["acc_knn_when_disagree"]),
                 pct(m["acc_b_when_disagree"]), ag["b_follows_a"], ag["b_follows_knn"], ag["b_other"]])
    lines += ["## Uyum analizi (E07-A ile kNN, fit havuzu)", "",
              markdown_table(["Bölme", "Sorgu", "Aynı model (%)", "Doğruluk: uyuştuğunda", "Uyuşmayan",
                              "A doğruluğu", "kNN doğruluğu", "B doğruluğu", "B → A'nın modeli",
                              "B → kNN'nin modeli", "B → üçüncü model"], rows), "",
              f"Uyuşmayan sorgularda (5 bölme toplamı): yalnız A doğru {ag['disagree_a_right_knn_wrong']}, yalnız kNN "
              f"doğru {ag['disagree_knn_right_a_wrong']}, ikisi de doğru {ag['disagree_both_right']}, ikisi de yanlış "
              f"{ag['disagree_both_wrong']}. B, A'nın modelini seçtiğinde doğruluk {pct(m['acc_b_follows_a'])}, kNN'nin "
              f"modelini seçtiğinde {pct(m['acc_b_follows_knn'])} (bölme ortalaması).", ""]
    sub = S["official_subset"]
    lines += ["## Girdisi değişen sorgular (içerik > 423 token)", "",
              markdown_table(["Yöntem", "Alt küme", "Tümleyen"],
                             [[LABELS[m], pct(sub["accuracy"][m]["subset"]), pct(sub["accuracy"][m]["complement"])]
                              for m in SUBSET_METHODS]), "",
              markdown_table(["Kıyas", "Δ alt küme", "GA > 0", "GA < 0", "Δ tümleyen", "GA > 0", "GA < 0"],
                             [[pair_label(n), signed(q["sample"]["mean_diff"]), ", ".join(q["sample"]["ci_pos"]) or "—",
                               ", ".join(q["sample"]["ci_neg"]) or "—",
                               signed(sub["paired_complement"][n]["sample"]["mean_diff"]),
                               ", ".join(sub["paired_complement"][n]["sample"]["ci_pos"]) or "—",
                               ", ".join(sub["paired_complement"][n]["sample"]["ci_neg"]) or "—"]
                              for n, q in sub["paired_subset"].items()]), ""]
    per_ds = S["official_per_dataset"]
    lines += ["## Veri kümesi bazında doğruluk (beş bölmenin ortalaması, %)", "",
              markdown_table(["Veri kümesi", *[LABELS[m] for m in DATASET_METHODS]],
                             [[ds, *[pct(per_ds[m][ds]) for m in DATASET_METHODS]] for ds in sorted(per_ds["A_raw"])]),
              ""]
    probs = S["official_probabilities"]
    rows = [[s, m, f"{per[s]['probabilities'][m]['brier']:.4f}", f"{per[s]['probabilities'][m]['log_loss']:.4f}"]
            for s in [*official, *transfer] for m in PROB_METHODS]
    rows += [["**5 bölme ortalaması**", m, f"{probs[m]['brier']:.4f}", f"{probs[m]['log_loss']:.4f}"]
             for m in PROB_METHODS]
    lines += ["## Olasılık kalitesi (test; 20 aday üzerinde ortalama)", "",
              markdown_table(["Bölme", "Olasılık", "Brier", "Log kaybı"], rows), "",
              "kNN tahmini 0 ya da 1 olabilir; log kaybı E06'daki gibi 1e-12 kırpmasıyla hesaplandı.", ""]
    if transfer:
        methods = ("A_raw", "A_gate", "knn", "knn_fv", "B_raw", "B_gate", "B_bce", "B_fv",
                   *(f"B_k{k}" for k in eb.K_SENSITIVITY), "E06_A_raw", "E06_B_raw", "Dfull_raw", "best_outer",
                   "best_fit", "knn_prefix", "knn_headtail", "e05_hybrid", "oracle")
        lines += ["## Aktarım (tek veri kümesi; Sample-Avg = Dataset-Avg)", "",
                  markdown_table(["Yöntem", *transfer],
                                 [[LABELS[m], *[pct(per[s]["metrics"][m]["sample_avg"]) for s in transfer]]
                                  for m in methods]), ""]
        names = ("B_raw-A_raw", "B_gate-A_gate", "B_raw-knn", "A_raw-best_outer", "A_gate-best_outer",
                 "B_raw-best_outer", "B_gate-best_outer", "knn-best_outer", "knn_fv-best_outer", "B_raw-E06_B_raw")
        rows = [[pair_label(n), *[f"{signed(per[s]['paired'][n]['sample_diff'])} {ci_text(per[s]['paired'][n]['sample_ci95'])}"
                                  for s in transfer]] for n in names]
        lines += [markdown_table(["Kıyas", *transfer], rows), "",
                  "Aktarımda kNN · baş (kayıtlı) E06'nın dış eğitim havuzuyla yeniden hesapladığı değerdir.", ""]
    rows = [[s, "B", *[per[s]["fallback"]["B"][k] for k in ("n", "triggered", "changed_model", "gained", "lost")],
             per[s]["b_threshold"]] for s in [*official, *transfer]]
    lines += ["## Eşiğin değiştirdiği kararlar (E07-B)", "",
              markdown_table(["Bölme", "Kol", "Sorgu", "Eşik tetiklendi", "Model değişti", "Düzeltti", "Bozdu", "Eşik"],
                             rows), ""]
    rows = [[LABELS[m], pct(means[m]["sample_avg_mean"]), pct(means[m]["dataset_avg_mean"]),
             signed(means["oracle"]["sample_avg_mean"] - means[m]["sample_avg_mean"]),
             signed(means["dataset_oracle"]["dataset_avg_mean"] - means[m]["dataset_avg_mean"])]
            for m in ("A_raw", "knn", "B_raw", "best_outer")]
    lines += ["## Oracle bağlamı (beş resmî bölme)", "",
              markdown_table(["Yöntem", "Sample-Avg", "Dataset-Avg", "Oracle − yöntem (Sample)",
                              "Dataset-Oracle − yöntem (Dataset)"], rows), "",
              f"Oracle: Sample-Avg {pct(means['oracle']['sample_avg_mean'])}; Dataset-Oracle (her veri kümesinde "
              f"testte en iyi tek model): Dataset-Avg {pct(means['dataset_oracle']['dataset_avg_mean'])}. Yalnız "
              "bağlam.", ""]
    lines += ["## Literatür bağlamı (yalnız bağlam; anlamlılık iddiası yok)", "",
              "LLMRouterBench Table 13'te yayımlanan Dataset-Avg değerleri (E05 README Bulgu 9; bu repoda yeniden "
              "üretilmedi): " + ", ".join(f"{k} %{100 * v:.2f}" for k, v in scoring.TABLE13.items())
              + f". E07-A %{pct(means['A_raw']['dataset_avg_mean'])}, E07-B %{pct(means['B_raw']['dataset_avg_mean'])}.",
              ""]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------------------------- main

def main(argv=None):
    if not sys.flags.utf8_mode:
        raise RuntimeError("Run with python -X utf8 (E06 K2)")
    from provenance import loaded_sources, start_record  # E06

    args = parse_args(argv)
    record = start_record("run_e07b.py")
    if record["git"]["dirty"] is not False:
        raise RuntimeError(f"Refusing to run: the Git tree has tracked changes or Git is unavailable "
                           f"({record['git'].get('tracked_changes')}). Commit first.")
    record.update(argv=sys.argv, options={k: str(v) for k, v in vars(args).items()})
    wall = perf_counter()
    paths = REAL
    log(f"[e07b] commit {record['git']['commit']}; copying and verifying the per-run probability files")
    entries = prepare_inputs(paths, args.source_dir)
    log(f"[e07b] {len(entries)} files verified against their run records "
        f"({sum(e['copied_now'] for e in entries)} copied now)")

    from data import KEY  # E06
    from datasource import load_context
    from knn_baseline import TOKENIZER_REVISION, load_tokenizer, prepare_texts  # E05

    ctx = load_context(args.inputs)
    frame, models = ctx.frame, ctx.models
    log(f"[e07b] {len(frame)} rows from {ctx.source['kind']}; preparing E05 prefix texts")
    texts = prepare_texts(frame.prompt.tolist(), load_tokenizer())["prefix"]
    e07_scores, e07_routes, e07_summary = load_e07_outputs(paths)
    meta = read_json(paths.results / "probs_D423.json")
    if file_sha256(paths.artifacts / "probs_D423.npz") != meta["sha256"]:
        raise ValueError("artifacts/probs_D423.npz differs from results/probs_D423.json")
    with np.load(paths.artifacts / "probs_D423.npz", allow_pickle=False) as arrays:
        d423 = {k: arrays[k] for k in arrays.files}
    if d423["model_names"].tolist() != models:
        raise ValueError("Candidate order differs from probs_D423.npz")
    import evaluate as e06_evaluate  # E06

    e05_knn = pd.read_csv(E05 / "artifacts/knn_scores.csv", dtype={"seed": str})

    per_split, route_frames, prob_chunks, d423_checks = {}, [], [], {}
    for label in SPLIT_ORDER:
        part = ctx.parts[label]
        test_keys = frame.iloc[part["test"]]
        run_record = read_json(paths.run_record("D423", label))
        if run_record["run_hash"] != meta["run_hashes"][label]:
            raise ValueError(f"D423 {label}: run record differs from probs_D423.json")
        with np.load(paths.run_outputs("D423", label), allow_pickle=False) as arrays:
            cache = {k: arrays[k] for k in arrays.files}
        rows = d423["split_id"] == label
        artifact = {k: d423[k][rows] for k in ("probabilities", *KEY)}
        refs = split_rows(e07_scores, label, test_keys, KEY)
        routes = split_rows(e07_routes, label, test_keys, KEY)
        e05_models = None
        if label in OFFICIAL:
            e05_models = e06_evaluate.align_rows(e05_knn[e05_knn.seed == label], test_keys).prefix_model.to_numpy()
        result, route_rows, arrays_out = evaluate_split(label, part, frame, models, texts, cache, run_record,
                                                        artifact, refs, routes, e05_models, KEY,
                                                        transfer=label in TRANSFER)
        per_split[label] = result
        d423_checks[label] = result["rows"]
        route_frames.append(route_rows)
        prob_chunks.append(arrays_out)

    S = build_summary(per_split, e07_summary)
    S["protocol"] = {
        "readme_section": "E07-A ve E07-B (20 Kasım 2026, ön kayıt)", "w_grid": list(eb.W_GRID),
        "w_rule": "highest routed validation successes; ties to the larger w",
        "tie_rule": f"scores within {eb.TIE_ATOL} of the row maximum tie; highest kNN-pool mean success, then first index",
        "knn": {"source": "E05 knn_baseline.neighbor_scores / select_models", "view": "prefix", "k": eb.K_PRIMARY,
                "k_sensitivity": list(eb.K_SENSITIVITY), "pool_primary": "the run's fit rows (validation and test queries)",
                "pool_secondary": "fit + validation rows (test queries only; w from the primary rule)",
                "tokenizer_revision": TOKENIZER_REVISION},
        "decision_rule": "robust if the 95% CI excludes 0 in the same direction in at least 3 of the 5 official splits",
        "bootstrap": {"draws": BOOTSTRAP_SAMPLES, "seed": BOOTSTRAP_SEED, "source": "E06 evaluate.py via E07 scoring.paired_ci"},
        "table13_dataset_avg_context": scoring.TABLE13}

    # Artifacts.
    routes_all = pd.concat(route_frames, ignore_index=True)
    keys = pd.concat([c["keys"] for c in prob_chunks], ignore_index=True)
    w_rows = np.concatenate([np.full(len(c["keys"]), per_split[c["keys"].split_id.iloc[0]]["w"], dtype=np.float32)
                             for c in prob_chunks])
    probs_path = paths.artifacts / "probs_E07B.npz"
    save_npz(probs_path, probabilities=np.concatenate([c["p_b"] for c in prob_chunks]), model_names=np.asarray(models),
             split_id=keys.split_id.to_numpy(dtype=str), dataset_id=keys.dataset_id.to_numpy(dtype=str),
             split=keys.split.to_numpy(dtype=str), record_index=keys.record_index.to_numpy(dtype=np.int64), w=w_rows)
    routes_path = paths.artifacts / "e07b_routes.csv.gz"
    tmp = routes_path.with_name(f".{routes_path.name}.tmp")
    routes_all.to_csv(tmp, index=False, compression={"method": "gzip", "mtime": 0}, lineterminator="\n")
    os.replace(tmp, routes_path)
    manifest = {"written_utc": utc_now(), "git": record["git"], "source": DOWNLOAD_NOTE,
                "local_copy": ".cache/runs/<arm>/<split>.npz (gitignored)", "files": entries,
                "probs_D423_npz": {"path": "artifacts/probs_D423.npz", "sha256": meta["sha256"]},
                "d423_checks": d423_checks,
                "note": "SHA-256 of every file equals outputs.sha256 of its run record; D423's test part equals "
                        "artifacts/probs_D423.npz bit for bit; validation/test rows equal E06 inner_partition / "
                        "build_splits (index hashes and counts as in results/runs/D423/<split>.json)"}
    write_json(paths.results / "e07b_inputs_manifest.json", manifest)
    S["outputs"] = {"probs_E07B.npz": file_sha256(probs_path), "e07b_routes.csv.gz": file_sha256(routes_path)}
    write_json(paths.results / "e07b_summary.json", S)
    text = report(S)
    _atomic(paths.results / "e07b_tables.md", lambda t: t.write_text(text, encoding="utf-8"))
    from pipeline import versions

    record.update(finished_utc=utc_now(), seconds=perf_counter() - wall, versions=versions(),
                  input_source=ctx.source, loaded_source_sha256=loaded_sources(),
                  inputs_sha256={"probs_D423.npz": meta["sha256"],
                                 "e07_comparison_scores.csv.gz": file_sha256(paths.artifacts / "comparison_scores.csv.gz"),
                                 "e07_routes.csv.gz": file_sha256(paths.artifacts / "routes.csv.gz"),
                                 "e05_knn_scores.csv": file_sha256(E05 / "artifacts/knn_scores.csv"),
                                 "e06_training_info.json": file_sha256(E06 / "results/training_info.json")},
                  outputs_sha256={**S["outputs"], "e07b_summary.json": file_sha256(paths.results / "e07b_summary.json"),
                                  "e07b_tables.md": file_sha256(paths.results / "e07b_tables.md"),
                                  "e07b_inputs_manifest.json": file_sha256(paths.results / "e07b_inputs_manifest.json")})
    write_json(paths.results / "run_info_e07b.json", record)
    log(f"[e07b] done in {perf_counter() - wall:.0f} s")
    print(text)


if __name__ == "__main__":
    main()
