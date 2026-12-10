"""E07 evaluation: routed accuracy, preregistered contrasts C1-C5, paired bootstrap, the "input differs" subset,
transfer, probability quality, gated variants and the release candidate.

Conventions are E06's (evaluate.py): Sample-Avg and Dataset-Avg, paired bootstrap with 2,000 draws and seed 0 per
split (query resampling; Dataset-Avg resampled within each dataset), Brier and log loss over the 20 candidates, the
gated fallback rule. References (Best Single, E05 kNN, E05 hybrid) are recomputed with E06's
``reference_outcomes`` and checked equal to E06's saved per-query scores; E06-A/B come from E06's saved routes.
"""

import numpy as np
import pandas as pd

from pipeline import ARMS, E05, E06, OFFICIAL, SPLIT_ORDER, file_sha256, read_json

import evaluate as e06_evaluate  # noqa: E402  (E06 evaluate.py; must be E06's, see check below)

if not e06_evaluate.__file__ or E06.name not in e06_evaluate.__file__:
    raise ImportError(f"Imported the wrong evaluate module: {e06_evaluate.__file__}")
from shared.metrics import BOOTSTRAP_SAMPLES, BOOTSTRAP_SEED, dataset_avg, markdown_table  # noqa: E402

VARIANTS = ("raw", "gate")
CONTRASTS = {"C1": ("D423", "F423"), "C2": ("Ffull", "F423"), "C3": ("Dfull", "D423"),
             "C4": ("Dfull", "E06_B"), "C5": ("Dfull", "F423")}
REFERENCES = ("best_outer", "knn_prefix", "knn_headtail", "e05_hybrid")
E06_METHODS = ("E06_A_raw", "E06_B_raw", "E06_A_gate", "E06_B_gate")
ROBUST_MIN_SPLITS = 3
TABLE13 = {"RouterDC": 0.6133, "GraphRouter": 0.7029, "EmbedLLM": 0.7124, "MODEL-SAT": 0.7188, "Avengers": 0.7194}
LABELS = {
    "F423_raw": "F423 · dondurulmuş, 423", "Ffull_raw": "Ffull · dondurulmuş, tam",
    "D423_raw": "D423 · derin, 423", "Dfull_raw": "Dfull · derin, tam",
    "F423_gate": "F423 · eşikli", "Ffull_gate": "Ffull · eşikli",
    "D423_gate": "D423 · eşikli", "Dfull_gate": "Dfull · eşikli",
    "E06_A_raw": "E06-A (kayıtlı)", "E06_B_raw": "E06-B (kayıtlı)",
    "E06_A_gate": "E06-A · eşikli (kayıtlı)", "E06_B_gate": "E06-B · eşikli (kayıtlı)",
    "best_outer": "Best Single · dış eğitim", "best_fit": "Best Single · %85 eğitim kısmı",
    "knn_prefix": "E05 kNN · baş", "knn_headtail": "E05 kNN · baş+son", "e05_hybrid": "E05 hibrit",
}


def contrast_pairs(variant):
    pairs = {}
    for name, (left, right) in CONTRASTS.items():
        right_name = f"E06_B_{variant}" if right == "E06_B" else f"{right}_{variant}"
        pairs[f"{name}_{variant}"] = (f"{left}_{variant}", right_name)
    return pairs


def all_pairs():
    pairs = {**contrast_pairs("raw"), **contrast_pairs("gate")}
    for arm in ARMS:
        pairs[f"{arm}_gate-{arm}_raw"] = (f"{arm}_gate", f"{arm}_raw")
        for variant in VARIANTS:
            for ref in REFERENCES:
                pairs[f"{arm}_{variant}-{ref}"] = (f"{arm}_{variant}", ref)
    pairs["F423_raw-E06_A_raw"] = ("F423_raw", "E06_A_raw")
    pairs["F423_gate-E06_A_gate"] = ("F423_gate", "E06_A_gate")
    return pairs


def paired_ci(values, datasets, pairs):
    """E06 evaluate.paired_comparisons with the pair list as an argument (same draws, same seed, same CIs)."""
    names = list(pairs)
    diff = np.column_stack([values[a] - values[b] for a, b in pairs.values()])
    datasets = np.asarray(datasets)
    groups = [diff[datasets == ds] for ds in np.unique(datasets)]

    def bootstrap(groups):
        rng = np.random.default_rng(BOOTSTRAP_SEED)
        draws = np.zeros((BOOTSTRAP_SAMPLES, len(names)))
        for group in groups:
            n = len(group)
            for offset in range(0, BOOTSTRAP_SAMPLES, 100):
                block = draws[offset:offset + 100]
                counts = rng.multinomial(n, np.full(n, 1 / n), size=len(block))
                block += counts @ group / (n * len(groups))
        return np.percentile(draws, [2.5, 97.5], axis=0)

    micro = bootstrap([diff])
    macro = micro if len(groups) == 1 else bootstrap(groups)
    micro_mean = diff.mean(axis=0)
    macro_mean = np.mean([group.mean(axis=0) for group in groups], axis=0)
    return {name: {"sample_diff": float(micro_mean[i]), "sample_ci95": micro[:, i].tolist(),
                   "dataset_diff": float(macro_mean[i]), "dataset_ci95": macro[:, i].tolist()}
            for i, name in enumerate(names)}


def subset_accuracy(scores, mask):
    """Accuracy on the "input differs" subset (``mask``) and on its complement."""
    scores, mask = np.asarray(scores, dtype=float), np.asarray(mask, dtype=bool)
    return {"subset": float(scores[mask].mean()) if mask.any() else None, "n_subset": int(mask.sum()),
            "complement": float(scores[~mask].mean()) if (~mask).any() else None, "n_complement": int((~mask).sum())}


def ci_direction(ci):
    return "pos" if ci[0] > 0 else "neg" if ci[1] < 0 else "none"


def summarize_pairs(per_split, labels, key="paired"):
    """Mean differences over splits and the splits whose CI excludes zero, for each pair."""
    out = {}
    first = per_split[labels[0]][key]
    for name in first:
        row = {}
        for metric in ("sample", "dataset"):
            diffs = [per_split[s][key][name][f"{metric}_diff"] for s in labels]
            dirs = {s: ci_direction(per_split[s][key][name][f"{metric}_ci95"]) for s in labels}
            pos = [s for s in labels if dirs[s] == "pos"]
            neg = [s for s in labels if dirs[s] == "neg"]
            row[metric] = {"mean_diff": float(np.mean(diffs)), "ci_pos": pos, "ci_neg": neg,
                           "robust": ("positive" if len(pos) >= ROBUST_MIN_SPLITS else
                                      "negative" if len(neg) >= ROBUST_MIN_SPLITS else "no")}
        out[name] = row
    return out


def route_arm(probabilities, matrix, best, threshold):
    """E06 raw and gated choices from probabilities (train.routing_choices)."""
    from train import routing_choices  # E06

    raw, gated, fallback = routing_choices(probabilities, best, threshold)
    rows = np.arange(len(raw))
    return dict(raw=raw, gate=gated, fallback=fallback, raw_score=matrix[rows, raw], gate_score=matrix[rows, gated])


def gating_effect(raw_choice, gate_choice, raw_score, gate_score, fallback):
    changed = raw_choice != gate_choice
    return {"n": int(len(raw_choice)), "triggered": int(np.sum(fallback)), "changed_model": int(changed.sum()),
            "gained": int((gate_score > raw_score).sum()), "lost": int((gate_score < raw_score).sum())}


def threshold_value(name):
    return np.inf if name == "always_fallback" else float(name)


def load_arm(paths, arm):
    """Per-arm probability file and its run records; checks the file against the records."""
    path = paths.artifacts / f"probs_{arm}.npz"
    meta = read_json(paths.results / f"probs_{arm}.json")
    if file_sha256(path) != meta["sha256"]:
        raise ValueError(f"{path.name} differs from its manifest")
    with np.load(path, allow_pickle=False) as arrays:
        data = {k: arrays[k] for k in arrays.files}
    records = {label: read_json(paths.run_record(arm, label)) for label in meta["splits"]}
    for label, record in records.items():
        if record["run_hash"] != meta["run_hashes"][label]:
            raise ValueError(f"{arm} {label}: run record changed after the probability file was written")
    return data, records, meta


class E06Sources:
    """E06's saved per-query outcomes (comparison_scores.csv.gz), routes and probabilities."""

    def __init__(self):
        self.comparison = pd.read_csv(E06 / "artifacts/comparison_scores.csv.gz", dtype={"split_id": str})
        self.routes = pd.read_csv(E06 / "artifacts/e06_routes.csv.gz", dtype={"split_id": str})
        with np.load(E06 / "artifacts/e06_probabilities.npz", allow_pickle=False) as arrays:
            self.probabilities = {k: arrays[k] for k in arrays.files}
        self.training = read_json(E06 / "results/training_info.json")
        self.archives = {
            "hybrid": pd.read_csv(E05 / "artifacts/hybrid_scores.csv.gz", dtype={"seed": str}),
            "transfer": pd.read_csv(E05 / "artifacts/transfer_scores.csv.gz"),
            "knn": pd.read_csv(E05 / "artifacts/knn_scores.csv", dtype={"seed": str}),
            "arc_hybrid": pd.read_csv(E06 / "artifacts/arc_e05_hybrid.csv"),
        }

    def input_hashes(self):
        files = [E06 / "artifacts/comparison_scores.csv.gz", E06 / "artifacts/e06_routes.csv.gz",
                 E06 / "artifacts/e06_probabilities.npz", E06 / "results/training_info.json",
                 E06 / "artifacts/arc_e05_hybrid.csv", E05 / "artifacts/hybrid_scores.csv.gz",
                 E05 / "artifacts/transfer_scores.csv.gz", E05 / "artifacts/knn_scores.csv"]
        return {p.relative_to(E06.parent).as_posix(): file_sha256(p) for p in files}


def _positions(full, subset):
    lookup = {row: k for k, row in enumerate(full)}
    try:
        return np.asarray([lookup[row] for row in subset])
    except KeyError as error:
        raise ValueError("Evaluated test rows must be a subset of E06's test rows") from error


def evaluate(ctx, paths, content_len, eval_parts=None, texts=None, sources=None, arms=ARMS, log=print):
    """Score all arms on every split in ``eval_parts`` (default: E06's seven runs)."""
    from data import KEY  # E06

    eval_parts = eval_parts or ctx.parts
    frame, models = ctx.frame, ctx.models
    sources = sources or E06Sources()
    if texts is None:
        from knn_baseline import load_tokenizer as knn_tokenizer, prepare_texts  # E05

        texts = prepare_texts(frame.prompt.tolist(), knn_tokenizer())
    arm_data = {arm: load_arm(paths, arm) for arm in arms}
    key_index = pd.MultiIndex.from_frame(frame[KEY])
    per_split, score_rows, route_rows = {}, [], []
    sanity = {"max_abs_prob_diff": 0.0, "raw_route_differences": 0, "gate_route_differences": 0,
              "threshold_differences": [], "epoch_differences": [], "rows": 0}
    for label in [s for s in SPLIT_ORDER if s in eval_parts]:
        full, part = ctx.parts[label], eval_parts[label]
        test = np.asarray(part["test"])
        pos = _positions(full["test"], test)
        test_frame = frame.iloc[test]
        matrix = test_frame[models].to_numpy()
        datasets = test_frame.dataset_id.to_numpy()
        refs, outer_best = e06_evaluate.reference_outcomes(label, frame, full["train"], full["test"], models, texts,
                                                           sources.archives)
        values = {name: np.asarray(v)[pos] for name, v in refs.items()}
        fit_best = int(ctx.labels[full["fit"]].mean(axis=0).argmax())
        values["best_fit"] = matrix[:, fit_best]
        saved = e06_evaluate.align_rows(sources.comparison[sources.comparison.split_id == label],
                                        frame.iloc[full["test"]]).iloc[pos]
        for name in ("best_outer", "knn_prefix", "knn_headtail", "e05_hybrid", "best_fit"):
            if not np.array_equal(values[name], saved[name].to_numpy()):
                raise ValueError(f"Recomputed {name} differs from E06's saved scores on {label}")
        e06_routes = e06_evaluate.align_rows(sources.routes[sources.routes.split_id == label],
                                             frame.iloc[full["test"]]).iloc[pos].reset_index(drop=True)
        for arm in ("A", "B"):
            for variant in VARIANTS:
                values[f"E06_{arm}_{variant}"] = e06_evaluate.checked_outcomes(
                    matrix, models, e06_routes[f"{arm}_{variant}_model"], e06_routes[f"{arm}_{variant}_score"])
        e06_rows = sources.probabilities["split_id"] == label
        e06_keys = pd.MultiIndex.from_arrays([sources.probabilities[k][e06_rows] for k in KEY])
        e06_probs = {arm: sources.probabilities[arm][e06_rows][e06_keys.get_indexer(key_index[test])]
                     for arm in ("A", "B")}
        routes = test_frame[KEY].copy().reset_index(drop=True)
        routes.insert(0, "split_id", label)
        routes["content_tokens"] = content_len[test]
        routes["input_differs"] = content_len[test] > 423
        routes["best_model"] = models[fit_best]
        routes["best_score"] = matrix[:, fit_best].astype(int)
        probability_stats, gating, thresholds = {}, {}, {}
        for arm in arms:
            data, records, _ = arm_data[arm]
            record = records[label]
            rows = data["split_id"] == label
            arm_keys = pd.MultiIndex.from_arrays([data[k][rows] for k in KEY])
            take = arm_keys.get_indexer(key_index[test])
            if (take < 0).any():
                raise ValueError(f"{arm} probabilities miss test rows of {label}")
            p = data["probabilities"][rows][take]
            if record["best_model_index"] != fit_best:
                raise ValueError(f"{arm} {label}: fallback model differs from the fit-set Best Single")
            threshold = threshold_value(record["threshold"])
            thresholds[arm] = record["threshold"]
            routed = route_arm(p, matrix, fit_best, threshold)
            values[f"{arm}_raw"], values[f"{arm}_gate"] = routed["raw_score"], routed["gate_score"]
            probability_stats[arm] = e06_evaluate.probability_metrics(p, matrix)
            gating[arm] = gating_effect(routed["raw"], routed["gate"], routed["raw_score"], routed["gate_score"],
                                        routed["fallback"])
            routes[f"{arm}_fallback"] = routed["fallback"]
            for variant in VARIANTS:
                routes[f"{arm}_{variant}_model"] = np.asarray(models)[routed[variant]]
                routes[f"{arm}_{variant}_score"] = routed[f"{variant}_score"].astype(int)
            if arm == "F423":
                diff = float(np.abs(p - e06_probs["A"]).max())
                sanity["max_abs_prob_diff"] = max(sanity["max_abs_prob_diff"], diff)
                sanity["raw_route_differences"] += int((routes["F423_raw_model"] != e06_routes["A_raw_model"]).sum())
                sanity["gate_route_differences"] += int((routes["F423_gate_model"] != e06_routes["A_gate_model"]).sum())
                saved_arm = sources.training["per_split"][label]["arms"]["A"]
                if saved_arm["threshold"] != record["threshold"]:
                    sanity["threshold_differences"].append(label)
                if saved_arm["best_epoch"] != record["best_epoch"]:
                    sanity["epoch_differences"].append(label)
                sanity["rows"] += len(test)
        if "Dfull" in arms:
            probability_stats["E06_B"] = e06_evaluate.probability_metrics(e06_probs["B"], matrix)
        pairs = {k: v for k, v in all_pairs().items() if all(m in values for m in v)}
        mask = content_len[test] > 423
        contrast_only = {k: v for k, v in pairs.items() if k.startswith("C")}
        subset = {name: subset_accuracy(score, mask) for name, score in values.items()}
        subset_pairs = paired_ci({k: v[mask] for k, v in values.items()}, datasets[mask], contrast_only) if mask.any() else {}
        complement_pairs = paired_ci({k: v[~mask] for k, v in values.items()}, datasets[~mask], contrast_only)
        per_dataset = {name: {ds: float(np.mean(score[datasets == ds])) for ds in np.unique(datasets)}
                       for name, score in values.items()}
        per_split[label] = {
            "n_test": len(test), "n_input_differs": int(mask.sum()), "best_outer_model": outer_best,
            "best_fit_model": models[fit_best], "thresholds": thresholds,
            "metrics": {name: {"sample_avg": float(score.mean()), "dataset_avg": dataset_avg(score, datasets)}
                        for name, score in values.items()},
            "paired": paired_ci(values, datasets, pairs), "probabilities": probability_stats, "fallback": gating,
            "input_differs": {"accuracy": subset, "paired_subset": subset_pairs, "paired_complement": complement_pairs},
            "per_dataset": per_dataset,
        }
        score_rows.append(routes[["split_id", *KEY]].assign(**values))
        route_rows.append(routes)
        log(f"evaluated {label}: " + ", ".join(f"{a} {values[f'{a}_raw'].mean():.4f}" for a in arms))
    official = [s for s in OFFICIAL if s in per_split]
    summary = {"per_split": per_split, "official_splits": official}
    if official:
        methods = per_split[official[0]]["metrics"]
        summary["official_means"] = {
            m: {f"{metric}_{stat}": float(fn([per_split[s]["metrics"][m][metric] for s in official]))
                for metric in ("sample_avg", "dataset_avg") for stat, fn in (("mean", np.mean), ("sd", np.std))}
            for m in methods}
        summary["official_pairs"] = summarize_pairs(per_split, official)
        summary["official_subset"] = {
            "accuracy": {m: {k: float(np.mean([per_split[s]["input_differs"]["accuracy"][m][k] for s in official]))
                             for k in ("subset", "complement")}
                         for m in methods if all(per_split[s]["n_input_differs"] for s in official)},
            "paired_subset": _summarize_nested(per_split, official, "paired_subset"),
            "paired_complement": _summarize_nested(per_split, official, "paired_complement")}
        summary["official_per_dataset"] = {
            m: {ds: float(np.mean([per_split[s]["per_dataset"][m][ds] for s in official]))
                for ds in per_split[official[0]]["per_dataset"][m]} for m in methods}
    summary["release_candidate"] = release_candidate({arm: arm_data[arm][1] for arm in arms}, official)
    if "F423" in arms:
        sanity["identical_to_e06_A"] = (sanity["max_abs_prob_diff"] == 0.0 and not sanity["raw_route_differences"]
                                        and not sanity["gate_route_differences"])
        summary["f423_vs_e06_A"] = sanity
    summary["arms"] = {arm: {k: arm_data[arm][2][k] for k in ("deep_variant", "amp", "gpu", "view")}
                       for arm in arms}
    summary["bootstrap"] = {"draws": BOOTSTRAP_SAMPLES, "seed": BOOTSTRAP_SEED, "unit": "query",
                            "dataset_avg": "stratified resampling within each dataset", "source": "E06 evaluate.py"}
    summary["decision_rule"] = (f"robust if the 95% CI excludes 0 in the same direction in at least "
                                f"{ROBUST_MIN_SPLITS} of the 5 official splits (Sample-Avg primary)")
    summary["table13_dataset_avg_context"] = TABLE13
    summary["input_sha256"] = {**sources.input_hashes(),
                               **{f"probs_{arm}.npz": arm_data[arm][2]["sha256"] for arm in arms}}
    return summary, pd.concat(score_rows, ignore_index=True), pd.concat(route_rows, ignore_index=True)


def _summarize_nested(per_split, labels, key):
    if not all(per_split[s]["input_differs"][key] for s in labels):
        return {}
    wrapped = {s: {"paired": per_split[s]["input_differs"][key]} for s in labels}
    return summarize_pairs(wrapped, labels)


def release_candidate(records, official):
    """Preregistered: the arm with the lowest mean inner-validation BCE over the five official splits."""
    means = {arm: float(np.mean([recs[s]["min_val_bce"] for s in official]))
             for arm, recs in records.items() if official and all(s in recs for s in official)}
    return {"mean_val_bce": means, "arm": min(means, key=means.get) if means else None,
            "rule": "lowest mean best-epoch validation BCE over the 5 official splits (not chosen on test)"}


def pct(x):
    return "—" if x is None else f"{100 * x:.2f}"


def report(summary):
    """Turkish tables (README style)."""
    S = summary
    official = S.get("official_splits", [])
    lines = ["# E07 değerlendirme", ""]
    arms_raw = [f"{a}_raw" for a in ARMS if f"{a}_raw" in S["per_split"][next(iter(S["per_split"]))]["metrics"]]
    arms_gate = [m.replace("_raw", "_gate") for m in arms_raw]
    refs = ["E06_A_raw", "E06_B_raw", "best_outer", "knn_prefix", "knn_headtail", "e05_hybrid"]
    if official:
        means = S["official_means"]
        lines += ["## Beş resmî bölmenin ortalaması", "",
                  markdown_table(["Yöntem", "Sample-Avg ± SS", "Dataset-Avg ± SS"],
                                 [[LABELS[m], f"{pct(means[m]['sample_avg_mean'])} ± {pct(means[m]['sample_avg_sd'])}",
                                   f"{pct(means[m]['dataset_avg_mean'])} ± {pct(means[m]['dataset_avg_sd'])}"]
                                  for m in arms_raw + arms_gate + refs if m in means]), ""]
        lines += ["## Bölme bazında Sample-Avg (%)", "",
                  markdown_table(["Bölme", "Test", *[LABELS[m] for m in arms_raw + ["E06_B_raw", "best_outer"]]],
                                 [[s, S["per_split"][s]["n_test"],
                                   *[pct(S["per_split"][s]["metrics"][m]["sample_avg"])
                                     for m in arms_raw + ["E06_B_raw", "best_outer"]]] for s in official]), ""]
        pairs = S["official_pairs"]
        for variant, title in (("raw", "ham (birincil)"), ("gate", "eşikli (ikincil)")):
            rows = []
            for name in [k for k in pairs if k.startswith("C") and k.endswith(variant)]:
                p = pairs[name]
                rows.append([name, f"{100 * p['sample']['mean_diff']:+.2f}", ", ".join(p["sample"]["ci_pos"]) or "—",
                             ", ".join(p["sample"]["ci_neg"]) or "—", p["sample"]["robust"],
                             f"{100 * p['dataset']['mean_diff']:+.2f}", ", ".join(p["dataset"]["ci_pos"]) or "—",
                             ", ".join(p["dataset"]["ci_neg"]) or "—", p["dataset"]["robust"]])
            lines += [f"## Önceden belirlenen kıyaslar, {title}", "",
                      markdown_table(["Kıyas", "Δ Sample-Avg", "GA > 0", "GA < 0", "Sağlam?",
                                      "Δ Dataset-Avg", "GA > 0", "GA < 0", "Sağlam?"], rows), ""]
        rows = []
        for s in official:
            for name in [k for k in pairs if k.startswith("C") and k.endswith("raw")]:
                p = S["per_split"][s]["paired"].get(name)
                if p:
                    ci = p["sample_ci95"]
                    rows.append([s, name, f"{100 * p['sample_diff']:+.2f}", f"[{100 * ci[0]:+.2f}; {100 * ci[1]:+.2f}]"])
        lines += ["## Kıyasların bölme bazında %95 güven aralıkları (ham, Sample-Avg)", "",
                  markdown_table(["Bölme", "Kıyas", "Δ (puan)", "%95 GA"], rows), ""]
        rows = []
        for name in [k for k in pairs if not k.startswith("C")]:
            p = pairs[name]
            rows.append([name, f"{100 * p['sample']['mean_diff']:+.2f}", ", ".join(p["sample"]["ci_pos"]) or "—",
                         ", ".join(p["sample"]["ci_neg"]) or "—", f"{100 * p['dataset']['mean_diff']:+.2f}"])
        lines += ["## İkincil eşleştirilmiş farklar (beş bölmenin ortalaması)", "",
                  markdown_table(["Kıyas", "Δ Sample-Avg", "GA > 0", "GA < 0", "Δ Dataset-Avg"], rows), ""]
        sub = S["official_subset"]
        if sub["accuracy"]:
            lines += ["## Girdisi değişen sorgular (içerik > 423 token)", "",
                      markdown_table(["Yöntem", "Alt küme", "Tümleyen"],
                                     [[LABELS[m], pct(sub["accuracy"][m]["subset"]), pct(sub["accuracy"][m]["complement"])]
                                      for m in arms_raw + refs if m in sub["accuracy"]]), ""]
            rows = [[name, f"{100 * p['sample']['mean_diff']:+.2f}", ", ".join(p["sample"]["ci_pos"]) or "—",
                     ", ".join(p["sample"]["ci_neg"]) or "—",
                     f"{100 * sub['paired_complement'][name]['sample']['mean_diff']:+.2f}"]
                    for name, p in sub["paired_subset"].items() if name.endswith("raw")]
            lines += [markdown_table(["Kıyas", "Δ alt küme", "GA > 0", "GA < 0", "Δ tümleyen"], rows), ""]
        lines += ["## Veri kümesi bazında doğruluk (beş bölmenin ortalaması, %)", ""]
        per_ds = S["official_per_dataset"]
        datasets = sorted(per_ds[arms_raw[0]])
        lines += [markdown_table(["Veri kümesi", *[LABELS[m] for m in arms_raw + ["E06_B_raw", "best_outer"]]],
                                 [[ds, *[pct(per_ds[m][ds]) for m in arms_raw + ["E06_B_raw", "best_outer"]]]
                                  for ds in datasets]), ""]
    transfer = [s for s in ("livecodebench", "arcc") if s in S["per_split"]]
    if transfer:
        rows = [[LABELS[m], *[pct(S["per_split"][s]["metrics"][m]["sample_avg"]) for s in transfer]]
                for m in arms_raw + arms_gate + refs + ["best_fit"] if m in S["per_split"][transfer[0]]["metrics"]]
        lines += ["## Aktarım (tek veri kümesi; Sample-Avg = Dataset-Avg)", "",
                  markdown_table(["Yöntem", *transfer], rows), ""]
        rows = []
        for name in [k for k in all_pairs() if k.startswith("C") or k.endswith("best_outer")]:
            cells = []
            for s in transfer:
                p = S["per_split"][s]["paired"].get(name)
                cells.append("—" if p is None else f"{100 * p['sample_diff']:+.2f} [{100 * p['sample_ci95'][0]:+.2f}; "
                                                   f"{100 * p['sample_ci95'][1]:+.2f}]")
            rows.append([name, *cells])
        lines += [markdown_table(["Kıyas", *transfer], rows), ""]
    rows = []
    for s, result in S["per_split"].items():
        for arm, stats in result["probabilities"].items():
            rows.append([s, arm, f"{stats['brier']:.4f}", f"{stats['log_loss']:.4f}"])
    lines += ["## Olasılık kalitesi", "", markdown_table(["Bölme", "Kol", "Brier", "Log kaybı"], rows), ""]
    rows = [[s, arm, g["n"], g["triggered"], g["changed_model"], g["gained"], g["lost"], result["thresholds"][arm]]
            for s, result in S["per_split"].items() for arm, g in result["fallback"].items()]
    lines += ["## Eşiğin değiştirdiği kararlar", "",
              markdown_table(["Bölme", "Kol", "Sorgu", "Eşik tetiklendi", "Model değişti", "Düzeltti", "Bozdu", "Eşik"],
                             rows), ""]
    rc = S["release_candidate"]
    lines += ["## Yayın adayı (önceden belirlenen kural: en düşük ortalama iç doğrulama BCE)", "",
              markdown_table(["Kol", "Ortalama doğrulama BCE"],
                             [[arm, f"{v:.5f}"] for arm, v in rc["mean_val_bce"].items()]),
              "", f"Seçilen: **{rc['arm']}**", ""]
    if "f423_vs_e06_A" in S:
        f = S["f423_vs_e06_A"]
        lines += ["## F423 ile E06-A'nın aynılık kontrolü", "",
                  f"- {f['rows']} test satırında en büyük mutlak olasılık farkı: {f['max_abs_prob_diff']:.3g}",
                  f"- Ham seçim farkı: {f['raw_route_differences']}; eşikli seçim farkı: {f['gate_route_differences']}",
                  f"- Eşiği farklı bölmeler: {f['threshold_differences'] or 'yok'}; epoch'u farklı bölmeler: "
                  f"{f['epoch_differences'] or 'yok'}", f"- Aynı: {'evet' if f['identical_to_e06_A'] else 'hayır'}", ""]
    lines += ["## Literatür bağlamı (yalnız bağlam; anlamlılık iddiası yok)", "",
              "LLMRouterBench makalesinde yayımlanan Dataset-Avg değerleri (E05 README Bulgu 9, \"Table 13\"; bu repoda "
              "yeniden üretilmedi): " + ", ".join(f"{k} %{100 * v:.2f}" for k, v in TABLE13.items()) + ".", ""]
    return "\n".join(lines) + "\n"


def write_outputs(paths, summary, scores, routes, info):
    from pipeline import _atomic, write_json

    write_json(paths.results / "summary.json", summary)
    text = report(summary)
    _atomic(paths.results / "tables.md", lambda tmp: tmp.write_text(text, encoding="utf-8"))
    paths.artifacts.mkdir(parents=True, exist_ok=True)
    for name, frame in (("comparison_scores.csv.gz", scores), ("routes.csv.gz", routes)):
        target = paths.artifacts / name
        tmp = target.with_name(f".{name}.tmp")
        frame.to_csv(tmp, index=False, compression={"method": "gzip", "mtime": 0}, lineterminator="\n")
        tmp.replace(target)
    info["outputs_sha256"] = {name: file_sha256(paths.artifacts / name)
                              for name in ("comparison_scores.csv.gz", "routes.csv.gz")}
    info["outputs_sha256"]["summary.json"] = file_sha256(paths.results / "summary.json")
    return info


def checkpoint_manifest(paths, arms=ARMS):
    """SHA-256 manifest of every checkpoint referenced by a finished run record (files are not in Git)."""
    entries = []
    for arm in arms:
        for path in sorted((paths.results / "runs" / arm).glob("*.json")):
            record = read_json(path)
            ckpt = record.get("checkpoint")
            if not ckpt:
                entries.append(dict(arm=arm, split_id=record["split_id"], checkpoint=None, reason=record.get("checkpoint_note")))
                continue
            target = paths.root / ckpt["path"]
            present = target.exists()
            entries.append(dict(arm=arm, split_id=record["split_id"], path=ckpt["path"], sha256=ckpt["sha256"],
                                bytes=ckpt["bytes"], format=ckpt["format"], present=present,
                                verified=present and file_sha256(target) == ckpt["sha256"]))
    return {"note": "checkpoints are gitignored (upload size); this manifest records their SHA-256", "entries": entries}

