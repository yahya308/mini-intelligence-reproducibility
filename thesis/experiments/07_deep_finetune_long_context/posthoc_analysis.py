"""E07 post-hoc analysis of the 2 x 2 (NOT preregistered; written after results/tables.md and E07-B were known).

Nothing here is a preregistered contrast or changes a preregistered verdict. Sections (README "Ek hesaplar"):
  1. D423 (E07-A) - E06-B and D423 - E06-A, per-split paired bootstrap, Sample-Avg and Dataset-Avg. These two
     pairs are also E07-B's preregistered secondary contrasts; they are recomputed here with the same code and
     must equal results/e07b_summary.json exactly (the script stops otherwise), so they are not new numbers.
  2. F423 vs E06-A (same recipe, L40S vs RTX 4070): routes that changed, correctness flips in each direction,
     and the gap between the two highest predicted probabilities on changed and unchanged rows.
  3. Over-fitting curves: train and validation BCE per epoch for every deep run and the three stage-0 runs.
  4. Per-dataset deltas D423 - F423 and Dfull - D423 (five-split means), sorted.
  5. Context: Oracle and Dataset-Oracle (our labels; taken from e07b_summary.json and checked equal to E03's
     saved values) and the LLMRouterBench Table 13 Dataset-Avg values (not reproduced here).
  6. Numbers behind the interpretation notes for C2/C3 (each note is a hypothesis; nothing is tested here).
  7. LiveCodeBench transfer: what the arms route to, gating, Brier and log loss (also ARC).

Inputs (saved files only; no benchmark JSON, no model, no GPU):
- results/summary.json, results/e07b_summary.json, results/lr_selection.json, results/lr_selection/*.json,
  results/runs/<arm>/<split>.json
- artifacts/comparison_scores.csv.gz, artifacts/routes.csv.gz, artifacts/probs_F423.npz
- E06: artifacts/e06_routes.csv.gz, artifacts/e06_probabilities.npz; E03: results/summary.json
Bootstrap: E07 scoring.paired_ci (= E06 evaluate: 2,000 draws, seed 0; Dataset-Avg resampled within datasets).

Outputs (LF line endings; byte-identical on re-runs with the same inputs; no time stamps inside):
- results/posthoc.json: all numbers (accuracies as fractions; differences as fraction differences, x 100 = points)
  and the SHA-256 of every input.
- results/posthoc.md: the same numbers as Turkish tables.
The git state and the run time go to stdout only (logs/posthoc.log).

Run from the repository root:
    .venv\\Scripts\\python.exe -X utf8 thesis\\experiments\\07_deep_finetune_long_context\\posthoc_analysis.py
"""

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from pipeline import E06, EXPERIMENT, OFFICIAL, SPLIT_ORDER, file_sha256, jsonable, read_json, text_sha256, utc_now
from provenance import git_state  # noqa: E402  (E06 provenance.py, on sys.path through pipeline)
import scoring  # noqa: E402  (imports E06 evaluate; puts the thesis folder on sys.path)
from scoring import paired_ci, summarize_pairs  # noqa: E402
from shared.metrics import BOOTSTRAP_SAMPLES, BOOTSTRAP_SEED, markdown_table  # noqa: E402

E03 = EXPERIMENT.parent / "03_benchmark_informed"
RESULTS, ARTIFACTS = EXPERIMENT / "results", EXPERIMENT / "artifacts"
KEY = ["split_id", "dataset_id", "split", "record_index"]
TRANSFER = ("livecodebench", "arcc")
DEEP_ARMS = ("D423", "Dfull")
FROZEN_ARMS = ("F423", "Ffull")
SPLIT_NAMES = {"livecodebench": "LCB", "arcc": "ARC"}
E06_PAIRS = {"D423_raw-E06_B_raw": ("D423_raw", "E06_B_raw"), "D423_raw-E06_A_raw": ("D423_raw", "E06_A_raw")}
E07B_NAMES = {"D423_raw-E06_B_raw": "A_raw-E06_B_raw", "D423_raw-E06_A_raw": "A_raw-E06_A_raw"}
GAP_BINS = (0.01, 0.02, 0.05)
LAYA_FINETUNE_CONTENT = 510  # Laya's max_len 512 = [CLS] + 510 content tokens + [SEP]
ZERO_TOL = 1e-12  # per-dataset differences below this are floating-point zeros
INPUTS = {
    "summary.json": RESULTS / "summary.json",
    "e07b_summary.json": RESULTS / "e07b_summary.json",
    "lr_selection.json": RESULTS / "lr_selection.json",
    "comparison_scores.csv.gz": ARTIFACTS / "comparison_scores.csv.gz",
    "routes.csv.gz": ARTIFACTS / "routes.csv.gz",
    "probs_F423.npz": ARTIFACTS / "probs_F423.npz",
    "E06/e06_routes.csv.gz": E06 / "artifacts/e06_routes.csv.gz",
    "E06/e06_probabilities.npz": E06 / "artifacts/e06_probabilities.npz",
    "E03/summary.json": E03 / "results/summary.json",
}


# ---------------------------------------------------------------- formatting (Turkish: 70,78 and 3.524)

def num(value, digits=0):
    return f"{value:,.{digits}f}".replace(",", " ").replace(".", ",").replace(" ", ".")


def pct(value, digits=2):
    return num(100 * value, digits)


def pts(value, digits=2):
    """Signed points with a true minus sign; exact zero after rounding gets no sign."""
    text = num(abs(100 * value), digits)
    if float(f"{abs(100 * value):.{digits}f}") == 0:
        return text
    return ("+" if value > 0 else "−") + text


def ci(interval, digits=2):
    return f"[{pts(interval[0], digits)}; {pts(interval[1], digits)}]"


def dec(value, digits=4):
    return num(value, digits) if value >= 0 else "−" + num(-value, digits)


def sdec(value, digits=4):
    return ("+" if value > 0 else "") + dec(value, digits)


def seeds(labels):
    return ", ".join(labels) if labels else "—"


def robust(value):
    return {"positive": "evet (+)", "negative": "evet (−)", "no": "hayır"}[value]


def threshold(name):
    return name.replace(".", ",")


def log(message):
    print(message, flush=True)


# ---------------------------------------------------------------- loading

def load_probabilities(path, field):
    with np.load(path, allow_pickle=False) as arrays:
        keys = pd.MultiIndex.from_arrays([arrays[k] for k in KEY])
        return keys, arrays[field].astype(np.float64), [str(m) for m in arrays["model_names"]]


def aligned(frame, keys):
    """Rows of ``frame`` in the order of ``keys`` (a MultiIndex over KEY); every key must be present once."""
    index = pd.MultiIndex.from_frame(frame[KEY])
    if not index.is_unique:
        raise ValueError("duplicate keys")
    take = index.get_indexer(keys)
    if (take < 0).any():
        raise ValueError("missing keys")
    return frame.iloc[take].reset_index(drop=True)


def load_tables():
    scores = pd.read_csv(INPUTS["comparison_scores.csv.gz"], dtype={"split_id": str})
    routes = pd.read_csv(INPUTS["routes.csv.gz"], dtype={"split_id": str})
    e06_routes = pd.read_csv(INPUTS["E06/e06_routes.csv.gz"], dtype={"split_id": str})
    keys = pd.MultiIndex.from_frame(routes[KEY])
    scores = aligned(scores, keys)
    e06_routes = aligned(e06_routes, keys)
    f_keys, f_probs, models = load_probabilities(INPUTS["probs_F423.npz"], "probabilities")
    e_keys, e_probs, e_models = load_probabilities(INPUTS["E06/e06_probabilities.npz"], "A")
    if models != e_models:
        raise ValueError("model order differs between probs_F423.npz and e06_probabilities.npz")
    f_probs = f_probs[f_keys.get_indexer(keys)]
    e_probs = e_probs[e_keys.get_indexer(keys)]
    return scores, routes, e06_routes, f_probs, e_probs, models


# ---------------------------------------------------------------- 1. D423 - E06-B / E06-A

def section_d423_vs_e06(scores, summary, e07b):
    per_split = {}
    for label in OFFICIAL:
        rows = scores[scores.split_id == label]
        values = {name: rows[name].to_numpy(dtype=float) for pair in E06_PAIRS.values() for name in pair}
        per_split[label] = {"paired": paired_ci(values, rows.dataset_id.to_numpy(), E06_PAIRS), "n_test": len(rows)}
    official = summarize_pairs(per_split, list(OFFICIAL))
    max_diff = 0.0
    for name, e07b_name in E07B_NAMES.items():
        for label in OFFICIAL:
            mine, theirs = per_split[label]["paired"][name], e07b["per_split"][label]["paired"][e07b_name]
            for field in ("sample_diff", "dataset_diff"):
                max_diff = max(max_diff, abs(mine[field] - theirs[field]))
            for field in ("sample_ci95", "dataset_ci95"):
                max_diff = max(max_diff, float(np.max(np.abs(np.subtract(mine[field], theirs[field])))))
        if official[name] != e07b["official_pairs"][e07b_name]:
            raise ValueError(f"{name}: five-split summary differs from e07b_summary.json")
    if max_diff != 0.0:
        raise ValueError(f"D423 - E06 contrasts differ from e07b_summary.json (max {max_diff})")
    means = {m: summary["official_means"][m] for m in ("D423_raw", "E06_B_raw", "E06_A_raw")}
    return {"pairs": {name: {"per_split": {s: per_split[s]["paired"][name] for s in OFFICIAL},
                             "official": official[name]} for name in E06_PAIRS},
            "means": means, "n_test": {s: per_split[s]["n_test"] for s in OFFICIAL},
            "equal_to_e07b_summary": True, "e07b_names": E07B_NAMES,
            "note": "E07-A (D423) on Modal L40S, bf16; E06-A/B on the local RTX 4070 Laptop: cross-hardware"}


# ---------------------------------------------------------------- 2. F423 vs E06-A

def top2(probs):
    order = np.argsort(-probs, axis=1, kind="stable")
    rows = np.arange(len(probs))
    return order[:, 0], order[:, 1], probs[rows, order[:, 0]] - probs[rows, order[:, 1]]


def gap_stats(gap):
    return {"n": int(len(gap)), "mean": float(gap.mean()) if len(gap) else None,
            "median": float(np.median(gap)) if len(gap) else None,
            **{f"share_below_{b}": float((gap < b).mean()) if len(gap) else None for b in GAP_BINS}}


def flip_counts(changed, f_score, e_score):
    c = changed
    f_only = int((c & (f_score == 1) & (e_score == 0)).sum())
    e_only = int((c & (f_score == 0) & (e_score == 1)).sum())
    return {"n": int(len(changed)), "changed": int(c.sum()), "f423_right_e06a_wrong": f_only,
            "e06a_right_f423_wrong": e_only, "both_right": int((c & (f_score == 1) & (e_score == 1)).sum()),
            "both_wrong": int((c & (f_score == 0) & (e_score == 0)).sum()), "net_f423_minus_e06a": f_only - e_only,
            "accuracy_diff": float(f_score.mean() - e_score.mean())}


def section_sensitivity(scores, routes, e06_routes, f_probs, e_probs, models, summary):
    names = np.asarray(models)
    f_first, f_second, f_gap = top2(f_probs)
    e_first, e_second, e_gap = top2(e_probs)
    if not (np.array_equal(names[f_first], routes.F423_raw_model.to_numpy())
            and np.array_equal(names[e_first], e06_routes.A_raw_model.to_numpy())):
        raise ValueError("raw routes are not the argmax of the saved probabilities")
    f_score = scores.F423_raw.to_numpy()
    e_score = scores.E06_A_raw.to_numpy()
    if not (np.array_equal(f_score, routes.F423_raw_score.to_numpy())
            and np.array_equal(e_score, e06_routes.A_raw_score.to_numpy())):
        raise ValueError("route scores differ from comparison_scores.csv.gz")
    changed = f_first != e_first
    if int(changed.sum()) != summary["f423_vs_e06_A"]["raw_route_differences"]:
        raise ValueError("changed-route count differs from summary.json")
    abs_diff = np.abs(f_probs - e_probs)
    records = {s: read_json(RESULTS / "runs" / "F423" / f"{s}.json")["e06_A_comparison"] for s in SPLIT_ORDER}
    per_split = {}
    for label in SPLIT_ORDER:
        m = (scores.split_id == label).to_numpy()
        row = flip_counts(changed[m], f_score[m], e_score[m])
        row.update(max_abs_prob_diff=float(abs_diff[m].max()), mean_abs_prob_diff=float(abs_diff[m].mean()),
                   same_threshold=records[label]["same_threshold"], same_epoch=records[label]["same_epoch"],
                   f423_threshold=summary["per_split"][label]["thresholds"]["F423"],
                   e06a_threshold=records[label]["e06_threshold"])
        per_split[label] = row
    groups = {"official": np.isin(scores.split_id, OFFICIAL), "all": np.ones(len(scores), dtype=bool)}
    pooled = {}
    for group, m in groups.items():
        c, u = m & changed, m & ~changed
        pooled[group] = {
            **flip_counts(changed[m], f_score[m], e_score[m]),
            "gap_e06a": {"changed": gap_stats(e_gap[c]), "unchanged": gap_stats(e_gap[u])},
            "gap_f423": {"changed": gap_stats(f_gap[c]), "unchanged": gap_stats(f_gap[u])},
            "changed_f423_choice_is_e06a_second": float((f_first[c] == e_second[c]).mean()),
            "changed_e06a_choice_is_f423_second": float((e_first[c] == f_second[c]).mean()),
            "mean_abs_prob_diff": float(abs_diff[m].mean()),
        }
    return {"per_split": per_split, "pooled": pooled,
            "definitions": {"gap": "p(highest) - p(second highest) of one router's 20 probabilities",
                            "changed": "raw route of F423 differs from E06-A's saved raw route",
                            "net": "rows F423 got right and E06-A wrong minus the reverse"}}


# ---------------------------------------------------------------- 3. over-fitting curves

def curve(record, label):
    history = record["history"]
    best = record["best_epoch"]
    at = {h["epoch"]: h for h in history}
    last = history[-1]
    return {"run": label, "epochs_run": len(history), "best_epoch": best,
            "stopped_early": bool(record.get("stopped_early", False)), "min_val_bce": record["min_val_bce"],
            "train_bce": [h["train_bce"] for h in history], "val_bce": [h["val_bce"] for h in history],
            "gap_at_best": at[best]["val_bce"] - at[best]["train_bce"],
            "val_rise_best_to_last": last["val_bce"] - at[best]["val_bce"],
            "train_drop_best_to_last": at[best]["train_bce"] - last["train_bce"],
            "val_drop_epoch1_to_best": history[0]["val_bce"] - at[best]["val_bce"]}


def curve_stats(curves):
    return {"runs": len(curves),
            "best_epoch_counts": {str(e): sum(c["best_epoch"] == e for c in curves)
                                  for e in sorted({c["best_epoch"] for c in curves})},
            "stopped_early": sum(c["stopped_early"] for c in curves),
            **{f"mean_{k}": float(np.mean([c[k] for c in curves]))
               for k in ("min_val_bce", "gap_at_best", "val_rise_best_to_last", "train_drop_best_to_last",
                         "val_drop_epoch1_to_best")},
            "mean_last_train_bce": float(np.mean([c["train_bce"][-1] for c in curves])),
            "mean_last_val_bce": float(np.mean([c["val_bce"][-1] for c in curves]))}


def section_overfitting():
    runs = {arm: {s: curve(read_json(RESULTS / "runs" / arm / f"{s}.json"), s) for s in SPLIT_ORDER}
            for arm in DEEP_ARMS}
    selection = read_json(INPUTS["lr_selection.json"])
    stage0 = {}
    for lr in selection["results"]:
        path = EXPERIMENT / selection["results"][lr]["record"]
        INPUTS[f"lr_selection/{path.name}"] = path
        stage0[lr] = curve(read_json(path), lr)
    frozen = {arm: {s: {k: read_json(RESULTS / "runs" / arm / f"{s}.json")[k] for k in ("best_epoch", "min_val_bce")}
                    for s in SPLIT_ORDER} for arm in FROZEN_ARMS}
    stats = {arm: {"official": curve_stats([runs[arm][s] for s in OFFICIAL]),
                   "all": curve_stats(list(runs[arm].values()))} for arm in DEEP_ARMS}
    return {"deep_runs": runs, "deep_stats": stats, "stage0": stage0, "stage0_grid": selection["grid"],
            "chosen_lr": selection["chosen_lr"], "frozen_heads": frozen,
            "note": ("train_bce is the mean loss over the epoch's optimizer steps in training mode (dropout on, "
                     "weights changing); val_bce is measured after the epoch in eval mode. The gap is "
                     "val_bce - train_bce at the selected (best) epoch.")}


# ---------------------------------------------------------------- 4. per-dataset deltas

def section_per_dataset(scores, summary):
    per = summary["official_per_dataset"]
    off = scores[scores.split_id.isin(OFFICIAL)]
    n = (off.groupby("dataset_id").size() / len(OFFICIAL)).to_dict()
    out = {}
    for name, (a, b) in {"D423-F423": ("D423_raw", "F423_raw"), "Dfull-D423": ("Dfull_raw", "D423_raw")}.items():
        rows = [{"dataset": ds, "left": per[a][ds], "right": per[b][ds], "diff": per[a][ds] - per[b][ds],
                 "mean_test_rows_per_split": float(n[ds]), "one_query_points": float(100 / n[ds])}
                for ds in per[a]]
        for r in rows:  # means of per-split fractions: identical accuracies can differ by ~1e-16 in floating point
            r["diff"] = 0.0 if abs(r["diff"]) < ZERO_TOL else r["diff"]
        rows.sort(key=lambda r: (-r["diff"], r["dataset"]))
        out[name] = {"rows": rows, "positive": sum(r["diff"] > 0 for r in rows),
                     "negative": sum(r["diff"] < 0 for r in rows), "zero": sum(r["diff"] == 0 for r in rows),
                     "zero_tolerance": ZERO_TOL, "mean_of_dataset_diffs": float(np.mean([r["diff"] for r in rows]))}
    return out


# ---------------------------------------------------------------- 5. context

def section_context(summary, e07b):
    e03 = read_json(INPUTS["E03/summary.json"])["test_split_mean_over_seeds"]
    ours = {"oracle": e07b["official_means"]["oracle"], "dataset_oracle": e07b["official_means"]["dataset_oracle"]}
    for name, e03_name in (("oracle", "query_oracle"), ("dataset_oracle", "dataset_oracle")):
        for field in ("sample_avg_mean", "dataset_avg_mean"):
            if ours[name][field] != e03[e03_name][field]:
                raise ValueError(f"{name} {field} differs between e07b_summary.json and E03 summary.json")
    methods = {"D423_raw": summary["official_means"]["D423_raw"], "B_raw": e07b["official_means"]["B_raw"],
               "Dfull_raw": summary["official_means"]["Dfull_raw"],
               "E06_B_raw": summary["official_means"]["E06_B_raw"],
               "best_outer": summary["official_means"]["best_outer"]}
    return {"oracle": ours, "equal_to_e03_summary": True,
            "source": ("computed from our 0/1 labels on the test rows of the 5 official splits "
                       "(shared.metrics.reference_scores; e07b_summary.json and E03 results/summary.json)"),
            "methods": methods, "table13_dataset_avg": summary["table13_dataset_avg_context"]}


# ---------------------------------------------------------------- 6. numbers behind the interpretation notes

def section_interpretation(routes, summary):
    off = routes[routes.split_id.isin(OFFICIAL)].drop_duplicates(["dataset_id", "record_index"])
    tokens = off.content_tokens.to_numpy()
    lcb = routes[routes.split_id == "livecodebench"].content_tokens.to_numpy()
    pairs = {c: summary["official_pairs"][f"{c}_raw"] for c in ("C2", "C3")}
    subset = {c: {"subset": summary["official_subset"]["paired_subset"][f"{c}_raw"],
                  "complement": summary["official_subset"]["paired_complement"][f"{c}_raw"]} for c in ("C2", "C3")}
    return {
        "C2_C3": pairs, "C2_C3_input_differs": subset,
        "mean_val_bce": summary["release_candidate"]["mean_val_bce"],
        "unique_official_test_queries": int(len(tokens)),
        "share_content_over_423": float((tokens > 423).mean()),
        "share_content_over_510": float((tokens > LAYA_FINETUNE_CONTENT).mean()),
        "lcb_share_content_over_423": float((lcb > 423).mean()),
        "lcb_share_content_over_510": float((lcb > LAYA_FINETUNE_CONTENT).mean()),
        "laya_finetune_content_tokens": LAYA_FINETUNE_CONTENT,
    }


# ---------------------------------------------------------------- 7. LCB transfer

def route_mix(routes, column, score_column, top=4):
    counts = routes[column].value_counts()
    rows = []
    for model in sorted(counts.index, key=lambda m: (-counts[m], m))[:top]:
        m = routes[column] == model
        rows.append({"model": model, "share": float(m.mean()), "accuracy": float(routes.loc[m, score_column].mean())})
    return {"distinct_models": int(len(counts)), "top": rows}


def section_transfer(routes, summary):
    out = {}
    for label in TRANSFER:
        split = summary["per_split"][label]
        r = routes[routes.split_id == label]
        out[label] = {
            "n": split["n_test"], "best_outer_model": split["best_outer_model"],
            "accuracy": {m: split["metrics"][m]["sample_avg"]
                         for m in ("F423_raw", "Ffull_raw", "D423_raw", "Dfull_raw", "F423_gate", "D423_gate",
                                   "Dfull_gate", "E06_A_raw", "E06_B_raw", "best_outer")},
            "fallback": split["fallback"], "thresholds": split["thresholds"],
            "probabilities": split["probabilities"],
            "route_mix": {f"{arm}_{v}": route_mix(r, f"{arm}_{v}_model", f"{arm}_{v}_score")
                          for arm in ("F423", "D423", "Dfull") for v in ("raw",)} | {
                "Dfull_gate": route_mix(r, "Dfull_gate_model", "Dfull_gate_score")},
        }
    official_prob = {arm: {k: float(np.mean([summary["per_split"][s]["probabilities"][arm][k] for s in OFFICIAL]))
                           for k in ("brier", "log_loss")} for arm in ("F423", "Ffull", "D423", "Dfull", "E06_B")}
    return {"splits": out, "official_probability_means": official_prob, "constant_half": {"brier": 0.25,
                                                                                          "log_loss": float(np.log(2))}}


# ---------------------------------------------------------------- report

def report(S):
    L = ["# E07 ek hesaplar (post-hoc; önceden kayıtlı değil)", "",
         "> **Önceden kayıtlı değil.** Bu tablolar 2 × 2'nin değerlendirmesi (`tables.md`) ve E07-B "
         "(`e07b_tables.md`) bilindikten sonra hesaplandı. Hiçbiri önceden belirlenmiş bir kıyas değildir ve hiçbir "
         "önceden kayıtlı kararı değiştirmez. Betik: `posthoc_analysis.py`; bütün sayılar `posthoc.json`'dadır. "
         f"Bootstrap E06'nınkidir ({num(BOOTSTRAP_SAMPLES)} örneklem, tohum {BOOTSTRAP_SEED}). Sayılar yüzde ya da "
         "puandır (aksi yazılmadıkça).", ""]

    # 1
    P = S["d423_vs_e06"]
    m = P["means"]
    L += ["## 1. D423 (E07-A) − E06-B ve D423 − E06-A", "",
          f"Beş resmî bölmenin ortalaması: D423 {pct(m['D423_raw']['sample_avg_mean'])} / "
          f"{pct(m['D423_raw']['dataset_avg_mean'])}, E06-B {pct(m['E06_B_raw']['sample_avg_mean'])} / "
          f"{pct(m['E06_B_raw']['dataset_avg_mean'])}, E06-A {pct(m['E06_A_raw']['sample_avg_mean'])} / "
          f"{pct(m['E06_A_raw']['dataset_avg_mean'])} (Sample-Avg / Dataset-Avg). Bu iki kıyas E07-B'nin önceden "
          "kayıtlı ikincil kıyaslarıyla aynıdır (`A_raw-E06_B_raw`, `A_raw-E06_A_raw`); burada aynı kodla yeniden "
          "hesaplandı ve `e07b_summary.json` ile birebir aynı çıktı (fark 0). **Farklı donanım:** D423 bulutta "
          "(L40S, bf16), E06-A/B yerel RTX 4070'te üretildi.", ""]
    rows = []
    for name, label in (("D423_raw-E06_B_raw", "D423 − E06-B"), ("D423_raw-E06_A_raw", "D423 − E06-A")):
        for s in OFFICIAL:
            p = P["pairs"][name]["per_split"][s]
            rows.append([label, s, pts(p["sample_diff"]), ci(p["sample_ci95"]), pts(p["dataset_diff"]),
                         ci(p["dataset_ci95"])])
        o = P["pairs"][name]["official"]
        rows.append([f"**{label}**", "**ortalama**", f"**{pts(o['sample']['mean_diff'])}**",
                     f"GA > 0: {seeds(o['sample']['ci_pos'])}; GA < 0: {seeds(o['sample']['ci_neg'])}; "
                     f"sağlam: {robust(o['sample']['robust'])}",
                     f"**{pts(o['dataset']['mean_diff'])}**",
                     f"GA > 0: {seeds(o['dataset']['ci_pos'])}; GA < 0: {seeds(o['dataset']['ci_neg'])}; "
                     f"sağlam: {robust(o['dataset']['robust'])}"])
    L += [markdown_table(["Kıyas", "Bölme", "Δ Sample-Avg", "%95 GA", "Δ Dataset-Avg", "%95 GA"], rows), ""]

    # 2
    Q = S["f423_vs_e06a"]
    L += ["## 2. F423 ile E06-A: aynı tarif, farklı GPU", "",
          "F423, E06-A'nın tarifinin L40S'te (bf16) yeniden çalıştırılmasıdır; E06-A yerel RTX 4070'te üretildi. "
          "\"Değişen\": F423'ün ham seçimi E06-A'nın kayıtlı ham seçiminden farklı. \"Net\": F423'ün doğru, "
          "E06-A'nın yanlış olduğu satırlar eksi tersi.", ""]
    rows = []
    for s in SPLIT_ORDER:
        r = Q["per_split"][s]
        rows.append([SPLIT_NAMES.get(s, s), num(r["n"]), num(r["changed"]), num(r["f423_right_e06a_wrong"]),
                     num(r["e06a_right_f423_wrong"]), num(r["both_right"]), num(r["both_wrong"]),
                     ("+" if r["net_f423_minus_e06a"] > 0 else "") + num(r["net_f423_minus_e06a"]).replace("-", "−"),
                     pts(r["accuracy_diff"]), num(r["max_abs_prob_diff"], 3),
                     f"{threshold(r['f423_threshold'])} / {threshold(r['e06a_threshold'])}", "evet" if r["same_epoch"] else "hayır"])
    for group, label in (("official", "**5 resmî bölme**"), ("all", "**7 çalıştırma**")):
        r = Q["pooled"][group]
        rows.append([label, num(r["n"]), num(r["changed"]), num(r["f423_right_e06a_wrong"]),
                     num(r["e06a_right_f423_wrong"]), num(r["both_right"]), num(r["both_wrong"]),
                     ("+" if r["net_f423_minus_e06a"] > 0 else "") + num(r["net_f423_minus_e06a"]).replace("-", "−"),
                     pts(r["accuracy_diff"]), "—", "—", "—"])
    L += [markdown_table(["Bölme", "Sorgu", "Değişen", "F423 doğru, E06-A yanlış", "E06-A doğru, F423 yanlış",
                          "İkisi doğru", "İkisi yanlış", "Net", "Δ doğruluk", "En büyük mutlak Δp",
                          "Eşik F423 / E06-A", "Aynı epoch"], rows), "",
          "\"Δ doğruluk\" satırdaki sorgular üzerinden F423 − E06-A'dır (beş bölme satırında sorgu ağırlıklı; "
          "bölme ortalamalarının farkı −0,06 puandır, `tables.md`).", "",
          "En yüksek iki olasılık arasındaki fark (p₁ − p₂), değişen ve değişmeyen satırlarda:", ""]
    rows = []
    for group, glabel in (("official", "5 resmî bölme"), ("all", "7 çalıştırma")):
        r = Q["pooled"][group]
        for router, key in (("E06-A", "gap_e06a"), ("F423", "gap_f423")):
            for part, plabel in (("changed", "değişen"), ("unchanged", "değişmeyen")):
                g = r[key][part]
                rows.append([glabel, router, plabel, num(g["n"]), dec(g["mean"]), dec(g["median"]),
                             *(pct(g[f"share_below_{b}"], 1) for b in GAP_BINS)])
    L += [markdown_table(["Satırlar", "Yönlendirici", "Seçim", "Sorgu", "Ortalama p₁ − p₂", "Medyan",
                          "p₁ − p₂ < 0,01 (%)", "< 0,02 (%)", "< 0,05 (%)"], rows), ""]
    r = Q["pooled"]["official"]
    L += ["Beş resmî bölmede değişen satırlar arasında F423'ün seçtiği modelin E06-A'nın ikinci sıradaki modeli olduğu "
          f"satırların payı %{pct(r['changed_f423_choice_is_e06a_second'], 1)}; E06-A'nın seçtiği modelin F423'ün ikinci "
          f"sıradaki modeli olduğu satırların payı %{pct(r['changed_e06a_choice_is_f423_second'], 1)}. Satır × model "
          f"başına ortalama mutlak olasılık farkı: {dec(r['mean_abs_prob_diff'])}.", ""]

    # 3
    O = S["overfitting"]
    L += ["## 3. Aşırı uyum eğrileri (eğitim ve doğrulama BCE'si)", "",
          "Eğitim BCE'si epoch boyunca optimizer adımlarının ortalama kaybıdır (eğitim modunda, dropout açık, "
          "ağırlıklar değişirken); doğrulama BCE'si epoch'tan sonra ölçülür. \"Fark\" = en iyi epoch'ta doğrulama − "
          "eğitim. En iyi epoch `*` ile işaretli. Takvim 5. epoch'un sonunda lr'yi 0'a indirir.", ""]
    rows = []

    def curve_row(name, c):
        cells = []
        for e in range(5):
            if e < len(c["val_bce"]):
                mark = " *" if e + 1 == c["best_epoch"] else ""
                cells.append(f"{dec(c['train_bce'][e], 3)} / {dec(c['val_bce'][e], 4)}{mark}")
            else:
                cells.append("—")
        return [name, *cells, str(c["best_epoch"]), dec(c["gap_at_best"], 4), sdec(c["val_rise_best_to_last"], 4)]

    for arm in DEEP_ARMS:
        for s in SPLIT_ORDER:
            rows.append(curve_row(f"{arm} · {SPLIT_NAMES.get(s, s)}", O["deep_runs"][arm][s]))
    for lr, c in O["stage0"].items():
        rows.append(curve_row(f"Aşama 0 · D423-42 · lr {lr}", c))
    L += [markdown_table(["Çalıştırma", "Epoch 1 (eğitim / doğrulama)", "Epoch 2", "Epoch 3", "Epoch 4", "Epoch 5",
                          "En iyi epoch", "Fark (en iyi)", "Doğrulama artışı (en iyi → son)"], rows), ""]
    rows = []
    for arm in DEEP_ARMS:
        for group, glabel in (("official", "5 resmî bölme"), ("all", "7 çalıştırma")):
            st = O["deep_stats"][arm][group]
            rows.append([arm, glabel, ", ".join(f"{e}: {k}" for e, k in st["best_epoch_counts"].items()),
                         str(st["stopped_early"]), dec(st["mean_min_val_bce"], 5), dec(st["mean_gap_at_best"], 4),
                         sdec(st["mean_val_rise_best_to_last"], 4), dec(st["mean_last_train_bce"], 4),
                         dec(st["mean_val_drop_epoch1_to_best"], 4)])
    L += [markdown_table(["Kol", "Çalıştırmalar", "En iyi epoch (epoch: sayı)", "Erken durdu", "Ort. en iyi doğrulama BCE",
                          "Ort. fark (en iyi)", "Ort. doğrulama artışı (en iyi → son)", "Ort. son eğitim BCE",
                          "Ort. doğrulama düşüşü (1 → en iyi)"], rows), ""]
    fr = O["frozen_heads"]
    L += ["Karşılaştırma için dondurulmuş kolların başlığı (16 epoch, E06-A tarifi) en iyi epoch'a "
          + "; ".join(f"{arm}'te {min(v['best_epoch'] for v in fr[arm].values())}–"
                      f"{max(v['best_epoch'] for v in fr[arm].values())}. epoch'ta" for arm in FROZEN_ARMS)
          + " ulaştı (yedi çalıştırma).", ""]

    # 4
    D = S["per_dataset"]
    L += ["## 4. Veri kümesi bazında farklar (beş bölmenin ortalaması, sıralı)", "",
          "Her veri kümesinin bölme başına ortalama test sorgusu sayısı ve bir sorgunun değeri (puan) verilir; küçük "
          "kümelerde tek bir sorgu farkı büyük görünür.", ""]
    for name, (left, right) in {"D423-F423": ("D423", "F423"), "Dfull-D423": ("Dfull", "D423")}.items():
        block = D[name]
        rows = [[r["dataset"], pct(r["left"]), pct(r["right"]), pts(r["diff"]), num(r["mean_test_rows_per_split"], 1),
                 num(r["one_query_points"], 2)] for r in block["rows"]]
        L += [f"### {left} − {right}", "",
              markdown_table(["Veri kümesi", left, right, "Δ", "Bölme başına test sorgusu", "1 sorgu (puan)"], rows),
              "", f"Pozitif {block['positive']}, negatif {block['negative']}, sıfır {block['zero']} veri kümesi; "
                  f"veri kümesi farklarının ortalaması {pts(block['mean_of_dataset_diffs'])} puan."
              + "".join(f" {r['dataset']}: tabloda 0,00 görünür, fark {pts(r['diff'], 4)} puandır."
                        for r in block["rows"] if r["diff"] != 0 and pts(r["diff"]) == "0,00"), ""]

    # 5
    C = S["context"]
    o = C["oracle"]
    L += ["## 5. Bağlam: Oracle, Dataset-Oracle ve yayımlanan değerler", "",
          "Oracle ve Dataset-Oracle bizim 0/1 etiketlerimizden, beş resmî bölmenin test satırlarında hesaplandı "
          "(`shared.metrics.reference_scores`). Sayılar `e07b_summary.json`'dan alındı ve E03'ün kayıtlı "
          "`results/summary.json` değerleriyle birebir aynı (E02/E03 raporlarındaki %90,17 / %91,64 ve %71,30 / "
          "%73,74 bu değerlerdir). Dataset-Oracle her veri kümesinde test kümesinin en iyi tek modelini seçer; "
          "test bilgisi kullandığı için ulaşılabilir bir yönlendirici değildir.", ""]
    rows = [["Oracle (sorgu bazında)", pct(o["oracle"]["sample_avg_mean"]), pct(o["oracle"]["dataset_avg_mean"])],
            ["Dataset-Oracle (test kümesinde)", pct(o["dataset_oracle"]["sample_avg_mean"]),
             pct(o["dataset_oracle"]["dataset_avg_mean"])]]
    labels = {"D423_raw": "E07-A · D423 ham", "B_raw": "E07-B · karışım", "Dfull_raw": "Dfull · derin, tam",
              "E06_B_raw": "E06-B (Mini-Intelligence v1)", "best_outer": "Best Single (Qwen3-8B)"}
    for k, v in C["methods"].items():
        rows.append([labels[k], pct(v["sample_avg_mean"]), pct(v["dataset_avg_mean"])])
    L += [markdown_table(["Yöntem", "Sample-Avg", "Dataset-Avg"], rows), "",
          "LLMRouterBench makalesinin Table 13'ünde yayımlanan Dataset-Avg değerleri (E05 README Bulgu 9; bu repoda "
          "yeniden üretilmedi, bölmelerin ve aday kümesinin aynı olduğu doğrulanmadı; anlamlılık iddiası yok): "
          + ", ".join(f"{k} %{pct(v)}" for k, v in C["table13_dataset_avg"].items()) + ".", ""]

    # 6
    I = S["interpretation"]
    L += ["## 6. C2/C3 yorum notlarının sayıları (hipotezler; burada test edilmedi)", ""]
    rows = []
    for c, label in (("C2", "C2 Ffull − F423"), ("C3", "C3 Dfull − D423")):
        p, sub = I["C2_C3"][c], I["C2_C3_input_differs"][c]
        rows.append([label, pts(p["sample"]["mean_diff"]), robust(p["sample"]["robust"]), pts(p["dataset"]["mean_diff"]),
                     pts(sub["subset"]["sample"]["mean_diff"]), pts(sub["complement"]["sample"]["mean_diff"])])
    L += [markdown_table(["Kıyas", "Δ Sample-Avg", "Sağlam?", "Δ Dataset-Avg", "Δ girdisi değişen (> 423)",
                          "Δ tümleyen (≤ 423)"], rows), "",
          f"- Ortalama en iyi doğrulama BCE'si: D423 {dec(I['mean_val_bce']['D423'], 5)}, Dfull "
          f"{dec(I['mean_val_bce']['Dfull'], 5)}, F423 {dec(I['mean_val_bce']['F423'], 5)}, Ffull "
          f"{dec(I['mean_val_bce']['Ffull'], 5)}.",
          f"- Beş resmî bölmenin test kümelerindeki {num(I['unique_official_test_queries'])} farklı sorguda içeriği 423 "
          f"tokendan uzun olanların payı %{pct(I['share_content_over_423'], 1)}, {I['laya_finetune_content_tokens']} "
          f"tokendan uzun olanların (kodlayıcı girdisi 512 konumu aşar) payı %{pct(I['share_content_over_510'], 1)}. "
          f"LiveCodeBench'te bu paylar %{pct(I['lcb_share_content_over_423'], 1)} ve "
          f"%{pct(I['lcb_share_content_over_510'], 1)}.", ""]

    # 7
    T = S["transfer"]
    L += ["## 7. Aktarım: LiveCodeBench ve ARC", ""]
    rows = []
    names = {"F423_raw": "F423 ham", "Ffull_raw": "Ffull ham", "D423_raw": "D423 ham", "Dfull_raw": "Dfull ham",
             "F423_gate": "F423 eşikli", "D423_gate": "D423 eşikli", "Dfull_gate": "Dfull eşikli",
             "E06_A_raw": "E06-A ham", "E06_B_raw": "E06-B ham", "best_outer": "Best Single"}
    for m, label in names.items():
        rows.append([label, *(pct(T["splits"][s]["accuracy"][m]) for s in TRANSFER)])
    L += [markdown_table(["Yöntem", "LiveCodeBench", "ARC"], rows), ""]
    for s in TRANSFER:
        t = T["splits"][s]
        rows = []
        for key, label in (("F423_raw", "F423 ham"), ("D423_raw", "D423 ham"), ("Dfull_raw", "Dfull ham"),
                           ("Dfull_gate", "Dfull eşikli")):
            mix = t["route_mix"][key]
            rows.append([label, str(mix["distinct_models"]),
                         "; ".join(f"{r['model']} %{pct(r['share'], 1)} (doğruluk %{pct(r['accuracy'], 1)})"
                                   for r in mix["top"])])
        L += [f"{SPLIT_NAMES[s]} ({num(t['n'])} sorgu; Best Single {t['best_outer_model']}): en sık seçilen modeller",
              "", markdown_table(["Yönlendirici", "Farklı model", "En sık seçilenler (pay, o satırlarda doğruluk)"],
                                 rows), ""]
    rows = []
    for s in TRANSFER:
        for arm in ("F423", "Ffull", "D423", "Dfull", "E06_B"):
            p = T["splits"][s]["probabilities"][arm]
            rows.append([SPLIT_NAMES[s], arm.replace("_", "-"), dec(p["brier"]), dec(p["log_loss"])])
    for arm, p in T["official_probability_means"].items():
        rows.append(["5 resmî bölme (ort.)", arm.replace("_", "-"), dec(p["brier"]), dec(p["log_loss"])])
    rows.append(["Sabit 0,5 tahmini", "—", dec(T["constant_half"]["brier"]), dec(T["constant_half"]["log_loss"])])
    L += ["Olasılık kalitesi (20 aday üzerinde ortalama):", "",
          markdown_table(["Küme", "Kol", "Brier", "Log kaybı"], rows), ""]
    lt = T["splits"]["livecodebench"]["fallback"]
    L += ["LiveCodeBench'te eşik: " + "; ".join(
        f"{arm} eşiği {threshold(T['splits']['livecodebench']['thresholds'][arm])}, tetiklendi {num(lt[arm]['triggered'])}, "
        f"model değişti {num(lt[arm]['changed_model'])}, düzeltti {num(lt[arm]['gained'])}, bozdu {num(lt[arm]['lost'])}"
        for arm in ("F423", "D423", "Dfull")) + ".", ""]
    return "\n".join(L).rstrip() + "\n"


# ---------------------------------------------------------------- main

def write_text(path, text):
    path = Path(path)
    tmp = path.with_name(f".{path.name}.tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as stream:
        stream.write(text)
    tmp.replace(path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", type=Path, default=RESULTS, help="where posthoc.json/.md go (default results/)")
    args = parser.parse_args(argv)
    start = perf_counter()
    log(f"posthoc_analysis.py started {utc_now()}")
    log("git " + json.dumps(git_state(), ensure_ascii=False))
    summary, e07b = read_json(INPUTS["summary.json"]), read_json(INPUTS["e07b_summary.json"])
    scores, routes, e06_routes, f_probs, e_probs, models = load_tables()
    log(f"rows {len(routes)}; models {len(models)}")
    S = {"not_preregistered": True,
         "bootstrap": {"draws": BOOTSTRAP_SAMPLES, "seed": BOOTSTRAP_SEED, "source": "E07 scoring.paired_ci (E06)"}}
    S["d423_vs_e06"] = section_d423_vs_e06(scores, summary, e07b)
    log("1. D423 - E06-B / E06-A: equal to e07b_summary.json")
    S["f423_vs_e06a"] = section_sensitivity(scores, routes, e06_routes, f_probs, e_probs, models, summary)
    log(f"2. F423 vs E06-A: {S['f423_vs_e06a']['pooled']['all']['changed']} changed raw routes")
    S["overfitting"] = section_overfitting()
    S["per_dataset"] = section_per_dataset(scores, summary)
    S["context"] = section_context(summary, e07b)
    log("5. Oracle values equal to E03 results/summary.json")
    S["interpretation"] = section_interpretation(routes, summary)
    S["transfer"] = section_transfer(routes, summary)
    S["inputs_sha256"] = {name: file_sha256(path) for name, path in sorted(INPUTS.items())}
    S["script_sha256_lf"] = text_sha256(Path(__file__))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_text(args.out_dir / "posthoc.json", json.dumps(jsonable(S), indent=1, ensure_ascii=False,
                                                         allow_nan=False) + "\n")
    write_text(args.out_dir / "posthoc.md", report(S))
    for name in ("posthoc.json", "posthoc.md"):
        log(f"wrote {name}: sha256 {file_sha256(args.out_dir / name)}")
    log(f"finished in {perf_counter() - start:.2f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
