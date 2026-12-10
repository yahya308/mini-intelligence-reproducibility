"""Recompute every post-hoc number that the E05 README cites but evaluate.py / evaluate_secondary.py do not print.

The README's "Ek analizler" section (A-G) and a few derived numbers in Amaç, Kurulum, the registration notes,
Sonuçlar, Bulgular, Hız ve kaynak kullanımı, Sınırlılıklar and Sonraki deney come from this script.

Inputs (saved files only; nothing is re-run and no raw benchmark JSON is loaded):
- E05 artifacts: e05_laya_predictions.csv, test_routes.csv.gz, hybrid_scores.csv.gz, transfer_scores.csv.gz
- E05 results: summary.json, secondary_summary.json, knn_summary.json, inference_info.json, run_info.json,
  secondary_run_info.json, learned_cells.csv, per_dataset.csv, per_difficulty.csv
- E01 per_query.csv for the 20-model 0/1 score matrix. Its SHA-256 (in E03 key order) must equal E05's
  ``score_matrix_sha256``, otherwise the script stops.
- E03 query keys (e03_laya_types.csv), official split keys (per_query_scores.csv), summary.json and run_info.json
- Git objects, read-only (``git cat-file``, ``git log``, ``git show -s``), for the provenance and line-ending checks.

Outputs (LF line endings, byte-identical on re-runs with the same inputs and library versions):
- results/posthoc_summary.json: all numbers. Shares and accuracies are fractions (0-1); differences are fraction
  differences (x 100 = points). Input SHA-256 hashes are recorded under "inputs".
- results/posthoc_tables.md: the same numbers as Turkish tables, in the order of the README sections.
Run times and the git state at run time are printed to stdout only (logs/posthoc_analysis.log), so that the two
output files stay deterministic.

Run from the repository root:
    ..\\LLMRouterBench\\.venv\\Scripts\\python.exe -X utf8 thesis\\experiments\\05_difficulty_routing\\posthoc_analysis.py
"""

import json
import os
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from hashlib import file_digest, sha256
from importlib import metadata
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parent
THESIS = HERE.parents[1]
REPO_ROOT = THESIS.parent
sys.path.insert(0, str(THESIS))
from shared.benchmark import KEY, SPLIT_SEEDS, candidate_models, require_utf8_mode  # noqa: E402
from shared.metrics import markdown_table  # noqa: E402
from routing import LEVELS, MIN_SUPPORT, TYPES  # noqa: E402

RESULTS, ARTIFACTS = HERE / "results", HERE / "artifacts"
PREDICTIONS = ARTIFACTS / "e05_laya_predictions.csv"
TEST_ROUTES = ARTIFACTS / "test_routes.csv.gz"
HYBRID_SCORES = ARTIFACTS / "hybrid_scores.csv.gz"
TRANSFER_SCORES = ARTIFACTS / "transfer_scores.csv.gz"
SUMMARY = RESULTS / "summary.json"
SECONDARY_SUMMARY = RESULTS / "secondary_summary.json"
KNN_SUMMARY = RESULTS / "knn_summary.json"
INFERENCE_INFO = RESULTS / "inference_info.json"
RUN_INFO = RESULTS / "run_info.json"
SECONDARY_RUN_INFO = RESULTS / "secondary_run_info.json"
LEARNED_CELLS = RESULTS / "learned_cells.csv"
PER_DATASET = RESULTS / "per_dataset.csv"
PER_DIFFICULTY = RESULTS / "per_difficulty.csv"
E01_SCORES = EXPERIMENTS / "01_strict_zero_shot/artifacts/per_query.csv"
E03_KEYS = EXPERIMENTS / "03_benchmark_informed/artifacts/e03_laya_types.csv"
E03_SPLITS = EXPERIMENTS / "03_benchmark_informed/artifacts/per_query_scores.csv"
E03_SUMMARY = EXPERIMENTS / "03_benchmark_informed/results/summary.json"
E03_RUN_INFO = EXPERIMENTS / "03_benchmark_informed/results/run_info.json"
INPUT_FILES = [PREDICTIONS, TEST_ROUTES, HYBRID_SCORES, TRANSFER_SCORES, SUMMARY, SECONDARY_SUMMARY, KNN_SUMMARY,
               INFERENCE_INFO, RUN_INFO, SECONDARY_RUN_INFO, LEARNED_CELLS, PER_DATASET, PER_DIFFICULTY,
               E01_SCORES, E03_KEYS, E03_SPLITS, E03_SUMMARY, E03_RUN_INFO]
OUT_JSON, OUT_MD = RESULTS / "posthoc_summary.json", RESULTS / "posthoc_tables.md"

# Commits named in the README. Git resolves the short hashes.
COMMITS = {"protocol": "b646624", "inference_code": "e371972", "evaluation_code": "acc65cb", "results": "44f3ef6"}
E05_PATH = "thesis/experiments/05_difficulty_routing"
UTC3 = timezone(timedelta(hours=3))

VIEWS = ("prefix", "headtail")
ORDERS = (0, 1, 2)
VIEW_TR = {"prefix": "Baş", "headtail": "Baş+son"}
LEVEL_TR = {"easy": "kolay", "medium": "orta", "hard": "zor"}
DIFFICULTY_ORDERS = {0: "easy, medium, hard", 1: "medium, hard, easy", 2: "hard, easy, medium"}
HELD_DATASET = "livecodebench"
CODER, COGITO, QWEN3, GLM_Z1, GLM4 = ("Qwen2.5-Coder-7B-Instruct", "cogito-v1-preview-llama-8B", "Qwen3-8B",
                                      "GLM-Z1-9B-0414", "glm-4-9b-chat")
EASY_SOURCES = ("mbpp", "meld", "emorynlp")
TABLE_ARMS = {"A": "prefix_category", "B": "prefix_difficulty", "C": "headtail_category", "D": "headtail_difficulty"}
TRANSFER_METHODS = {"A": "prefix_category", "B": "prefix_difficulty", "C": "headtail_category",
                    "D": "headtail_difficulty", "kNN · baş+son": "knn_headtail",
                    "Karışım · kat.": "hybrid_category", "Karışım · kat. × zor.": "hybrid_difficulty",
                    "Best Single": "best_single"}
TRANSFER_EXPECTED = {"code": CODER, "logic": QWEN3, "math": GLM_Z1}


# ---------------------------------------------------------------- helpers

def num(value, digits=0):
    """Turkish number format: 11.481 and 34,87."""
    return f"{value:,.{digits}f}".replace(",", " ").replace(".", ",").replace(" ", ".")


def pct(value, digits=2):
    return "%" + num(100 * value, digits)


def pts(value, digits=2):
    """Signed points with a true minus sign; exact zero after rounding gets no sign."""
    text = num(abs(100 * value), digits)
    if float(f"{abs(100 * value):.{digits}f}") == 0:
        return text
    return ("+" if value > 0 else "−") + text


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def git(*args):
    """Read-only git call; returns raw stdout bytes or None."""
    try:
        return subprocess.run(["git", *args], cwd=REPO_ROOT, check=True, capture_output=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return None


def git_text(*args):
    out = git(*args)
    return None if out is None else out.decode("utf-8").strip()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def clean(value):
    """Convert numpy scalars and tuples so json.dumps is exact and deterministic."""
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def ordered_counts(series):
    """Value counts as an ordered dict: largest first, ties by name."""
    counts = series.value_counts()
    return {str(name): int(n) for name, n in sorted(counts.items(), key=lambda item: (-item[1], item[0]))}


def utc_and_local(stamp):
    moment = datetime.fromisoformat(stamp)
    return {"utc": moment.astimezone(timezone.utc).isoformat(), "utc_plus_3": moment.astimezone(UTC3).isoformat()}


# ---------------------------------------------------------------- data

def load_data():
    models = candidate_models()
    predictions = pd.read_csv(PREDICTIONS)
    e03_keys = pd.read_csv(E03_KEYS, usecols=KEY)
    require(predictions[KEY].equals(e03_keys), "E05 predictions are not in E03 key order")
    # 20-model 0/1 matrix from E01, in E03 key order; the hash ties it to E05's evaluation matrix.
    e01 = pd.read_csv(E01_SCORES, usecols=[*KEY, *models])
    scores = e03_keys.merge(e01, on=KEY, how="left", validate="one_to_one")[models].to_numpy(dtype=float)
    require(np.isin(scores, [0., 1.]).all(), "E01 score matrix must be binary and complete")
    matrix_hash = sha256(np.ascontiguousarray(scores, dtype=np.float64).tobytes()).hexdigest()
    run_info, secondary_info = read_json(RUN_INFO), read_json(SECONDARY_RUN_INFO)
    for info in (run_info, secondary_info):
        require(matrix_hash == info["score_matrix_sha256"], "E01 score matrix differs from E05's score_matrix_sha256")
    splits = pd.read_csv(E03_SPLITS, usecols=["seed", *KEY])
    index = pd.MultiIndex.from_frame(predictions[KEY])
    masks = {}
    for seed in SPLIT_SEEDS:
        wanted = pd.MultiIndex.from_frame(splits.loc[splits.seed == seed, KEY])
        masks[seed] = index.isin(wanted)
        require(int(masks[seed].sum()) == len(wanted), f"Missing test keys for seed {seed}")
    return dict(models=models, predictions=predictions, scores=scores, matrix_hash=matrix_hash, masks=masks,
                index=index, run_info=run_info, secondary_info=secondary_info, summary=read_json(SUMMARY),
                secondary=read_json(SECONDARY_SUMMARY), knn=read_json(KNN_SUMMARY),
                inference=read_json(INFERENCE_INFO), e03_summary=read_json(E03_SUMMARY),
                e03_run_info=read_json(E03_RUN_INFO))


# ---------------------------------------------------------------- README: Amaç, Kurulum

def setup_numbers(d):
    info, summary = d["inference"], d["summary"]
    e03_shares = sorted({order["truncated_query_share"] for order in d["e03_run_info"]["orders"]})
    share = info["truncated"] / info["queries"]
    require(all(abs(value - share) < 1e-12 for value in e03_shares), "Truncated share differs from E03")
    per_seed = summary["per_seed"].values()
    train = [entry["train_queries"] for entry in per_seed]
    test = [entry["test_queries"] for entry in per_seed]
    decisions = summary["model_selection"]["decisions_per_method"]
    require(decisions == 3 * sum(test), "Decision count is not 3 x test queries")
    return {"queries": info["queries"], "truncated_queries": info["truncated"], "truncated_share": share,
            "e03_truncated_query_share": e03_shares[0], "unique_prefix_inputs": info["unique_prefix"],
            "unique_headtail_inputs": info["unique_headtail"], "train_queries_min": min(train),
            "train_queries_max": max(train), "test_queries_min": min(test), "test_queries_max": max(test),
            "train_share_min": min(train) / info["queries"], "train_share_max": max(train) / info["queries"],
            "test_queries_total": sum(test), "test_decisions_total": decisions}


# ---------------------------------------------------------------- README: kayıt notları

def resolve(commit):
    return git_text("rev-parse", commit)


def path_commits(path):
    out = git_text("log", "--format=%H", "--", path)
    return None if out is None else out.splitlines()


def blob_sha(commit, path):
    out = git("cat-file", "blob", f"{commit}:{path}")
    return None if out is None else sha256(out).hexdigest()


def provenance(d):
    full = {name: resolve(commit) for name, commit in COMMITS.items()}
    commit_times = {name: git_text("show", "-s", "--format=%cI", commit) for name, commit in COMMITS.items()}
    starts = {"inference": d["inference"]["started_utc"], "inference_finished": d["inference"]["finished_utc"],
              "evaluate": d["run_info"]["started_utc"], "evaluate_secondary": d["secondary_info"]["started_utc"]}

    def before(commit_name, run_name):
        if commit_times[commit_name] is None:
            return None
        return datetime.fromisoformat(commit_times[commit_name]) < datetime.fromisoformat(starts[run_name])

    run_py = f"{E05_PATH}/run.py"
    recorded_run_py = next(v for k, v in d["inference"]["sha256"].items()
                           if k.replace("\\", "/").endswith("05_difficulty_routing/run.py"))
    code_history = {}
    for name in ("run.py", "knn_baseline.py", "evaluate.py", "evaluate_secondary.py", "routing.py"):
        commits = path_commits(f"{E05_PATH}/{name}")
        short = None if commits is None else [c[:7] for c in commits]
        code_history[name] = short
    knn_path = f"{E05_PATH}/knn_baseline.py"
    recorded_knn = d["run_info"]["sha256"][knn_path]

    # Every hash recorded by the three runs, compared with the current working tree.
    recorded = [("run_info.json", path, value) for path, value in d["run_info"]["sha256"].items()]
    recorded += [("secondary_run_info.json", path, value) for path, value in d["secondary_info"]["sha256"].items()]
    recorded += [("inference_info.json", "thesis/" + path.replace("\\", "/"), value)
                 for path, value in d["inference"]["sha256"].items()]
    mismatches = [{"source": source, "path": path} for source, path, value in recorded
                  if digest(REPO_ROOT / path) != value]
    return {
        "commits": {name: {"short": COMMITS[name], "full": full[name], "committed": commit_times[name]}
                    for name in COMMITS},
        "run_starts": {name: utc_and_local(stamp) for name, stamp in starts.items()},
        "commit_before_run": {"inference_code_before_inference": before("inference_code", "inference"),
                              "evaluation_code_before_evaluate": before("evaluation_code", "evaluate"),
                              "evaluation_code_before_evaluate_secondary":
                                  before("evaluation_code", "evaluate_secondary")},
        "run_py": {"recorded_in_inference_info": recorded_run_py,
                   "blob_at_evaluation_code_commit": blob_sha(COMMITS["evaluation_code"], run_py),
                   "blob_at_inference_code_commit": blob_sha(COMMITS["inference_code"], run_py),
                   "working_tree": digest(REPO_ROOT / run_py)},
        "knn_baseline_py": {"recorded_in_run_info": recorded_knn,
                            "blob_at_inference_code_commit": blob_sha(COMMITS["inference_code"], knn_path)},
        "code_commits": code_history,
        "recorded_hashes_checked": len(recorded),
        "recorded_hash_mismatches_in_working_tree": mismatches,
    }


# ---------------------------------------------------------------- README: Sonuçlar

def knn_prefix_vs_a(d):
    rows = d["knn"]["test_split_per_seed"]
    diffs = {int(seed): row["prefix"]["paired_sample_diff_vs_e04a"] for seed, row in rows.items()}
    overall = d["summary"]["overall"]
    mean = float(np.mean([row["mean"] for row in diffs.values()]))
    direct = overall["knn_prefix"]["sample_avg"] - overall["A"]["sample_avg"]
    require(abs(mean - direct) < 1e-12, "kNN prefix - A differs between knn_summary.json and summary.json")
    return {"sample_mean_diff": mean,
            "positive_seeds": [seed for seed, row in diffs.items() if row["ci95"][0] > 0],
            "negative_seeds": [seed for seed, row in diffs.items() if row["ci95"][1] < 0],
            "per_seed": diffs}


def model_share_changes(d):
    selection = d["summary"]["model_selection"]
    result = {}
    for model in (GLM_Z1, GLM4, CODER, COGITO):
        share = {arm: selection[arm][model]["share"] for arm in "ABCD"}
        result[model] = {"share": share,
                         "B_over_A": share["B"] / share["A"] if share["A"] else None,
                         "D_over_C": share["D"] / share["C"] if share["C"] else None}
    return result


# ---------------------------------------------------------------- Ek analiz A

def order_sensitivity(d):
    pred, n = d["predictions"], len(d["predictions"])
    shares = []
    for view in VIEWS:
        for order in ORDERS:
            counts = pred[f"{view}_difficulty_o{order}"].value_counts()
            require(set(counts.index) <= set(LEVELS), "Unknown difficulty label")
            shares.append({"view": view, "option_order": order,
                           "counts": {level: int(counts.get(level, 0)) for level in LEVELS},
                           "shares": {level: counts.get(level, 0) / n for level in LEVELS}})
    agreement = {}
    for view in VIEWS:
        labels = [pred[f"{view}_difficulty_o{order}"] for order in ORDERS]
        agreement[view] = float((labels[0].eq(labels[1]) & labels[0].eq(labels[2])).mean())
    category_changes = {order: float(pred[f"prefix_category_o{order}"].ne(pred[f"headtail_category_o{order}"]).mean())
                        for order in ORDERS}
    by = {(row["view"], row["option_order"]): row["shares"] for row in shares}
    return {"queries": n, "difficulty_shares": shares, "all_three_orders_agree": agreement,
            "category_differs_between_views": category_changes,
            "derived": {"order1_hard_share": {v: by[(v, 1)]["hard"] for v in VIEWS},
                        "order1_medium_share": {v: by[(v, 1)]["medium"] for v in VIEWS},
                        "orders02_hard_share_min": min(by[(v, o)]["hard"] for v in VIEWS for o in (0, 2)),
                        "orders02_hard_share_max": max(by[(v, o)]["hard"] for v in VIEWS for o in (0, 2)),
                        "category_change_min": min(category_changes.values()),
                        "category_change_max": max(category_changes.values())}}


# ---------------------------------------------------------------- Ek analiz B

def low_support(d, cells):
    pred, masks = d["predictions"], d["masks"]
    low = cells.train_support < MIN_SUPPORT
    rows = []
    for view in VIEWS:
        for order in ORDERS:
            part = cells[(cells.view == view) & (cells.option_order == order)]
            require(len(part) == len(SPLIT_SEEDS) * len(TYPES) * len(LEVELS), "Unexpected number of cells")
            in_low, decisions = 0, 0
            for seed in SPLIT_SEEDS:
                table = part[part.seed == seed].set_index(["category", "difficulty"]).train_support
                test = pred.loc[masks[seed]]
                labels = pd.MultiIndex.from_arrays([test[f"{view}_category_o{order}"],
                                                    test[f"{view}_difficulty_o{order}"]])
                support = table.reindex(labels).to_numpy()
                require(not np.isnan(support).any(), "Test label without a learned cell")
                in_low += int((support < MIN_SUPPORT).sum())
                decisions += len(test)
            rows.append({"view": view, "option_order": order, "cells": len(part),
                         "cells_below_min_support": int(low[part.index].sum()),
                         "test_decisions": decisions, "test_decisions_in_low_cells": in_low,
                         "test_decision_share_in_low_cells": in_low / decisions})
    general = cells.category == "general"
    general_labels = {view: {order: int(pred[f"{view}_category_o{order}"].eq("general").sum()) for order in ORDERS}
                      for view in VIEWS}
    return {"min_support": MIN_SUPPORT, "by_view_order": rows,
            "general_cells": int(general.sum()), "general_cells_below_min_support": int((general & low).sum()),
            "general_label_counts_all_queries": general_labels}


# ---------------------------------------------------------------- Ek analiz C

def easy_label(d, cells, routes):
    pred = d["predictions"]
    easy_rows = []
    for view in VIEWS:
        for order in ORDERS:
            easy = pred[f"{view}_difficulty_o{order}"].eq("easy")
            code_easy = easy & pred[f"{view}_category_o{order}"].eq("code")
            by_dataset = ordered_counts(pred.loc[easy, "dataset_id"])
            easy_rows.append({"view": view, "option_order": order, "easy_queries": int(easy.sum()),
                              "easy_by_dataset": by_dataset,
                              "easy_share_from_mbpp_meld_emorynlp":
                                  sum(by_dataset.get(name, 0) for name in EASY_SOURCES) / int(easy.sum()),
                              "code_easy_queries": int(code_easy.sum()),
                              "code_easy_by_dataset": ordered_counts(pred.loc[code_easy, "dataset_id"])})
    code_easy_cells = {}
    cell = cells[(cells.category == "code") & (cells.difficulty == "easy")]
    for view in VIEWS:
        part = cell[cell.view == view]
        code_easy_cells[view] = {"tables": len(part), "tables_choosing_coder": int(part.difficulty_model.eq(CODER).sum()),
                                 "difficulty_models": ordered_counts(part.difficulty_model),
                                 "category_models": ordered_counts(part.category_model),
                                 "train_support_min": int(part.train_support.min()),
                                 "train_support_max": int(part.train_support.max())}
    shares = {}
    for arm in ("B", "D"):
        grouped = routes.groupby("dataset_id")[f"{arm}_model"]
        shares[arm] = {model: {name: float(value) for name, value in grouped.apply(lambda s, m=model: s.eq(m).mean()).items()}
                       for model in (CODER, COGITO)}
    levels = pd.read_csv(PER_DIFFICULTY)
    totals = levels.groupby(["view", "option_order", "difficulty"])[
        ["queries", "correct_model_answers", "category_success", "difficulty_success"]].sum()
    n_models = len(d["models"])
    per_order = []
    for view in VIEWS:
        for order in ORDERS:
            row = {"view": view, "option_order": order}
            for level in LEVELS:
                t = totals.loc[(view, order, level)]
                row[level] = {"decisions": int(t.queries),
                              "mean_candidate_success": t.correct_model_answers / (t.queries * n_models),
                              "category_success": t.category_success / t.queries,
                              "difficulty_success": t.difficulty_success / t.queries,
                              "difficulty_minus_category": (t.difficulty_success - t.category_success) / t.queries}
            per_order.append(row)
    return {"easy_labels_all_queries": easy_rows, "code_easy_cells": code_easy_cells,
            "test_decision_share_by_dataset": shares, "per_order_difficulty": per_order,
            "checks": {"easy_below_medium_candidate_success_in_all":
                           all(r["easy"]["mean_candidate_success"] < r["medium"]["mean_candidate_success"]
                               for r in per_order),
                       "easy_gain_positive_in_all": all(r["easy"]["difficulty_minus_category"] > 0 for r in per_order)}}


# ---------------------------------------------------------------- Ek analiz D

def per_dataset(d):
    table = pd.read_csv(PER_DATASET)
    require(table.groupby("seed").dataset.nunique().eq(15).all(), "Every split must contain all 15 datasets")
    means = table.groupby("dataset")[["queries", "A", "D", "knn_prefix", "best_single"]].mean()
    hybrid = pd.read_csv(HYBRID_SCORES, usecols=["seed", "dataset_id", "hybrid_difficulty"])
    hybrid = hybrid.groupby(["seed", "dataset_id"]).hybrid_difficulty.mean().groupby("dataset_id").mean()
    means["hybrid_difficulty"] = hybrid.reindex(means.index)
    means["D_minus_A"] = means.D - means.A
    overall, secondary = d["summary"]["overall"], d["secondary"]["means"]
    checks = {"A": (means.A.mean(), overall["A"]["dataset_avg"]),
              "D": (means.D.mean(), overall["D"]["dataset_avg"]),
              "knn_prefix": (means.knn_prefix.mean(), overall["knn_prefix"]["dataset_avg"]),
              "best_single": (means.best_single.mean(), overall["best_single"]["dataset_avg"]),
              "hybrid_difficulty": (means.hybrid_difficulty.mean(), secondary["hybrid_difficulty"]["dataset_avg"])}
    for name, (row_mean, saved) in checks.items():
        require(abs(row_mean - saved) < 1e-12, f"Per-dataset mean does not reproduce Dataset-Avg for {name}")
    rows = {name: {k: float(v) for k, v in row.items()} for name, row in means.iterrows()}
    ranking = means.D_minus_A.sort_values(ascending=False, kind="stable")
    return {"per_dataset_mean_over_seeds": rows,
            "dataset_avg_check": {name: {"mean_of_rows": a, "saved_dataset_avg": b} for name, (a, b) in checks.items()},
            "D_minus_A_ranking": {name: float(v) for name, v in ranking.items()}}


# ---------------------------------------------------------------- Ek analiz E

def transfer(d):
    pred, scores, models = d["predictions"], d["scores"], d["models"]
    lcb = pred.dataset_id.eq(HELD_DATASET)
    others = ~lcb
    code_counts = {view: {order: int(pred.loc[lcb, f"{view}_category_o{order}"].eq("code").sum()) for order in ORDERS}
                   for view in VIEWS}
    other_code = {view: {order: {"queries": int(pred.loc[others, f"{view}_category_o{order}"].eq("code").sum()),
                                 "by_dataset": ordered_counts(pred.loc[others & pred[f"{view}_category_o{order}"]
                                                                       .eq("code"), "dataset_id"])}
                         for order in ORDERS} for view in VIEWS}
    frame = pd.read_csv(TRANSFER_SCORES)
    require(len(frame) == int(lcb.sum()) and frame.dataset_id.eq(HELD_DATASET).all(), "Unexpected transfer rows")
    positions = d["index"].get_indexer(pd.MultiIndex.from_frame(frame[KEY]))
    require((positions >= 0).all() and len(set(positions)) == len(positions), "Transfer keys do not match")
    labels = pred.iloc[positions].reset_index(drop=True)
    mapping, consistent = {}, True
    for arm, column in TABLE_ARMS.items():
        view = column.split("_")[0]
        mapping[arm] = {}
        for order in ORDERS:
            groups = frame[f"{column}_model_o{order}"].groupby(labels[f"{view}_category_o{order}"])
            mapping[arm][order] = {cat: sorted(set(values)) for cat, values in groups}
            consistent &= all(len(v) == 1 for v in mapping[arm][order].values())
            for cat, model in TRANSFER_EXPECTED.items():
                if cat in mapping[arm][order]:
                    consistent &= mapping[arm][order][cat] == [model]
    same_b_a = all(frame[f"prefix_difficulty_model_o{o}"].equals(frame[f"prefix_category_model_o{o}"]) for o in ORDERS)
    same_d_c = all(frame[f"headtail_difficulty_model_o{o}"].equals(frame[f"headtail_category_model_o{o}"])
                   for o in ORDERS)
    coder_share = {}
    for label, method in TRANSFER_METHODS.items():
        columns = [c for c in frame.columns if c == f"{method}_model" or c.startswith(f"{method}_model_o")]
        coder_share[label] = float(np.mean(frame[columns].to_numpy() == CODER))
    require(frame.best_single_model.eq(QWEN3).all(), "Transfer Best Single is not Qwen3-8B")
    all_coder = np.logical_and.reduce([frame[f"headtail_category_model_o{o}"].eq(CODER).to_numpy() for o in ORDERS])
    rows = scores[positions[all_coder]]
    coder_acc = rows[:, models.index(CODER)].mean()
    qwen_acc = rows[:, models.index(QWEN3)].mean()
    # Cross-checks against the saved transfer scores (C's score = Coder's score on these rows).
    require(abs(frame.headtail_category[all_coder].mean() - coder_acc) < 1e-12, "Coder accuracy mismatch")
    require(abs(frame.best_single[all_coder].mean() - qwen_acc) < 1e-12, "Qwen3-8B accuracy mismatch")
    return {"held_out_queries": int(lcb.sum()), "train_queries": int(others.sum()),
            "lcb_code_labels": code_counts, "other_datasets_code_labels": other_code,
            "table_arm_category_to_model": mapping, "mapping_consistent_with_code_logic_math_rule": bool(consistent),
            "B_equals_A_models": bool(same_b_a), "D_equals_C_models": bool(same_d_c),
            "coder_decision_share": coder_share,
            "C_all_orders_coder": {"queries": int(all_coder.sum()), "coder_accuracy": float(coder_acc),
                                   "qwen3_8b_accuracy": float(qwen_acc)}}


# ---------------------------------------------------------------- Ek analiz F

def correct_models(d):
    rows = []
    for seed, mask in d["masks"].items():
        correct = d["scores"][~mask].sum(axis=1)
        saved = d["summary"]["per_seed"][str(seed)]["train_queries"]
        require(len(correct) == saved, f"Train size differs from summary.json for seed {seed}")
        rows.append({"seed": seed, "train_queries": len(correct), "more_than_one_correct": int((correct > 1).sum()),
                     "exactly_one_correct": int((correct == 1).sum()), "none_correct": int((correct == 0).sum())})
    return {"score_matrix_sha256": d["matrix_hash"], "matches_e05_score_matrix_sha256": True, "per_seed": rows}


# ---------------------------------------------------------------- Ek analiz G

def mean_differences(d):
    overall, secondary = d["summary"]["overall"], d["secondary"]["means"]
    e03 = d["e03_summary"]["test_split_mean_over_seeds"]
    hybrid, knn_prefix, knn_headtail = (secondary["hybrid_difficulty"], overall["knn_prefix"],
                                        overall["knn_headtail"])
    knn_rows = d["knn"]["test_split_per_seed"]
    excluding_zero = [int(seed) for seed, row in knn_rows.items()
                      if row["head_tail_minus_prefix"]["ci95"][0] > 0 or row["head_tail_minus_prefix"]["ci95"][1] < 0]
    ceilings = {"type_oracle_table": e03["analysis_type_oracle"]["sample_avg_mean"],
                "dataset_known_table": e03["analysis_dataset_router"]["sample_avg_mean"],
                "dataset_oracle": e03["dataset_oracle"]["sample_avg_mean"]}
    return {"hybrid_difficulty_minus_knn_prefix": {"sample": hybrid["sample_avg"] - knn_prefix["sample_avg"],
                                                   "dataset": hybrid["dataset_avg"] - knn_prefix["dataset_avg"]},
            "knn_headtail_minus_knn_prefix": {"sample": knn_headtail["sample_avg"] - knn_prefix["sample_avg"],
                                              "seeds_with_interval_excluding_zero": excluding_zero},
            "e03_sample_avg": ceilings,
            "knn_prefix_minus_e03_type_oracle_table": knn_prefix["sample_avg"] - ceilings["type_oracle_table"],
            "hybrid_difficulty_minus_e03_dataset_known_table":
                hybrid["sample_avg"] - ceilings["dataset_known_table"],
            "hybrid_difficulty_minus_e03_dataset_oracle": hybrid["sample_avg"] - ceilings["dataset_oracle"]}


# ---------------------------------------------------------------- README: Hız ve kaynak kullanımı

def timing(d):
    info, timings = d["inference"], d["inference"]["timings"]
    total = sum(entry["elapsed_seconds"] for entry in timings.values())
    wall = (datetime.fromisoformat(info["finished_utc"]) - datetime.fromisoformat(info["started_utc"])).total_seconds()
    ms = {question: {view: timings[f"{question}_o0"][f"{view}_ms_per_query_batch8"] for view in VIEWS}
          for question in ("category", "difficulty")}
    e03_ms = [order["milliseconds_per_query"] for order in d["e03_run_info"]["orders"]]
    return {"passes": len(timings), "pass_seconds_total": total, "pass_minutes_total": total / 60,
            "wall_clock_seconds": wall, "wall_clock_minutes_seconds": [int(wall // 60), int(wall % 60)],
            "started_utc": info["started_utc"], "finished_utc": info["finished_utc"],
            "ms_per_query_order0": ms, "arm_D_two_questions_headtail_ms": ms["category"]["headtail"]
                                                                         + ms["difficulty"]["headtail"],
            "difficulty_question_ms_min": min(ms["difficulty"].values()),
            "difficulty_question_ms_max": max(ms["difficulty"].values()),
            "e03_category_ms_per_order_min": min(e03_ms), "e03_category_ms_per_order_max": max(e03_ms)}


# ---------------------------------------------------------------- README: Sınırlılıklar (line endings)

def line_endings(d):
    """For the 17 hashes in run_info.json: CRLF in the working tree vs. LF content in Git."""
    rows = []
    for path, recorded in d["run_info"]["sha256"].items():
        data = (REPO_ROOT / path).read_bytes()
        blob = blob_sha(COMMITS["results"], path)
        rows.append({"path": path, "working_tree_crlf": b"\r\n" in data,
                     "working_tree_matches_recorded": sha256(data).hexdigest() == recorded,
                     "git_blob_matches_recorded": None if blob is None else blob == recorded,
                     "lf_normalized_matches_git_blob":
                         None if blob is None else sha256(data.replace(b"\r\n", b"\n")).hexdigest() == blob})
    return {"git_commit_compared": COMMITS["results"], "hashes": len(rows),
            "crlf_files": sum(r["working_tree_crlf"] for r in rows),
            "recorded_hash_differs_from_git_blob": sum(r["git_blob_matches_recorded"] is False for r in rows),
            "files": rows}


# ---------------------------------------------------------------- Markdown report

def seeds_text(seeds):
    return ", ".join(map(str, seeds)) or "—"


def yes(value):
    return {True: "evet", False: "hayır", None: "kontrol edilemedi"}[value]


def same(a, b):
    """Hash equality; None when one side could not be read (e.g. git unavailable)."""
    return None if a is None or b is None else a == b


def report(r):
    s, p, a, b, c = r["setup"], r["provenance"], r["A_difficulty_order_sensitivity"], r["B_low_support_cells"], \
        r["C_easy_label"]
    dd, e, f, g, t, le = (r["D_per_dataset"], r["E_livecodebench_transfer"], r["F_correct_models_per_train_query"],
                          r["G_mean_differences"], r["timing"], r["line_endings"])
    out = ["# E05 ek analizleri (`posthoc_analysis.py`)",
           "Bu dosya `posthoc_analysis.py` ile kayıtlı E05 dosyalarından üretilir. Yeni Laya veya model çalıştırması "
           "yoktur. Bölümler README'deki sırayı izler. Sayıların ham değerleri `posthoc_summary.json` içindedir. "
           "Girdi dosyalarının SHA-256 özetleri en sondadır."]

    out += ["## 1. Amaç ve Kurulum",
            markdown_table(["", "Değer"], [
                ["Sorgu", num(s["queries"])],
                ["423 tokendan uzun sorgu", f"{num(s['truncated_queries'])} ({pct(s['truncated_share'])})"],
                ["E03 `run_info.json` kesilen sorgu oranı", pct(s["e03_truncated_query_share"], 3)],
                ["Eğitim sorgusu (bölme başına)", f"{num(s['train_queries_min'])}–{num(s['train_queries_max'])}"],
                ["Test sorgusu (bölme başına)", f"{num(s['test_queries_min'])}–{num(s['test_queries_max'])}"],
                ["Beş bölmede test sorgusu", num(s["test_queries_total"])],
                ["Beş bölmede karar (× 3 sıra)", num(s["test_decisions_total"])]])]

    commits, starts, before = p["commits"], p["run_starts"], p["commit_before_run"]
    commit_rows = [[name, f"`{v['short']}`", v["committed"] or "—"] for name, v in commits.items()]
    start_rows = [[name, v["utc"], v["utc_plus_3"]] for name, v in starts.items()]
    run_py, knn_py = p["run_py"], p["knn_baseline_py"]
    history = [[f"`{name}`", ", ".join(f"`{c}`" for c in commits_) if commits_ else "—"]
               for name, commits_ in p["code_commits"].items()]
    out += ["## 2. Kayıt notları",
            "### Commit ve çalıştırma zamanları",
            markdown_table(["Commit", "Kısa özet", "Commit zamanı"], commit_rows),
            markdown_table(["Çalıştırma", "UTC", "UTC+3"], start_rows),
            f"- Laya/kNN kodu commit'i Laya çıkarımından önce: {yes(before['inference_code_before_inference'])}.",
            f"- Değerlendirme kodu commit'i `evaluate.py`'den önce: {yes(before['evaluation_code_before_evaluate'])}; "
            f"`evaluate_secondary.py`'den önce: {yes(before['evaluation_code_before_evaluate_secondary'])}.",
            "### Kodun Git geçmişi (dosyayı değiştiren commit'ler, yeniden eskiye)",
            markdown_table(["Dosya", "Commit'ler"], history),
            "### Özet kontrolleri",
            f"- `inference_info.json`'daki `run.py` özeti `{run_py['recorded_in_inference_info'][:8]}…`. "
            f"`{commits['evaluation_code']['short']}`'deki `run.py` ile aynı: "
            f"{yes(same(run_py['blob_at_evaluation_code_commit'], run_py['recorded_in_inference_info']))}; "
            f"`{commits['inference_code']['short']}`'deki ile aynı: "
            f"{yes(same(run_py['blob_at_inference_code_commit'], run_py['recorded_in_inference_info']))}; "
            f"çalışma ağacındaki ile aynı: {yes(same(run_py['working_tree'], run_py['recorded_in_inference_info']))}.",
            f"- `run_info.json`'daki `knn_baseline.py` özeti `{commits['inference_code']['short']}`'deki dosyayla "
            f"aynı: {yes(same(knn_py['blob_at_inference_code_commit'], knn_py['recorded_in_run_info']))}.",
            f"- Üç çalıştırma bilgisindeki (`run_info.json`, `secondary_run_info.json`, `inference_info.json`) "
            f"{p['recorded_hashes_checked']} özet çalışma ağacıyla karşılaştırıldı. Farklı olan: "
            f"{len(p['recorded_hash_mismatches_in_working_tree'])}."]

    k = r["knn_prefix_minus_a"]
    share_rows = [[model, pct(v["share"]["A"]), pct(v["share"]["B"]), num(v["B_over_A"], 2) if v["B_over_A"] else "—",
                   pct(v["share"]["C"]), pct(v["share"]["D"]), num(v["D_over_C"], 2) if v["D_over_C"] else "—"]
                  for model, v in r["model_share_changes"].items()]
    out += ["## 3. Sonuçlar",
            "### kNN · baş − A (`knn_summary.json`)",
            f"Beş bölmenin ortalaması {pts(k['sample_mean_diff'])} puan. Aralığı sıfırın üstünde olan bölmeler: "
            f"{seeds_text(k['positive_seeds'])}. Altında olan: {seeds_text(k['negative_seeds'])}.",
            "### Seçilen modellerde pay değişimi (`summary.json`)",
            markdown_table(["Model", "A", "B", "B / A", "C", "D", "D / C"], share_rows)]

    share_rows = [[VIEW_TR[x["view"]], f"{x['option_order']} ({DIFFICULTY_ORDERS[x['option_order']]})",
                   *[pct(x["shares"][level]) for level in LEVELS]] for x in a["difficulty_shares"]]
    der = a["derived"]
    out += ["## Ek analiz A. Zorluk cevabının seçenek sırasına duyarlılığı",
            f"Kaynak: `artifacts/e05_laya_predictions.csv`, {num(a['queries'])} sorgunun tamamı.",
            markdown_table(["Görünüm", "Sıra (seçenek dizilimi)", *[LEVEL_TR[level] for level in LEVELS]], share_rows),
            markdown_table(["Görünüm", "Üç sıranın aynı zorluk etiketini verdiği sorgu"],
                           [[VIEW_TR[v], pct(x)] for v, x in a["all_three_orders_agree"].items()]),
            markdown_table(["Sıra", "Baş ile baş+son'un kategori etiketi farklı"],
                           [[o, pct(x)] for o, x in a["category_differs_between_views"].items()]),
            f"- Sıra 1'de \"zor\" payı: baş {pct(der['order1_hard_share']['prefix'])}, baş+son "
            f"{pct(der['order1_hard_share']['headtail'])}. \"Orta\" payı: baş {pct(der['order1_medium_share']['prefix'])}, "
            f"baş+son {pct(der['order1_medium_share']['headtail'])}.",
            f"- Sıra 0 ve 2'de \"zor\" payı {pct(der['orders02_hard_share_min'])}–{pct(der['orders02_hard_share_max'])}.",
            f"- Kategori etiketinin görünümler arasında değiştiği sorgu oranı "
            f"{pct(der['category_change_min'])}–{pct(der['category_change_max'])}."]

    rows = b["by_view_order"]
    low_rows = [[f"{VIEW_TR[x['view']]}", x["option_order"], f"{x['cells_below_min_support']} / {x['cells']}",
                 f"{num(x['test_decisions_in_low_cells'])} / {num(x['test_decisions'])}",
                 pct(x["test_decision_share_in_low_cells"])] for x in rows]
    general = b["general_label_counts_all_queries"]
    out += ["## Ek analiz B. Düşük destekli hücreler",
            "Kaynak: `results/learned_cells.csv`, `artifacts/e05_laya_predictions.csv`, E03'ün bölme anahtarları. "
            f"Her bölme, görünüm ve sırada 24 hücre (8 kategori × 3 zorluk) vardır. \"Düşük destek\": "
            f"{b['min_support']}'dan az eğitim sorgusu.",
            markdown_table(["Görünüm", "Sıra", "Düşük destekli hücre", "Bu hücrelere düşen test kararı", "Pay"],
                           low_rows),
            f"- `general` hücreleri: {b['general_cells']}; {b['min_support']}'un altında kalan: "
            f"{b['general_cells_below_min_support']}.",
            markdown_table(["Görünüm", "`general` etiketi, sıra 0", "sıra 1", "sıra 2"],
                           [[VIEW_TR[v], *[general[v][str(o)] for o in ORDERS]] for v in VIEWS])]

    def top(counts, n=4):
        return ", ".join(f"{name} {num(v)}" for name, v in list(counts.items())[:n])

    easy_rows = [[VIEW_TR[x["view"]], x["option_order"], num(x["easy_queries"]), top(x["easy_by_dataset"]),
                  pct(x["easy_share_from_mbpp_meld_emorynlp"]), num(x["code_easy_queries"]),
                  top(x["code_easy_by_dataset"], 3)] for x in c["easy_labels_all_queries"]]
    cell_rows = [[VIEW_TR[v], f"{x['tables_choosing_coder']} / {x['tables']}",
                  ", ".join(f"{m} ({n})" for m, n in x["difficulty_models"].items()),
                  ", ".join(f"{m} ({n})" for m, n in x["category_models"].items()),
                  f"{num(x['train_support_min'])}–{num(x['train_support_max'])}"]
                 for v, x in c["code_easy_cells"].items()]
    shares = c["test_decision_share_by_dataset"]
    datasets = sorted(shares["D"][CODER])
    share_rows = [[name, pct(shares["B"][CODER][name]), pct(shares["D"][CODER][name]),
                   pct(shares["B"][COGITO][name]), pct(shares["D"][COGITO][name])] for name in datasets]
    order_rows = [[VIEW_TR[x["view"]], x["option_order"],
                   " / ".join(pct(x[level]["mean_candidate_success"]) for level in LEVELS),
                   pts(x["easy"]["difficulty_minus_category"])] for x in c["per_order_difficulty"]]
    checks = c["checks"]
    out += ["## Ek analiz C. \"Kolay\" etiketi hangi sorgulara gidiyor?",
            "Kaynak: `artifacts/e05_laya_predictions.csv` (bütün sorgular), `results/learned_cells.csv`, "
            "`artifacts/test_routes.csv.gz`, `results/per_difficulty.csv`.",
            "### Kolay etiketli sorgular (11.481 sorgunun tamamı)",
            markdown_table(["Görünüm", "Sıra", "Kolay", "En çok gelen veri kümeleri", "mbpp + meld + emorynlp payı",
                            "`code` × kolay", "`code` × kolay: veri kümeleri"], easy_rows),
            "### `code` × kolay hücresinin seçtiği model (`learned_cells.csv`)",
            "Kategori × zorluk tablosu (B ve D, seçilen $\\lambda$) ve yalnız kategori tablosu (A ve C). "
            "Her görünümde 5 bölme × 3 sıra = 15 tablo.",
            markdown_table(["Görünüm", "Qwen2.5-Coder seçen tablo", "Kategori × zorluk tablosunun seçimi",
                            "Yalnız kategori tablosunun seçimi", "Eğitim desteği"], cell_rows),
            "### Veri kümesine göre Qwen2.5-Coder ve cogito payı (test kararları, 5 bölme × 3 sıra)",
            markdown_table(["Veri kümesi", "Qwen2.5-Coder · B", "Qwen2.5-Coder · D", "cogito · B", "cogito · D"],
                           share_rows),
            "### Sıra bazında ortalama aday başarısı ve kolay kararlardaki kazanç (`per_difficulty.csv`)",
            "Kazanç: kategori × zorluk (B veya D) − kategori (A veya C), kolay etiketli test kararlarında.",
            markdown_table(["Görünüm", "Sıra", "Ort. aday başarısı: kolay / orta / zor", "Kolay kararlarda Δ (puan)"],
                           order_rows),
            f"- Altı görünüm–sıra birleşiminin hepsinde kolay < orta (ort. aday başarısı): "
            f"{yes(checks['easy_below_medium_candidate_success_in_all'])}.",
            f"- Altı birleşimin hepsinde kolay kararlardaki kazanç pozitif: {yes(checks['easy_gain_positive_in_all'])}."]

    rows = dd["per_dataset_mean_over_seeds"]
    data_rows = [[name, num(v["queries"], 1).removesuffix(",0"), num(100 * v["A"], 2), num(100 * v["D"], 2),
                  pts(v["D_minus_A"]), num(100 * v["knn_prefix"], 2), num(100 * v["hybrid_difficulty"], 2),
                  num(100 * v["best_single"], 2)] for name, v in rows.items()]
    check_rows = [[name, pct(v["mean_of_rows"]), pct(v["saved_dataset_avg"])]
                  for name, v in dd["dataset_avg_check"].items()]
    ranking = list(dd["D_minus_A_ranking"].items())
    out += ["## Ek analiz D. Veri kümesi bazında Sample-Avg (5 bölmenin ortalaması, %)",
            "Kaynak: `results/per_dataset.csv` ve karışım için `artifacts/hybrid_scores.csv.gz`.",
            markdown_table(["Veri kümesi", "Test sorgusu (ort.)", "A", "D", "D − A", "kNN · baş",
                            "Karışım · kat. × zor.", "Best Single"], data_rows),
            "Satırların ortalaması kayıtlı Dataset-Avg değerlerini verir (fark < 1e-12):",
            markdown_table(["Yöntem", "Satırların ortalaması", "Kayıtlı Dataset-Avg"], check_rows),
            "D − A en yüksek üç veri kümesi: " + ", ".join(f"{n} ({pts(v)})" for n, v in ranking[:3])
            + ". En düşük üç: " + ", ".join(f"{n} ({pts(v)})" for n, v in ranking[-3:]) + "."]

    code_rows = [[VIEW_TR[v], *[num(e["lcb_code_labels"][v][str(o)]) for o in ORDERS]] for v in VIEWS]
    other_rows = [[VIEW_TR[v], o, num(x["queries"]), top(x["by_dataset"], 3)]
                  for v in VIEWS for o, x in e["other_datasets_code_labels"][v].items()]
    labels = sorted({cat for arm in e["table_arm_category_to_model"].values() for order in arm.values() for cat in order})
    map_rows = []
    for arm in ("A", "C"):
        for cat in labels:
            chosen = [e["table_arm_category_to_model"][arm][str(o)].get(cat) for o in ORDERS]
            if any(chosen):
                map_rows.append([f"{arm} ({'baş' if arm == 'A' else 'baş+son'})", f"`{cat}`",
                                 *[", ".join(models) if models else "—" for models in chosen]])
    coder_rows = [[name, pct(v)] for name, v in e["coder_decision_share"].items()]
    cc = e["C_all_orders_coder"]
    out += ["## Ek analiz E. LiveCodeBench aktarımında etiketler ve seçilen modeller",
            "Kaynak: `artifacts/transfer_scores.csv.gz`, `artifacts/e05_laya_predictions.csv`, E01'in puan matrisi.",
            f"{num(e['held_out_queries'])} LiveCodeBench sorgusundan `code` etiketi alanlar:",
            markdown_table(["Görünüm", "Sıra 0", "Sıra 1", "Sıra 2"], code_rows),
            f"Diğer 14 veri kümesinin {num(e['train_queries'])} sorgusunda `code` etiketi alanlar:",
            markdown_table(["Görünüm", "Sıra", "`code` etiketli sorgu", "En çok gelen veri kümeleri"], other_rows),
            "Aktarımda tablo kollarının kategori etiketine göre seçtiği model. Yalnız LiveCodeBench'te görülen "
            "etiketler; \"—\": o sırada bu etiket hiç verilmedi.",
            markdown_table(["Kol", "Kategori", "Sıra 0", "Sıra 1", "Sıra 2"], map_rows),
            f"- B'nin seçimleri A ile aynı: {yes(e['B_equals_A_models'])}. D'nin seçimleri C ile aynı: "
            f"{yes(e['D_equals_C_models'])}.",
            f"- Her etiket tek bir modele gidiyor ve `code` → Qwen2.5-Coder, `logic` → Qwen3-8B, `math` → "
            f"GLM-Z1-9B-0414 kuralı bütün kol ve sıralarda geçerli: {yes(e['mapping_consistent_with_code_logic_math_rule'])}.",
            "Qwen2.5-Coder'ın karar payı (üç sıralı yöntemlerde 3 × 1.055 karar, kNN ve Best Single'da 1.055):",
            markdown_table(["Yöntem", "Qwen2.5-Coder payı"], coder_rows),
            f"C'nin üç sırada da Qwen2.5-Coder'a gönderdiği {num(cc['queries'])} sorguda doğru cevap oranı: "
            f"Qwen2.5-Coder {pct(cc['coder_accuracy'])}, Qwen3-8B {pct(cc['qwen3_8b_accuracy'])}."]

    f_rows = [[x["seed"], num(x["train_queries"]), num(x["more_than_one_correct"]), num(x["exactly_one_correct"]),
               num(x["none_correct"])] for x in f["per_seed"]]
    out += ["## Ek analiz F. Eğitim sorgularında doğru model sayısı",
            "Kaynak: `../01_strict_zero_shot/artifacts/per_query.csv` (20 modelin 0/1 puanları) ve E03'ün bölme "
            f"anahtarları. Matrisin SHA-256 özeti `{f['score_matrix_sha256'][:8]}…`; E05'in `score_matrix_sha256` "
            "değeriyle aynı (betik farklıysa durur).",
            markdown_table(["Seed", "Eğitim sorgusu", "Birden fazla model doğru", "Tek model doğru",
                            "Hiçbir model doğru değil"], f_rows)]

    e03 = g["e03_sample_avg"]
    out += ["## Ek analiz G. Ortalamalar arası farklar (eşleştirilmiş test yok)",
            markdown_table(["Fark", "Sample-Avg (puan)", "Dataset-Avg (puan)"], [
                ["Karışım · kat. × zor. − kNN · baş", pts(g["hybrid_difficulty_minus_knn_prefix"]["sample"]),
                 pts(g["hybrid_difficulty_minus_knn_prefix"]["dataset"])],
                ["kNN · baş+son − kNN · baş", pts(g["knn_headtail_minus_knn_prefix"]["sample"]), "—"],
                [f"kNN · baş − E03 tür kusursuz + tablo ({pct(e03['type_oracle_table'])})",
                 pts(g["knn_prefix_minus_e03_type_oracle_table"]), "—"],
                [f"Karışım · kat. × zor. − E03 veri kümesi kusursuz + tablo ({pct(e03['dataset_known_table'])})",
                 pts(g["hybrid_difficulty_minus_e03_dataset_known_table"]), "—"],
                [f"Karışım · kat. × zor. − E03 Dataset Oracle ({pct(e03['dataset_oracle'])})",
                 pts(g["hybrid_difficulty_minus_e03_dataset_oracle"]), "—"]]),
            "- `knn_summary.json`'da kNN · baş+son − kNN · baş aralığı sıfırı dışarıda bırakan bölmeler: "
            f"{seeds_text(g['knn_headtail_minus_knn_prefix']['seeds_with_interval_excluding_zero'])}."]

    ms = t["ms_per_query_order0"]
    minutes, seconds = t["wall_clock_minutes_seconds"]
    out += ["## Hız ve kaynak kullanımı",
            "Kaynak: `results/inference_info.json`; E03 için `../03_benchmark_informed/results/run_info.json`.",
            markdown_table(["", "Değer"], [
                [f"{t['passes']} Laya geçişinin toplam süresi",
                 f"{num(t['pass_seconds_total'], 2)} sn ({num(t['pass_minutes_total'], 1)} dk)"],
                ["Bütün çalışma (başlangıç–bitiş)", f"{minutes} dk {seconds} sn ({t['started_utc'][11:19]}–"
                                                     f"{t['finished_utc'][11:19]} UTC)"],
                ["Kategori sorusu, ms / sorgu (baş / baş+son)",
                 f"{num(ms['category']['prefix'], 2)} / {num(ms['category']['headtail'], 2)}"],
                ["Zorluk sorusu, ms / sorgu (baş / baş+son)",
                 f"{num(ms['difficulty']['prefix'], 2)} / {num(ms['difficulty']['headtail'], 2)}"],
                ["D'nin iki sorusu (baş+son)", f"{num(t['arm_D_two_questions_headtail_ms'], 2)} ms"],
                ["Zorluk sorusunun eklediği süre", f"{num(t['difficulty_question_ms_min'], 2)}–"
                                                   f"{num(t['difficulty_question_ms_max'], 2)} ms"],
                ["E03 kategori sorusu, sıra başına", f"{num(t['e03_category_ms_per_order_min'], 2)}–"
                                                     f"{num(t['e03_category_ms_per_order_max'], 2)} ms"]])]

    ending_rows = [[f"`{x['path']}`", yes(x["working_tree_crlf"]), yes(x["working_tree_matches_recorded"]),
                    yes(x["git_blob_matches_recorded"]), yes(x["lf_normalized_matches_git_blob"])]
                   for x in le["files"]]
    out += ["## Sınırlılıklar: SHA-256 özetleri ve satır sonları",
            f"`run_info.json`'daki {le['hashes']} özet, çalışma ağacındaki dosya ve `{le['git_commit_compared']}` "
            "commit'indeki Git içeriği (`git cat-file blob`) ile karşılaştırıldı.",
            markdown_table(["Dosya", "Çalışma ağacında CRLF", "Çalışma ağacı = kayıtlı özet", "Git içeriği = kayıtlı özet",
                            "CRLF → LF sonrası = Git içeriği"], ending_rows),
            f"- CRLF satır sonlu dosya: {le['crlf_files']} / {le['hashes']}. Kayıtlı özeti Git içeriğinden farklı "
            f"olan: {le['recorded_hash_differs_from_git_blob']} / {le['hashes']}."]

    input_rows = [[f"`{path}`", f"`{value}`"] for path, value in r["inputs"].items()]
    out += ["## Girdi dosyaları (SHA-256, çalışma ağacındaki baytlar)", markdown_table(["Dosya", "SHA-256"], input_rows)]
    return "\n\n".join(out) + "\n"


# ---------------------------------------------------------------- main

def main():
    require_utf8_mode("posthoc_analysis.py")
    clock = perf_counter()
    status = git_text("status", "--porcelain", "--untracked-files=all")
    lines = [] if not status else status.splitlines()
    print(f"Started {datetime.now(timezone.utc).isoformat()} · git HEAD {git_text('rev-parse', 'HEAD')} · "
          f"tracked changes {[line for line in lines if not line.startswith('??')]} · "
          f"untracked {[line[3:] for line in lines if line.startswith('??')]}", flush=True)
    inputs = {path.relative_to(REPO_ROOT).as_posix(): digest(path) for path in INPUT_FILES}
    d = load_data()
    print(f"Score matrix SHA-256 matches E05: {d['matrix_hash'][:8]}…", flush=True)
    cells = pd.read_csv(LEARNED_CELLS)
    routes = pd.read_csv(TEST_ROUTES, usecols=[*KEY, "seed", "option_order", "B_model", "D_model"])
    for seed in SPLIT_SEEDS:
        for order in ORDERS:
            part = routes[(routes.seed == seed) & (routes.option_order == order)]
            require(pd.MultiIndex.from_frame(part[KEY]).sort_values().equals(
                d["index"][d["masks"][seed]].sort_values()), f"test_routes keys differ from E03 split {seed}")
    result = {
        "script": "posthoc_analysis.py",
        "units": "shares and accuracies are fractions (0-1); differences are fraction differences (x100 = points)",
        "environment": {"python": sys.version.split()[0],
                        **{name: metadata.version(name) for name in ("numpy", "pandas")}},
        "setup": setup_numbers(d),
        "provenance": provenance(d),
        "knn_prefix_minus_a": knn_prefix_vs_a(d),
        "model_share_changes": model_share_changes(d),
        "A_difficulty_order_sensitivity": order_sensitivity(d),
        "B_low_support_cells": low_support(d, cells),
        "C_easy_label": easy_label(d, cells, routes),
        "D_per_dataset": per_dataset(d),
        "E_livecodebench_transfer": transfer(d),
        "F_correct_models_per_train_query": correct_models(d),
        "G_mean_differences": mean_differences(d),
        "timing": timing(d),
        "line_endings": line_endings(d),
        "inputs": inputs,
    }
    result = clean(result)
    text = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    markdown = report(result)
    with TemporaryDirectory(dir=HERE, prefix=".posthoc-") as folder:
        stage = Path(folder)
        (stage / OUT_JSON.name).write_text(text, encoding="utf-8", newline="\n")
        (stage / OUT_MD.name).write_text(markdown, encoding="utf-8", newline="\n")
        for target in (OUT_JSON, OUT_MD):
            os.replace(stage / target.name, target)
    print(markdown, flush=True)
    print(f"Saved {OUT_JSON.relative_to(REPO_ROOT).as_posix()} and {OUT_MD.relative_to(REPO_ROOT).as_posix()} "
          f"in {perf_counter() - clock:.1f} s", flush=True)


if __name__ == "__main__":
    main()
