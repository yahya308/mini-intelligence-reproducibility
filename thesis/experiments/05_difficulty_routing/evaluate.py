"""Evaluate the four preregistered E05 arms on the saved official E04 split keys."""

import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from hashlib import file_digest, sha256
from importlib import metadata
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd

from routing import E03_DIR, FOLDS, LEVELS, MIN_SUPPORT, STRENGTHS, TYPES, fit_cells, grouped_folds, model_choices, select_strength

HERE = Path(__file__).resolve().parent
THESIS = HERE.parents[1]
REPO_ROOT = THESIS.parent
sys.path.insert(0, str(THESIS))
from shared.benchmark import CONFIG, KEY, SPLIT_SEEDS, candidate_models, require_utf8_mode
from shared.metrics import BOOTSTRAP_SAMPLES, BOOTSTRAP_SEED, dataset_avg, markdown_table, paired_bootstrap
from bench_inputs import LAYA_KEYS, SPLIT_RECORDS, load_frame, load_test_masks

PREDICTIONS = HERE / "artifacts/e05_laya_predictions.csv"
KNN_ROUTES = HERE / "artifacts/knn_scores.csv"
E04_ROUTES = HERE.parent / "04_top_k_category_routing/artifacts/test_routes.csv"
INFERENCE_INFO = HERE / "results/inference_info.json"
KNN_SUMMARY = HERE / "results/knn_summary.json"
# Code and frozen inputs shared by evaluate.py and evaluate_secondary.py; hashed at the start of a run.
CODE_FILES = [HERE / "routing.py", HERE / "bench_inputs.py", HERE / "input_design.py", HERE / "knn_baseline.py",
              E03_DIR / "e03_design.py", HERE.parent / "02_profile_assisted_zero_shot/e02_design.py",
              THESIS / "shared/benchmark.py", THESIS / "shared/metrics.py", CONFIG]
INPUT_FILES = [PREDICTIONS, KNN_ROUTES, E04_ROUTES, INFERENCE_INFO, KNN_SUMMARY, LAYA_KEYS, SPLIT_RECORDS]
ROUTE_KEY = ["seed", "option_order", *KEY]
VIEWS = {"prefix": ("A", "B"), "headtail": ("C", "D")}
ARMS = ["A", "B", "C", "D"]
METHODS = [*ARMS, "best_single", "knn_prefix", "knn_headtail"]
PAIRS = [("D", "A"), ("B", "A"), ("D", "C"), ("C", "A"), ("D", "B"),
         ("D", "best_single"), ("D", "knn_prefix"), ("D", "knn_headtail")]
LABELS = {"A": "A · baş, kategori (E04-A)", "B": "B · baş, kategori × zorluk", "C": "C · baş+son, kategori",
          "D": "D · baş+son, kategori × zorluk (ana)", "best_single": "Best Single (eğitim)",
          "knn_prefix": "kNN · baş", "knn_headtail": "kNN · baş+son"}
VIEW_LABELS = {"prefix": "Baş (423)", "headtail": "Baş+son (211+212)"}
LEVEL_LABELS = {"easy": "kolay", "medium": "orta", "hard": "zor"}
TIE_RULES = {
    "arms_A_to_D": "e03_design.choose: highest table estimate; the train Best Single gets +1e-9, so ties go to it, "
                   "other exact ties go to the lowest model index",
    "category_prior_strength": "highest pooled inner-CV mean; exact ties go to the stronger category prior "
                               "(order category_only, 300, 100, 30, 0)",
    "knn_baselines": "knn_baseline.select_models: highest similarity-weighted estimate; estimates within 1e-10 "
                     "go to the highest train prior (mean train accuracy), then the lowest model index",
}
FOLD_SEEDING = ("Inner 5-fold CV inside each outer training split: distinct full prompts are shuffled with "
                "numpy.random.default_rng(fold seed) and assigned round-robin, so duplicate prompts share a fold. "
                "Fold seed = split seed; both views and all three option orders use the same folds.")


def run_info(script, code_files, input_files):
    """Capture time, git state, library versions and input hashes before any data is read."""
    started = datetime.now(timezone.utc).isoformat()

    def git(*args):
        try:
            return subprocess.check_output(["git", *args], cwd=REPO_ROOT, text=True, encoding="utf-8")
        except (OSError, subprocess.CalledProcessError):
            return None

    commit = git("rev-parse", "HEAD")
    status = git("status", "--porcelain", "--untracked-files=all")
    lines = None if status is None else status.splitlines()
    hashes = {}
    for path in [HERE / script, *code_files, *input_files]:
        with path.open("rb") as stream:
            hashes[path.relative_to(REPO_ROOT).as_posix()] = file_digest(stream, "sha256").hexdigest()
    return {
        "script": script,
        "started_utc": started,
        "git": {
            "commit": None if commit is None else commit.strip(),
            "dirty": None if lines is None else any(not line.startswith("??") for line in lines),
            "dirty_scope": "tracked files only, captured at start; untracked paths are listed separately",
            "tracked_changes": None if lines is None else [line for line in lines if not line.startswith("??")],
            "untracked": None if lines is None else [line[3:] for line in lines if line.startswith("??")],
        },
        "python": sys.version.split()[0],
        **{name: metadata.version(name) for name in ("numpy", "pandas", "scikit-learn")},
        "sha256": hashes,
    }


def finish_info(info, clock, scores):
    info["finished_utc"] = datetime.now(timezone.utc).isoformat()
    info["elapsed_seconds"] = round(perf_counter() - clock, 1)
    info["score_matrix_sha256"] = sha256(np.ascontiguousarray(scores, dtype=np.float64).tobytes()).hexdigest()
    return info


def aligned(table, keys, index):
    """Require one and only one source row for each expected key, in caller order."""
    source = table.set_index(index, verify_integrity=True)
    wanted = pd.MultiIndex.from_frame(keys[index])
    if not wanted.is_unique or len(source) != len(wanted) or not wanted.isin(source.index).all():
        raise ValueError(f"Query membership mismatch on {index}")
    return source.loc[wanted]


def coded_predictions(table, prefix, labels):
    result = []
    for order in range(3):
        codes = pd.Categorical(table[f"{prefix}_o{order}"], categories=labels).codes
        if (codes < 0).any():
            raise ValueError(f"Unknown or missing value in {prefix}_o{order}")
        result.append(codes)
    return np.stack(result)


def evaluate_view(view, seed, scores, test, categories, difficulties, folds):
    """Select on inner CV, refit full outer train, then look up test decisions by labels."""
    base, conditioned = VIEWS[view]
    train_scores = scores[~test]
    strength, cv_scores = select_strength(train_scores, categories[:, ~test], difficulties[:, ~test], folds)
    choices = {base: [], conditioned: []}
    cells = []
    for order, (cats, diffs) in enumerate(zip(categories, difficulties, strict=True)):
        fit = fit_cells(train_scores, cats[~test], diffs[~test])
        tables = {}
        for name, value in [(base, np.inf), (conditioned, strength)]:
            tables[name] = model_choices(fit, value)
            choices[name].append(tables[name][cats[test], diffs[test]])
        for i, category in enumerate(TYPES):
            for j, level in enumerate(LEVELS):
                cells.append(dict(seed=seed, view=view, option_order=order, category=category, difficulty=level,
                                  train_support=int(fit.counts[i, j]), selected_strength=strength_label(strength),
                                  category_index=int(tables[base][i, j]),
                                  difficulty_index=int(tables[conditioned][i, j])))
    cv = dict(selected=strength_label(strength), mean_by_strength=dict(zip(map(strength_label, STRENGTHS), cv_scores)))
    return {name: np.stack(values) for name, values in choices.items()}, cells, cv


def strength_label(value):
    return "category_only" if np.isinf(value) else str(int(value))


def checked_models(table, model_col, score_col, scores, models):
    chosen = pd.Categorical(table[model_col], categories=models).codes
    if (chosen < 0).any() or not np.array_equal(scores[np.arange(len(chosen)), chosen], table[score_col].to_numpy()):
        raise ValueError(f"Model or answer score mismatch in {model_col}")
    return chosen


def paired_dataset_interval(diff, datasets):
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = np.zeros(BOOTSTRAP_SAMPLES)
    names = np.unique(datasets)
    for name in names:
        group = diff[datasets == name]
        indices = rng.integers(len(group), size=(BOOTSTRAP_SAMPLES, len(group)))
        draws += group[indices].mean(axis=1) / len(names)
    return np.percentile(draws, [2.5, 97.5]).tolist()


def compare(a, b, means, choices, answers, datasets):
    diff = means[a] - means[b]
    changed = choices[a] != choices[b]
    outcome = (answers[a] - answers[b])[changed]
    return dict(sample=paired_bootstrap(means[a], means[b]),
                dataset=dict(mean=dataset_avg(diff, datasets), ci95=paired_dataset_interval(diff, datasets)),
                decisions=int(changed.size), changed=int(changed.sum()),
                wins=int((outcome > 0).sum()), losses=int((outcome < 0).sum()), ties=int((outcome == 0).sum()))


def aggregate(per_seed):
    overall = {}
    for method in METHODS:
        rows = pd.DataFrame([entry["metrics"][method] for entry in per_seed.values()])
        overall[method] = dict(sample_avg=float(rows.sample_avg.mean()), dataset_avg=float(rows.dataset_avg.mean()),
                               sample_std=float(rows.sample_avg.std(ddof=0)),
                               dataset_std=float(rows.dataset_avg.std(ddof=0)))
    comparisons = {}
    for a, b in PAIRS:
        name = f"{a}-{b}"
        rows = {seed: entry["comparisons"][name] for seed, entry in per_seed.items()}
        result = {key: sum(row[key] for row in rows.values()) for key in ("decisions", "changed", "wins", "losses", "ties")}
        for metric in ("sample", "dataset"):
            result[metric] = dict(mean=float(np.mean([value[metric]["mean"] for value in rows.values()])),
                                  positive_seeds=[seed for seed, row in rows.items() if row[metric]["ci95"][0] > 0],
                                  negative_seeds=[seed for seed, row in rows.items() if row[metric]["ci95"][1] < 0])
        comparisons[name] = result
    return overall, comparisons


def difficulty_summary(by_level, n_models):
    """Pool seeds and option orders: decisions per predicted level and success of both table rules."""
    columns = ["queries", "correct_model_answers", "category_success", "difficulty_success"]
    totals = pd.DataFrame(by_level).groupby(["view", "difficulty"], sort=False)[columns].sum()
    rows = []
    for (view, level), row in totals.iterrows():
        n = int(row.queries)
        rate = (lambda value: float(value / n) if n else None)
        rows.append(dict(view=view, difficulty=level, decisions=n,
                         share=float(n / totals.loc[view, "queries"].sum()),
                         mean_candidate_success=float(row.correct_model_answers / (n * n_models)) if n else None,
                         category_success=rate(row.category_success), difficulty_success=rate(row.difficulty_success)))
    return rows


def model_selection(counts, models, decisions):
    return dict(decisions_per_method=int(decisions),
                **{arm: {model: dict(count=int(n), share=float(n / decisions)) for model, n in zip(models, totals)}
                   for arm, totals in counts.items()})


def seed_list(seeds):
    return ", ".join(map(str, seeds)) or "—"


def pct(value):
    return "—" if value is None else f"{value:.2%}"


def report(summary):
    results = summary["overall"]
    pairs = summary["comparisons"]
    per_seed = summary["per_seed"]
    rows = [[LABELS[name], f"{row['sample_avg']:.2%}", f"{row['dataset_avg']:.2%}",
             f"{100 * row['sample_std']:.2f}"] for name, row in results.items()]
    seed_rows = [[seed, entry["train_queries"], entry["test_queries"],
                  *[f"{entry['metrics'][m]['sample_avg']:.2%}" for m in METHODS]] for seed, entry in per_seed.items()]
    changes = [[name, f"{row['sample']['mean'] * 100:+.2f}", seed_list(row["sample"]["positive_seeds"]),
                seed_list(row["sample"]["negative_seeds"]),
                row["changed"], row["wins"], row["losses"], row["ties"]] for name, row in pairs.items()]
    dataset_changes = [[name, f"{row['dataset']['mean'] * 100:+.2f}", seed_list(row["dataset"]["positive_seeds"]),
                        seed_list(row["dataset"]["negative_seeds"])] for name, row in pairs.items()]
    strengths = list(map(strength_label, STRENGTHS))
    cv_rows = [[seed, VIEW_LABELS[view], entry["cv"][view]["selected"],
                *[f"{entry['cv'][view]['mean_by_strength'][s]:.3%}" for s in strengths]]
               for seed, entry in per_seed.items() for view in VIEWS]
    level_rows = [[VIEW_LABELS[row["view"]], LEVEL_LABELS[row["difficulty"]], row["decisions"], pct(row["share"]),
                   pct(row["mean_candidate_success"]), pct(row["category_success"]), pct(row["difficulty_success"]),
                   "—" if row["decisions"] == 0 else f"{100 * (row['difficulty_success'] - row['category_success']):+.2f}"]
                  for row in summary["per_difficulty"]]
    selection = summary["model_selection"]
    used = [m for m in selection["A"] if any(selection[arm][m]["count"] for arm in ARMS)]
    used.sort(key=lambda m: (-selection["D"][m]["count"], -selection["A"][m]["count"], m))
    selection_rows = [[model, *[f"{selection[arm][model]['count']} ({selection[arm][model]['share']:.2%})" for arm in ARMS]]
                      for model in used]
    sections = ["# E05 sonuçları", "## Beş bölmenin ortalaması",
                markdown_table(["Yöntem", "Sample-Avg", "Dataset-Avg", "Sample-Avg SS (puan)"], rows),
                "A ve B sorgunun ilk 423 tokenını kullanır. C ve D ilk 211 ve son 212 tokenı kullanır. "
                "A ve C kategoriye, B ve D kategori ve zorluğa göre seçim yapar. Ana yöntem D'dir. "
                "A'nın her seçimi E04-A'nın kayıtlı seçimiyle birebir aynıdır (her bölme ve seçenek sırası için doğrulandı).",
                "## Bölme bazında Sample-Avg",
                markdown_table(["Seed", "Eğitim", "Test", *METHODS], seed_rows),
                "## Eşleştirilmiş farklar ve değişen kararlar",
                "Güven aralıkları bölme başına 2.000 eşleştirilmiş sorgu örneklemiyle hesaplanır. "
                "Model değişimleri her sorguda üç seçenek sırası için ayrı sayılır.",
                "### Sample-Avg",
                markdown_table(["Kıyas", "Δ Sample-Avg (puan)", "GA > 0", "GA < 0", "Değişim", "Kazanım",
                                "Kayıp", "Eşit"], changes),
                "### Dataset-Avg",
                "Dataset-Avg aralıkları için eşleştirilmiş farklar her veri kümesi içinde yeniden örneklenir; "
                "veri kümeleri eşit ağırlık alır.",
                markdown_table(["Kıyas", "Δ Dataset-Avg (puan)", "GA > 0", "GA < 0"], dataset_changes),
                "## Kategori ortalamasına verilen ağırlık",
                "Seçim her bölmenin eğitim sorgularında, aynı promptları aynı katta tutan beş katlı çapraz "
                "doğrulamayla yapılır. Değerler üç seçenek sırası ve beş kat üzerinden havuzlanmış ortalama sorgu "
                "başarısıdır. Eşitlikte kategori ortalamasına daha çok ağırlık veren değer seçilir. "
                "`category_only` sonsuz sözde gözlemdir; bu durumda B = A ve D = C olur.",
                markdown_table(["Seed", "Görünüm", "Seçilen", *strengths], cv_rows),
                "## Zorluk düzeyine göre",
                "Laya'nın tahmin ettiği zorluk düzeyine göre test kararları. Beş bölme ve üç seçenek sırası "
                "toplanır. Ortalama aday başarısı 20 modelin o sorulardaki ortalama doğruluğudur. Kategori sütunu "
                "A veya C'nin, kategori × zorluk sütunu B veya D'nin başarısıdır.",
                markdown_table(["Görünüm", "Zorluk", "Karar", "Pay", "Ort. aday başarısı", "Kategori",
                                "Kategori × zorluk", "Δ (puan)"], level_rows),
                "## Seçilen modeller",
                f"Her kolun paydası {selection['decisions_per_method']} karardır (beş bölmenin test sorguları × "
                "üç seçenek sırası). Yalnız en az bir kolda seçilen modeller gösterilir.",
                markdown_table(["Model", *ARMS], selection_rows)]
    return "\n\n".join(sections) + "\n"


def main():
    require_utf8_mode("evaluate.py")
    clock = perf_counter()
    info = run_info("evaluate.py", CODE_FILES, INPUT_FILES)
    frame = load_frame().reset_index(drop=True)
    masks = load_test_masks(frame)
    keys = frame[KEY]
    models = candidate_models()
    model_names = np.array(models)
    scores = frame[models].to_numpy(dtype=float)
    if not np.isin(scores, [0., 1.]).all():
        raise ValueError("Performance score matrix must be binary and complete")
    predictions = aligned(pd.read_csv(PREDICTIONS), keys, KEY)
    inputs = {view: (coded_predictions(predictions, f"{view}_category", TYPES),
                     coded_predictions(predictions, f"{view}_difficulty", LEVELS)) for view in VIEWS}
    e04 = pd.read_csv(E04_ROUTES, usecols=[*ROUTE_KEY, "E04-A_model", "E04-A_score"])
    knn = pd.read_csv(KNN_ROUTES)
    for checkpoint in (e04, knn):
        if set(checkpoint.seed) != set(SPLIT_SEEDS):
            raise ValueError("Baseline split seeds differ from the protocol")

    per_seed, all_routes, learned_cells, by_dataset, by_level = {}, [], [], [], []
    counts = {arm: np.zeros(len(models), dtype=int) for arm in ARMS}
    for seed in SPLIT_SEEDS:
        test = masks[seed]
        scores_test = scores[test]
        test_keys = keys.loc[test].copy()
        datasets = test_keys.dataset_id.to_numpy()
        folds = grouped_folds(frame.loc[~test, "prompt"], seed)
        choices, cv = {}, {}
        for view, (categories, difficulties) in inputs.items():
            view_choices, cells, cv[view] = evaluate_view(view, seed, scores, test, categories, difficulties, folds)
            choices.update(view_choices)
            learned_cells.extend(cells)
        best = scores[~test].mean(axis=0).argmax()
        choices["best_single"] = np.full_like(choices["A"], best)
        neighbors = aligned(knn.loc[knn.seed == seed], test_keys, KEY)
        for view, source in [("prefix", "prefix"), ("headtail", "head_tail")]:
            chosen = checked_models(neighbors, f"{source}_model", f"{source}_score", scores_test, models)
            choices[f"knn_{view}"] = np.broadcast_to(chosen, choices["A"].shape)
        answers = {arm: scores_test[np.arange(len(test_keys)), selected] for arm, selected in choices.items()}
        means = {arm: values.mean(axis=0) for arm, values in answers.items()}
        per_seed[seed] = dict(train_queries=int((~test).sum()), test_queries=int(test.sum()), fold_seed=seed, cv=cv,
                              metrics={arm: dict(sample_avg=float(v.mean()), dataset_avg=dataset_avg(v, datasets))
                                       for arm, v in means.items()},
                              comparisons={f"{a}-{b}": compare(a, b, means, choices, answers, datasets) for a, b in PAIRS})
        for arm in ARMS:
            counts[arm] += np.bincount(choices[arm].ravel(), minlength=len(models))
        for dataset in np.unique(datasets):
            selected = datasets == dataset
            by_dataset.append(dict(seed=seed, dataset=dataset, queries=int(selected.sum()),
                                   **{arm: float(v[selected].mean()) for arm, v in means.items()}))
        for order in range(3):
            routes = test_keys.assign(seed=seed, option_order=order)
            prior = aligned(e04.loc[(e04.seed == seed) & (e04.option_order == order)], routes, ROUTE_KEY)
            replay = checked_models(prior, "E04-A_model", "E04-A_score", scores_test, models)
            if not np.array_equal(replay, choices["A"][order]):
                raise ValueError(f"Prefix category route differs from E04-A at {seed=} {order=}")
            for arm in ARMS:
                routes[f"{arm}_model"] = model_names[choices[arm][order]]
                routes[f"{arm}_score"] = answers[arm][order].astype(int)
            for view in VIEWS:
                base, conditioned = VIEWS[view]
                diff_order = inputs[view][1][order, test]
                for j, level in enumerate(LEVELS):
                    ids = diff_order == j
                    by_level.append(dict(seed=seed, option_order=order, view=view, difficulty=level,
                                         queries=int(ids.sum()), correct_model_answers=int(scores_test[ids].sum()),
                                         category_success=int(answers[base][order, ids].sum()),
                                         difficulty_success=int(answers[conditioned][order, ids].sum())))
            all_routes.append(routes)
        print(f"Seed {seed} · " + " | ".join(f"{arm} {means[arm].mean():.2%}" for arm in ARMS), flush=True)
    overall, comparisons = aggregate(per_seed)
    decisions = 3 * sum(entry["test_queries"] for entry in per_seed.values())
    summary = dict(main_method="D", main_comparison="D-A", overall=overall, comparisons=comparisons,
                   per_difficulty=difficulty_summary(by_level, len(models)),
                   model_selection=model_selection(counts, models, decisions),
                   per_seed=per_seed, protocol=dict(queries=len(frame), models=models, datasets=sorted(set(frame.dataset_id)),
                   test_seeds=SPLIT_SEEDS, option_orders=3, min_train_queries=MIN_SUPPORT,
                   category_prior_strengths=list(map(strength_label, STRENGTHS)), training_folds=FOLDS,
                   fold_seeding=FOLD_SEEDING, tie_rules=TIE_RULES,
                   bootstrap_samples=BOOTSTRAP_SAMPLES, bootstrap_seed=BOOTSTRAP_SEED,
                   verified_e04_routes=sum(len(routes) for routes in all_routes)))
    results, artifacts = HERE / "results", HERE / "artifacts"
    results.mkdir(exist_ok=True)
    learned = pd.DataFrame(learned_cells)
    learned["category_model"] = model_names[learned.pop("category_index").to_numpy()]
    learned["difficulty_model"] = model_names[learned.pop("difficulty_index").to_numpy()]
    finish_info(info, clock, scores)
    with TemporaryDirectory(dir=HERE, prefix=".evaluate-") as folder:
        stage = Path(folder)
        pd.concat(all_routes).to_csv(stage / "test_routes.csv.gz", index=False,
                                     compression={"method": "gzip", "mtime": 0}, lineterminator="\n")
        learned.to_csv(stage / "learned_cells.csv", index=False, lineterminator="\n")
        pd.DataFrame(by_dataset).to_csv(stage / "per_dataset.csv", index=False, lineterminator="\n")
        pd.DataFrame(by_level).to_csv(stage / "per_difficulty.csv", index=False, lineterminator="\n")
        (stage / "tables.md").write_text(report(summary), encoding="utf-8")
        (stage / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
        (stage / "run_info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
        for file in ["learned_cells.csv", "per_dataset.csv", "per_difficulty.csv", "tables.md", "test_routes.csv.gz",
                     "summary.json", "run_info.json"]:
            os.replace(stage / file, (artifacts if file == "test_routes.csv.gz" else results) / file)
    print(f"Saved E05 results in {info['elapsed_seconds']:.0f} s", flush=True)


if __name__ == "__main__":
    main()
