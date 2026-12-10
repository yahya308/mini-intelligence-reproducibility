"""E08 evaluation: record-level scores of every re-run router and control, E07-A, Best Single; preregistered
contrasts with E07's paired bootstrap; the replication verdict against the paper's Table 11.

Conventions are E07's (``scoring.py``, itself E06's): Sample-Avg and Dataset-Avg, mean and SD (ddof = 0) over the
five official splits, ``paired_ci`` (2,000 draws, seed 0, unit = query; Dataset-Avg resampled within each dataset),
``summarize_pairs`` (robust = the 95% CI excludes 0 in the same direction in at least 3 of the 5 official splits).
E07-A's per-query scores come from E07's ``artifacts/routes.csv.gz`` (``D423_raw_*``), checked against E07's
recorded SHA-256 and recomputed from the outcome matrix.
"""

import importlib.util

import numpy as np
import pandas as pd

from e08_common import (E07_EVAL_INFO, E07_ROUTES, OFFICIAL, SPLIT_ORDER, THESIS, _atomic, file_sha256, read_json,
                        write_json)

import scoring as e07_scoring  # noqa: E402  (E07 scoring.py: paired_ci, summarize_pairs)

if "07_deep_finetune_long_context" not in (e07_scoring.__file__ or ""):
    raise ImportError(f"Imported the wrong scoring module: {e07_scoring.__file__}")
from shared.metrics import BOOTSTRAP_SAMPLES, BOOTSTRAP_SEED, dataset_avg, markdown_table  # noqa: E402

paired_ci, summarize_pairs, ROBUST_MIN_SPLITS = (e07_scoring.paired_ci, e07_scoring.summarize_pairs,
                                                  e07_scoring.ROBUST_MIN_SPLITS)

KEY = ["dataset_id", "split", "record_index"]
FAIR = ("fair_avengers", "fair_embedllm", "fair_graphrouter")
ABLATION = ("fair_graphrouter_const",)
CONTROLS = ("ctrl_gte_knn", "ctrl_gte_head")
REPLICATION = {  # method: (paper router, choice used for the verdict)
    "rep_avengers": ("Avengers", "choice"),
    "rep_embedllm_d1024": ("EmbedLLM", "choice_peak"),
    "rep_embedllm_d3584": ("EmbedLLM", "choice_peak"),
    "rep_graphrouter": ("GraphRouter", "choice_peak"),
}
TOLERANCE = ((1.0, "yeniden üretildi"), (2.0, "kısmen"))  # points of Dataset-Avg; above: "üretilemedi"
NOT_RUN = {"RouterDC": "yeniden çalıştırılmadı (gte-Qwen2-7B'nin tam fine-tuning'i, 8 × A800; ≈ 150–300 $)",
           "MODEL-SAT": "yeniden çalıştırılmadı (iki 7B modelin birlikte fine-tuning'i; ≈ 1.000–2.500 $)"}
LABELS = {
    "E07A": "E07-A (D423, kayıtlı)", "best_outer": "Best Single · dış eğitim",
    "fair_avengers": "Avengers · adil", "fair_embedllm": "EmbedLLM · adil", "fair_graphrouter": "GraphRouter · adil",
    "fair_graphrouter_const": "GraphRouter · adil, sabit görev vektörü", "ctrl_gte_knn": "gte-kNN (kontrol)",
    "ctrl_gte_head": "gte-başlık (kontrol)",
}


def table11():
    """PAPER_ROUTERS and COLUMNS of thesis/tools/check_llmrouterbench_table11.py (copied from the paper on
    24 Nov 2026; Dataset-Avg in percent; last element = Avg)."""
    path = THESIS / "tools" / "check_llmrouterbench_table11.py"
    spec = importlib.util.spec_from_file_location("e08_table11_tool", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    columns = [dataset for _, dataset in module.COLUMNS if dataset is not None and dataset != "avg"]
    return module.PAPER_ROUTERS, columns


def verdict(diff_points):
    for limit, word in TOLERANCE:
        if abs(diff_points) <= limit:
            return word
    return "üretilemedi"


def wording(row):
    """Preregistered thesis wording for a primary contrast E07-A - X (Dataset-Avg decides)."""
    robust = row["dataset"]["robust"]
    if robust == "positive":
        return "E07-A daha iyi (Dataset-Avg'de sağlam)"
    if robust == "negative":
        return "X daha iyi (Dataset-Avg'de sağlam)"
    return "aynı düzeyde / fark gösterilemedi"


# ------------------------------------------------------------------------------------------------- inputs

def load_e07a(ctx, check_sha=True):
    """E07-A's routed model and score per test record, per run, aligned to the E07 frame rows."""
    if check_sha:
        recorded = read_json(E07_EVAL_INFO)["outputs_sha256"]["routes.csv.gz"]
        if file_sha256(E07_ROUTES) != recorded:
            raise ValueError("E07 routes.csv.gz differs from E07's run_info_eval.json")
    routes = pd.read_csv(E07_ROUTES, dtype={"split_id": str})
    key_index = pd.MultiIndex.from_frame(ctx.frame[KEY])
    labels = ctx.labels
    out = {}
    for label, group in routes.groupby("split_id", sort=False):
        rows = key_index.get_indexer(pd.MultiIndex.from_frame(group[KEY]))
        if (rows < 0).any():
            raise ValueError(f"E07 routes of {label} contain unknown records")
        model = pd.Index(ctx.models).get_indexer(group["D423_raw_model"])
        if (model < 0).any() or not np.array_equal(labels[rows, model], group["D423_raw_score"].to_numpy()):
            raise ValueError(f"E07-A scores of {label} do not match the outcome matrix")
        out[label] = pd.Series(model, index=rows)
    return out


def method_choices(paths, method, label):
    path = paths.run_outputs(method, label)
    record_path = paths.run_record(method, label)
    if not path.exists() or not record_path.exists():
        return None
    record = read_json(record_path)
    if file_sha256(path) != record["outputs_sha256"]:
        raise ValueError(f"{path} differs from its run record")
    with np.load(path, allow_pickle=False) as data:
        arrays = {k: data[k] for k in data.files}
    return arrays, record


# ------------------------------------------------------------------------------------------------- evaluation

def per_dataset(scores, datasets):
    return {ds: float(np.mean(scores[datasets == ds])) for ds in np.unique(datasets)}


def evaluate(ctx, paths, labels=None, parts=None, methods=None, log=print):
    """Score every available method on every run. ``parts`` (default: the context's) gives each run's test rows."""
    parts = parts or ctx.parts
    labels = [s for s in SPLIT_ORDER if s in parts and (labels is None or s in labels)]
    frame, models, matrix = ctx.frame, ctx.models, ctx.labels
    e07a = load_e07a(ctx)
    fair_methods = methods or (*FAIR, *ABLATION, *CONTROLS)
    per_split, route_rows, records = {}, [], {}
    for label in labels:
        part = parts[label]
        test = np.asarray(part["test"])
        datasets = frame.dataset_id.to_numpy()[test]
        outer_best = int(matrix[ctx.parts[label]["train"]].mean(axis=0).argmax())
        values = {"best_outer": matrix[test, outer_best]}
        choices = {"best_outer": np.full(len(test), outer_best)}
        e07_choice = e07a[label].reindex(test).to_numpy()
        if np.isnan(e07_choice.astype(float)).any():
            raise ValueError(f"E07-A has no route for some test rows of {label}")
        values["E07A"], choices["E07A"] = matrix[test, e07_choice.astype(int)], e07_choice.astype(int)
        for method in fair_methods:
            got = method_choices(paths, method, label)
            if got is None:
                continue
            arrays, record = got
            if not np.array_equal(arrays["test_rows"], test):
                raise ValueError(f"{method} {label}: test rows differ from the run's test rows")
            values[method], choices[method] = matrix[test, arrays["choice"]], arrays["choice"]
            records.setdefault(method, {})[label] = record
        if label in OFFICIAL:
            for method, (_, verdict_choice) in REPLICATION.items():
                got = method_choices(paths, method, label)
                if got is None:
                    continue
                arrays, record = got
                if not np.array_equal(arrays["test_rows"], test):
                    raise ValueError(f"{method} {label}: test rows differ")
                for name in [k for k in arrays if k.startswith("choice")]:
                    key = f"{method}:{name.replace('choice_', '').replace('choice', 'routed')}"
                    values[key], choices[key] = matrix[test, arrays[name]], arrays[name]
                records.setdefault(method, {})[label] = record
        pairs = {}
        for method in (*FAIR, *ABLATION, *CONTROLS):
            if method in values:
                pairs[f"E07A-{method}"] = ("E07A", method)
        for method in (*FAIR, *ABLATION, *CONTROLS):  # prereg 6: X - Best Single (routers too; audit S5)
            if method in values:
                pairs[f"{method}-best_outer"] = (method, "best_outer")
        if "fair_graphrouter" in values and "fair_graphrouter_const" in values:
            pairs["fair_graphrouter-fair_graphrouter_const"] = ("fair_graphrouter", "fair_graphrouter_const")
        for method, (_, verdict_choice) in REPLICATION.items():
            fair = "fair_" + method.split("_")[1]
            for key in [k for k in values if k.startswith(method + ":")]:
                if fair in values:
                    pairs[f"{key}-{fair}"] = (key, fair)
        per_split[label] = {
            "n_test": int(len(test)), "best_outer_model": models[outer_best],
            "metrics": {m: {"sample_avg": float(v.mean()), "dataset_avg": dataset_avg(v, datasets)}
                        for m, v in values.items()},
            "per_dataset": {m: per_dataset(v, datasets) for m, v in values.items()},
            "paired": paired_ci(values, datasets, pairs) if pairs else {},
        }
        routes = frame.iloc[test][KEY].reset_index(drop=True)
        routes.insert(0, "split_id", label)
        for m in values:
            routes[f"{m}_model"] = np.asarray(models)[choices[m]]
            routes[f"{m}_score"] = values[m].astype(int)
        route_rows.append(routes)
        log(f"evaluated {label}: " + ", ".join(f"{m} {per_split[label]['metrics'][m]['dataset_avg']:.4f}"
                                              for m in values))
    summary = dict(per_split=per_split, runs=labels)
    official = [s for s in OFFICIAL if s in per_split]
    if official:
        common = set.intersection(*[set(per_split[s]["metrics"]) for s in official])
        summary["official_splits"] = official
        summary["official_means"] = {
            m: {f"{metric}_{stat}": float(fn([per_split[s]["metrics"][m][metric] for s in official]))
                for metric in ("sample_avg", "dataset_avg") for stat, fn in (("mean", np.mean), ("sd", np.std))}
            for m in sorted(common)}
        summary["official_per_dataset"] = {
            m: {ds: float(np.mean([per_split[s]["per_dataset"][m][ds] for s in official]))
                for ds in per_split[official[0]]["per_dataset"][m]} for m in sorted(common)}
        common_pairs = set.intersection(*[set(per_split[s]["paired"]) for s in official])
        if common_pairs:
            wrapped = {s: {"paired": {k: per_split[s]["paired"][k] for k in common_pairs}} for s in official}
            summary["official_pairs"] = summarize_pairs(wrapped, official)
            summary["primary_wording"] = {k: wording(v) for k, v in summary["official_pairs"].items()
                                          if k in {f"E07A-{m}" for m in FAIR}}
        summary["replication"] = replication_verdicts(summary, records, official)
    summary["bootstrap"] = {"draws": BOOTSTRAP_SAMPLES, "seed": BOOTSTRAP_SEED, "unit": "query (record)",
                            "dataset_avg": "stratified resampling within each dataset", "source": "E07 scoring.paired_ci"}
    summary["decision_rule"] = (f"robust if the 95% CI excludes 0 in the same direction in at least "
                                f"{ROBUST_MIN_SPLITS} of the 5 official splits; Dataset-Avg primary, Sample-Avg secondary")
    summary["not_run"] = NOT_RUN
    summary["input_sha256"] = {"e07_routes.csv.gz": file_sha256(E07_ROUTES)}
    routes = pd.concat(route_rows, ignore_index=True) if route_rows else pd.DataFrame()
    return summary, routes, records


def replication_verdicts(summary, records, official):
    paper, columns = table11()
    out = {}
    for method, (router, verdict_choice) in REPLICATION.items():
        recs = records.get(method, {})
        if not all(s in recs for s in official):
            continue
        code = [recs[s]["code_metrics"]["verdict"]["dataset_avg"] for s in official]
        code_sample = [recs[s]["code_metrics"]["verdict"]["sample_avg"] for s in official]
        name = verdict_choice.replace("choice_", "").replace("choice", "routed")
        record_level = [summary["per_split"][s]["metrics"][f"{method}:{name}"]["dataset_avg"] for s in official]
        paper_avg = paper[router][-1]
        code_mean = 100 * float(np.mean(code))
        out[method] = dict(
            router=router, paper_dataset_avg=paper_avg, selection=verdict_choice,
            code_prompt_level=dict(dataset_avg_mean=code_mean, dataset_avg_sd=100 * float(np.std(code)),
                                   sample_avg_mean=100 * float(np.mean(code_sample)),
                                   diff_points=code_mean - paper_avg, verdict=verdict(code_mean - paper_avg)),
            record_level=dict(dataset_avg_mean=100 * float(np.mean(record_level)),
                              diff_points=100 * float(np.mean(record_level)) - paper_avg),
            per_dataset_code=None)
        cells = [recs[s]["code_metrics"]["verdict"].get("per_dataset") for s in official]
        if all(cells):
            ours = {ds: 100 * float(np.mean([c[ds] for c in cells])) for ds in cells[0]}
            out[method]["per_dataset_code"] = {ds: dict(ours=ours.get(ds), paper=paper[router][i],
                                                        diff=None if ds not in ours else ours[ds] - paper[router][i])
                                               for i, ds in enumerate(columns)}
        peaks = [recs[s]["code_metrics"].get("last") for s in official]
        if all(peaks):
            out[method]["code_last_dataset_avg_mean"] = 100 * float(np.mean([p["dataset_avg"] for p in peaks]))
            out[method]["test_peak_optimism_points"] = code_mean - out[method]["code_last_dataset_avg_mean"]
    return out


# ------------------------------------------------------------------------------------------------- report

def pct(x):
    return "—" if x is None else f"{100 * x:.2f}"


def label_of(method):
    if method in LABELS:
        return LABELS[method]
    return method.replace("rep_", "replikasyon · ").replace(":", " · ")


def report(summary):
    S = summary
    lines = ["# E08 değerlendirme", ""]
    official = S.get("official_splits", [])
    if official:
        means = S["official_means"]
        order = [m for m in ("E07A", *FAIR, *ABLATION, *CONTROLS, "best_outer") if m in means]
        order += sorted(m for m in means if m.startswith("rep_"))
        lines += ["## Beş resmî bölmenin ortalaması (kayıt düzeyi, 11.481 kaydın test kısmı)", "",
                  markdown_table(["Yöntem", "Sample-Avg ± SS", "Dataset-Avg ± SS"],
                                 [[label_of(m), f"{pct(means[m]['sample_avg_mean'])} ± {pct(means[m]['sample_avg_sd'])}",
                                   f"{pct(means[m]['dataset_avg_mean'])} ± {pct(means[m]['dataset_avg_sd'])}"]
                                  for m in order]), ""]
        if "official_pairs" in S:
            rows = []
            for name, p in sorted(S["official_pairs"].items()):
                rows.append([name, f"{100 * p['dataset']['mean_diff']:+.2f}", ", ".join(p["dataset"]["ci_pos"]) or "—",
                             ", ".join(p["dataset"]["ci_neg"]) or "—", p["dataset"]["robust"],
                             f"{100 * p['sample']['mean_diff']:+.2f}", ", ".join(p["sample"]["ci_pos"]) or "—",
                             ", ".join(p["sample"]["ci_neg"]) or "—", p["sample"]["robust"]])
            lines += ["## Eşleştirilmiş kıyaslar (beş bölme; Dataset-Avg birincil)", "",
                      markdown_table(["Kıyas", "Δ Dataset-Avg", "GA > 0", "GA < 0", "Sağlam?", "Δ Sample-Avg",
                                      "GA > 0", "GA < 0", "Sağlam?"], rows), ""]
            if S.get("primary_wording"):
                lines += ["Önceden kayıtlı tez ifadesi (birincil kıyaslar): " +
                          "; ".join(f"{k}: {v}" for k, v in S["primary_wording"].items()), ""]
        rows = []
        for method, v in S.get("replication", {}).items():
            c = v["code_prompt_level"]
            rows.append([method, v["router"], f"{v['paper_dataset_avg']:.2f}", f"{c['dataset_avg_mean']:.2f}",
                         f"{c['diff_points']:+.2f}", c["verdict"], f"{v['record_level']['dataset_avg_mean']:.2f}",
                         "—" if "test_peak_optimism_points" not in v else f"{v['test_peak_optimism_points']:+.2f}"])
        if rows:
            lines += ["## Replikasyon kolu: Table 11 ile karşılaştırma (Dataset-Avg, %)", "",
                      markdown_table(["Koşu", "Yönlendirici", "Table 11", "Bizde (kodun ölçüsü)", "Fark", "Hüküm",
                                      "Bizde (kayıt düzeyi)", "Tepe − son epoch"], rows), ""]
        per_ds = S["official_per_dataset"]
        cols = [m for m in ("E07A", *FAIR, *CONTROLS, "best_outer") if m in per_ds]
        if cols:
            datasets = sorted(per_ds[cols[0]])
            lines += ["## Veri kümesi bazında doğruluk (beş bölmenin ortalaması, %)", "",
                      markdown_table(["Veri kümesi", *[label_of(m) for m in cols]],
                                     [[ds, *[pct(per_ds[m][ds]) for m in cols]] for ds in datasets]), ""]
    transfer = [s for s in ("livecodebench", "arcc") if s in S["per_split"]]
    if transfer:
        methods = [m for m in ("E07A", *FAIR, *ABLATION, *CONTROLS, "best_outer")
                   if all(m in S["per_split"][s]["metrics"] for s in transfer)]
        lines += ["## Aktarım (tek veri kümesi; Sample-Avg = Dataset-Avg)", "",
                  markdown_table(["Yöntem", *transfer],
                                 [[label_of(m), *[pct(S["per_split"][s]["metrics"][m]["sample_avg"]) for s in transfer]]
                                  for m in methods]), ""]
        rows = []
        for name in sorted({k for s in transfer for k in S["per_split"][s]["paired"]}):
            cells = []
            for s in transfer:
                p = S["per_split"][s]["paired"].get(name)
                cells.append("—" if p is None else f"{100 * p['sample_diff']:+.2f} [{100 * p['sample_ci95'][0]:+.2f}; "
                                                   f"{100 * p['sample_ci95'][1]:+.2f}]")
            rows.append([name, *cells])
        lines += [markdown_table(["Kıyas", *transfer], rows), ""]
    lines += ["## Çalıştırılmayan yönlendiriciler", "",
              *[f"- {k}: {v}; yayımlanan değer Table 11'de (†)." for k, v in S.get("not_run", {}).items()], ""]
    if S.get("not_run_degisiklik_1"):
        lines += ["## Çalıştırılmadı (Değişiklik 1, maliyet)", "",
                  *[f"- {k}: {v}" for k, v in S["not_run_degisiklik_1"].items()], ""]
    if S.get("determinism"):
        lines += ["## Belirlenimcilik denetimi (seed 42 tekrarlarının yerine)", "",
                  *[f"- {r}: {d['epochs']} epoch × 2, {'bit düzeyinde aynı' if d['all_identical'] else 'FARKLI'} "
                    f"({d.get('gpu')})" for r, d in S["determinism"].items()], ""]
    return "\n".join(lines) + "\n"


def write_outputs(paths, summary, routes):
    write_json(paths.results / "summary.json", summary)
    text = report(summary)
    _atomic(paths.results / "tables.md", lambda tmp: tmp.write_text(text, encoding="utf-8"))
    paths.artifacts.mkdir(parents=True, exist_ok=True)
    target = paths.artifacts / "routes_e08.csv.gz"
    tmp = target.with_name(".routes_e08.csv.gz.tmp")
    routes.to_csv(tmp, index=False, compression={"method": "gzip", "mtime": 0}, lineterminator="\n")
    tmp.replace(target)
    return {"routes_e08.csv.gz": file_sha256(target), "summary.json": file_sha256(paths.results / "summary.json"),
            "tables.md": file_sha256(paths.results / "tables.md")}
