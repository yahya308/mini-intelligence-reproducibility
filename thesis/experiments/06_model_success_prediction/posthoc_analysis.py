"""Recompute every derived E06 number that the README cites but the experiment scripts do not print.

evaluate.py writes per-split values (metrics, paired differences with 95% intervals, Brier and log loss, fallback
effects) and five-split means of the metrics only. The README also cites five-split means and standard deviations,
means of paired differences, the splits whose interval excludes zero, five-split means of Brier/log loss, fallback
totals, run durations, GPU memory in GB, per-prompt release timings and checkpoint sizes. They come from here.

Inputs (saved files only; no benchmark JSON is loaded and no model is run):
- results/summary.json, training_info.json, features_info.json, run_info.json, arc_e05_run_info.json,
  arc_e05_fit.json, release_check.json
- artifacts/checkpoints/*.pt (file size and SHA-256 only)

Outputs (LF line endings, byte-identical on re-runs with the same inputs):
- results/posthoc_summary.json: all numbers. Accuracies are fractions (0-1); differences are fraction differences
  (x 100 = points). Input SHA-256 hashes are recorded under "inputs".
- results/posthoc_tables.md: the same numbers as Turkish tables, in the order of the README sections.
Run time and the git state at run time are printed to stdout only (logs/posthoc_analysis.log).

Run from the repository root:
    .venv\\Scripts\\python.exe -X utf8 thesis\\experiments\\06_model_success_prediction\\posthoc_analysis.py
"""

import json
import math
import os
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from hashlib import file_digest
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

HERE = Path(__file__).resolve().parent
THESIS = HERE.parents[1]
REPO_ROOT = THESIS.parent
sys.path.insert(0, str(THESIS))
from shared.benchmark import SPLIT_SEEDS, require_utf8_mode  # noqa: E402
from shared.metrics import markdown_table  # noqa: E402

RESULTS, ARTIFACTS = HERE / "results", HERE / "artifacts"
SUMMARY = RESULTS / "summary.json"
TRAINING = RESULTS / "training_info.json"
FEATURES = RESULTS / "features_info.json"
RUN_INFO = RESULTS / "run_info.json"
ARC_RUN_INFO = RESULTS / "arc_e05_run_info.json"
ARC_FIT = RESULTS / "arc_e05_fit.json"
RELEASE = RESULTS / "release_check.json"
CHECKPOINTS = ARTIFACTS / "checkpoints"
OUT_JSON = RESULTS / "posthoc_summary.json"
OUT_MD = RESULTS / "posthoc_tables.md"
UTC3 = timezone(timedelta(hours=3))

SEEDS = [str(seed) for seed in SPLIT_SEEDS]
TRANSFER = ["livecodebench", "arcc"]
ARMS = ["A_raw", "B_raw", "A_gate", "B_gate"]
METHODS = ARMS + ["best_outer", "best_fit", "knn_prefix", "knn_headtail", "e05_hybrid"]
LABELS = {
    "A_raw": "E06-A · ham", "B_raw": "E06-B · ham", "A_gate": "E06-A · eşikli", "B_gate": "E06-B · eşikli",
    "best_outer": "Best Single · dış eğitim", "best_fit": "Best Single · %85 eğitim kısmı",
    "knn_prefix": "E05 kNN · baş", "knn_headtail": "E05 kNN · baş+son", "e05_hybrid": "E05 hibrit · baş+son",
}
SPLIT_LABELS = {"livecodebench": "LiveCodeBench", "arcc": "ARC-Challenge"}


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


def ci(interval, digits=2):
    return f"[{pts(interval[0], digits)}; {pts(interval[1], digits)}]"


def seeds_text(seeds):
    return ", ".join(seeds) if seeds else "—"


def threshold_text(name):
    """Turkish label of a threshold-grid entry of train.py ('always_fallback', '0.025', ...)."""
    return "∞ (hep geri dön)" if name == "always_fallback" else num(float(name), len(name.split(".")[1].rstrip("0")))


def small(value):
    """Three significant digits with a decimal comma, e.g. 0,0752."""
    return f"{value:.3g}".replace(".", ",")


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def git_text(*args):
    try:
        return subprocess.run(["git", *args], cwd=REPO_ROOT, check=True, capture_output=True,
                              text=True, encoding="utf-8").stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def clean(value):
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


def seconds_between(start, finish):
    return (datetime.fromisoformat(finish) - datetime.fromisoformat(start)).total_seconds()


def local(stamp):
    return datetime.fromisoformat(stamp).astimezone(UTC3).strftime("%H:%M:%S")


# ---------------------------------------------------------------- sections

def official_means(summary):
    out = {}
    for method in METHODS:
        sample = [summary["per_split"][s]["metrics"][method]["sample_avg"] for s in SEEDS]
        dataset = [summary["per_split"][s]["metrics"][method]["dataset_avg"] for s in SEEDS]
        stored = summary["official_means"][method]
        require(math.isclose(np.mean(sample), stored["sample_avg"], abs_tol=1e-12)
                and math.isclose(np.mean(dataset), stored["dataset_avg"], abs_tol=1e-12),
                f"Five-split mean of {method} differs from summary.json official_means")
        out[method] = {"sample_mean": float(np.mean(sample)), "sample_sd": float(np.std(sample)),
                       "dataset_mean": float(np.mean(dataset)), "dataset_sd": float(np.std(dataset)),
                       "sample_by_seed": dict(zip(SEEDS, sample)), "dataset_by_seed": dict(zip(SEEDS, dataset))}
    return out


def paired_means(summary):
    out = {}
    for pair in summary["per_split"][SEEDS[0]]["paired"]:
        rows = {s: summary["per_split"][s]["paired"][pair] for s in SEEDS}
        out[pair] = {
            "sample_diff_mean": float(np.mean([r["sample_diff"] for r in rows.values()])),
            "dataset_diff_mean": float(np.mean([r["dataset_diff"] for r in rows.values()])),
            "sample_ci_above_zero": [s for s, r in rows.items() if r["sample_ci95"][0] > 0],
            "sample_ci_below_zero": [s for s, r in rows.items() if r["sample_ci95"][1] < 0],
            "dataset_ci_above_zero": [s for s, r in rows.items() if r["dataset_ci95"][0] > 0],
            "dataset_ci_below_zero": [s for s, r in rows.items() if r["dataset_ci95"][1] < 0],
            "by_seed": rows,
        }
    return out


def training(info):
    splits = {}
    for label, record in info["per_split"].items():
        splits[label] = {key: record[key] for key in ("outer_train", "fit", "validation", "test", "fit_best_model",
                                                      "outer_train_best_model")}
        splits[label]["arms"] = {arm: {key: value[key] for key in ("best_epoch", "min_val_bce", "threshold",
                                                                   "val_successes_by_threshold", "seconds",
                                                                   "trainable_parameters", "checkpoint_sha256")}
                                 for arm, value in record["arms"].items()}
    official = [info["per_split"][s] for s in SEEDS]
    params = {arm: {v["arms"][arm]["trainable_parameters"] for v in info["per_split"].values()} for arm in ("A", "B")}
    require(all(len(v) == 1 for v in params.values()), "Trainable parameter count differs between splits")
    a, b = params["A"].pop(), params["B"].pop()
    ranges = {key: [min(r[key] for r in official), max(r[key] for r in official)]
              for key in ("outer_train", "fit", "validation", "test")}
    return {"splits": splits, "official_ranges": ranges, "threshold_grid": info["settings"]["threshold_grid"],
            "trainable_parameters": {"A": a, "B": b, "lora_only": b - a},
            "arm_seconds_total": sum(arm["seconds"] for r in info["per_split"].values() for arm in r["arms"].values())}


def gating(summary):
    per_split = {label: summary["per_split"][label]["fallback"] for label in SEEDS + TRANSFER}
    totals = {}
    for arm in ("A", "B"):
        totals[arm] = {key: sum(per_split[s][arm][key] for s in SEEDS)
                       for key in ("n", "triggered", "changed_model", "gained", "lost")}
    return {"per_split": per_split, "official_totals": totals}


def calibration(summary):
    per_split = {label: summary["per_split"][label]["probabilities"] for label in SEEDS + TRANSFER}
    means = {arm: {metric: float(np.mean([per_split[s][arm][metric] for s in SEEDS]))
                   for metric in ("brier", "log_loss")} for arm in ("A", "B")}
    return {"per_split": per_split, "official_means": means,
            "constant_half_reference": {"brier": 0.25, "log_loss": math.log(2)}}


def transfer(summary):
    out = {}
    for label in TRANSFER:
        split = summary["per_split"][label]
        out[label] = {"n_test": split["n_test"], "n_outer_train": split["n_outer_train"],
                      "best_outer_model": split["best_outer_model"],
                      "sample_avg": {m: split["metrics"][m]["sample_avg"] for m in METHODS},
                      "paired": {pair: {"diff": v["sample_diff"], "ci95": v["sample_ci95"]}
                                 for pair, v in split["paired"].items()}}
    return out


def timing(features, train, run_info, arc_run, release):
    stages = arc_run["stages"]
    order = ["fit", "signals", "score"]
    runs = {
        "extract.py": (features["started_utc"], features["finished_utc"]),
        "train.py": (train["started_utc"], train["finished_utc"]),
        **{f"compare_e05_arc.py {s}": (stages[s]["started_utc"], stages[s]["finished_utc"]) for s in order},
        "evaluate.py": (run_info["started_utc"], run_info["finished_utc"]),
        "release_check.py": (release["started_utc"], release["finished_utc"]),
    }
    n = release["reference"]["queries"]
    modes = {m: {"seconds": release["timings_seconds"][f"mode_{m}"],
                 "ms_per_prompt": 1000 * release["timings_seconds"][f"mode_{m}"] / n} for m in ("d", "b", "e", "c")}
    return {
        "runs": {name: {"started_utc": a, "finished_utc": b, "seconds": seconds_between(a, b),
                        "started_utc_plus_3": local(a), "finished_utc_plus_3": local(b)}
                 for name, (a, b) in runs.items()},
        "compare_e05_arc_total_seconds": seconds_between(stages["fit"]["started_utc"], stages["score"]["finished_utc"]),
        "extract_forward_seconds": features["forward_seconds"],
        "train_elapsed_seconds": train["elapsed_seconds"],
        "gpu_peak_bytes": {"extract.py": features["cuda_peak_allocated_bytes"],
                           "release_check.py": release["cuda_peak_allocated_bytes"]},
        "gpu_peak_gb": {"extract.py": features["cuda_peak_allocated_bytes"] / 1e9,
                        "release_check.py": release["cuda_peak_allocated_bytes"] / 1e9},
        "gpu_peak_gib": {"extract.py": features["cuda_peak_allocated_bytes"] / 2**30,
                         "release_check.py": release["cuda_peak_allocated_bytes"] / 2**30},
        "release_modes": modes,
        "release_load_seconds": {k: release["timings_seconds"][k] for k in ("load_router_cuda", "load_router_cpu")},
        "release_mode_a_batches": release["modes"]["a"]["batches_run"],
    }


def checkpoints(train, release):
    files = sorted(CHECKPOINTS.glob("*.pt"))
    expected = {f"{label}_{arm}.pt": value["checkpoint_sha256"]
                for label, record in train["per_split"].items() for arm, value in record["arms"].items()}
    require(sorted(p.name for p in files) == sorted(expected), "Checkpoint files differ from training_info.json")
    hashes = {p.name: digest(p) for p in files}
    require(all(hashes[name] == expected[name] for name in expected),
            "A versioned checkpoint differs from training_info.json")
    require(hashes["arcc_B.pt"] == release["training_checkpoint_sha256"], "Released checkpoint hash differs")
    sizes = {p.name: p.stat().st_size for p in files}
    return {"count": len(files), "total_bytes": sum(sizes.values()), "sizes": sizes,
            "all_match_training_info": True, "arcc_B_matches_release_check": True}


def release_summary(release):
    pairs = {}
    for name in ("b-a", "c-a", "d-a", "e-a", "a_repeat-a"):
        p = release["pairs"][name]
        pairs[name] = {"raw_changed": p["queries"] - p["raw_choices_matched"],
                       "gated_changed": p["queries"] - p["gated_choices_matched"],
                       "max_abs_delta": p["max_abs_delta"], "mean_abs_delta": p["mean_abs_delta"]}
    modes = release["modes"]
    accuracies = [modes[m][k] for m in ("a", "d", "b", "e", "c") for k in ("raw_accuracy", "gated_accuracy")]
    return {"queries": release["reference"]["queries"], "pairs": pairs,
            "accuracy_range": [min(accuracies), max(accuracies)],
            "reference": {k: release["reference"][k] for k in ("raw_accuracy", "gated_accuracy",
                                                                "fallback_triggered", "best_single_accuracy")}}


# ---------------------------------------------------------------- report

def report(r):
    out = ["# E06 ek hesapları (`posthoc_analysis.py`)",
           "Bu dosya `posthoc_analysis.py` ile kayıtlı E06 dosyalarından üretilir. Yeni model çalıştırması yoktur. "
           "Bölümler README'deki sırayı izler. Ham değerler `posthoc_summary.json` içindedir. SS, beş resmî bölme "
           "arasındaki standart sapmadır (ddof = 0, E05 ile aynı). GA > 0 / GA < 0 sütunları eşleştirilmiş %95 "
           "bootstrap aralığının sıfırı dışarıda bıraktığı bölmeleri listeler."]

    m = r["official_means"]
    out.append("## 1. Beş resmî bölmenin ortalaması ve SS")
    out.append(markdown_table(["Yöntem", "Sample-Avg ± SS", "Dataset-Avg ± SS"],
                              [[LABELS[k], f"{pct(v['sample_mean'])} ± {num(100 * v['sample_sd'], 2)}",
                                f"{pct(v['dataset_mean'])} ± {num(100 * v['dataset_sd'], 2)}"] for k, v in m.items()]))
    for metric, title in (("sample_by_seed", "Sample-Avg"), ("dataset_by_seed", "Dataset-Avg")):
        out.append(f"### Bölme bazında {title} (%)")
        out.append(markdown_table(["Tohum", *[LABELS[k] for k in METHODS]],
                                  [[s, *[num(100 * m[k][metric][s], 2) for k in METHODS]] for s in SEEDS]))

    p = r["paired_means"]
    out.append("## 2. Birincil kıyas B − A, bölme bazında (Sample-Avg ve Dataset-Avg)")
    rows = [[s, pts(v["sample_diff"]), ci(v["sample_ci95"]), pts(v["dataset_diff"]), ci(v["dataset_ci95"])]
            for s, v in p["B_raw-A_raw"]["by_seed"].items()]
    rows.append(["Ortalama", pts(p["B_raw-A_raw"]["sample_diff_mean"]), "", pts(p["B_raw-A_raw"]["dataset_diff_mean"]), ""])
    out.append(markdown_table(["Tohum", "Δ Sample-Avg (puan)", "%95 GA", "Δ Dataset-Avg (puan)", "%95 GA"], rows))

    out.append("## 3. Eşleştirilmiş farklar (beş bölmenin ortalaması)")
    rows = []
    for pair, v in p.items():
        if pair.endswith("best_fit"):
            continue
        a, b = pair.split("-")
        rows.append([f"{LABELS[a]} − {LABELS[b]}", pts(v["sample_diff_mean"]), seeds_text(v["sample_ci_above_zero"]),
                     seeds_text(v["sample_ci_below_zero"]), pts(v["dataset_diff_mean"]),
                     seeds_text(v["dataset_ci_above_zero"]), seeds_text(v["dataset_ci_below_zero"])])
    out.append(markdown_table(["Kıyas", "Δ Sample-Avg", "GA > 0", "GA < 0", "Δ Dataset-Avg", "Dataset GA > 0",
                               "Dataset GA < 0"], rows))
    out.append("Best Single · %85 eğitim kısmı satırları, yedi bölmenin hepsinde aynı model (Qwen3-8B) seçildiği "
               "için Best Single · dış eğitim satırlarıyla aynıdır ve gösterilmez.")
    for pair in ("A_raw-e05_hybrid", "B_raw-e05_hybrid"):
        a, b = pair.split("-")
        out.append(f"### {LABELS[a]} − {LABELS[b]}, bölme bazında")
        out.append(markdown_table(["Tohum", "Δ Sample-Avg (puan)", "%95 GA", "Δ Dataset-Avg (puan)", "%95 GA"],
                                  [[s, pts(v["sample_diff"]), ci(v["sample_ci95"]), pts(v["dataset_diff"]),
                                    ci(v["dataset_ci95"])] for s, v in p[pair]["by_seed"].items()]))

    t = r["training"]
    out.append("## 4. Eğitim: bölme boyutları, seçilen epoch ve eşik")
    out.append(markdown_table(
        ["Bölme", "Dış eğitim", "%85 eğitim", "%15 doğrulama", "Test", "Geri dönüş modeli", "A epoch", "A doğr. BCE",
         "A eşik", "B epoch", "B doğr. BCE", "B eşik"],
        [[SPLIT_LABELS.get(label, label), num(v["outer_train"]), num(v["fit"]), num(v["validation"]), num(v["test"]),
          v["fit_best_model"], v["arms"]["A"]["best_epoch"], num(v["arms"]["A"]["min_val_bce"], 4),
          threshold_text(v["arms"]["A"]["threshold"]), v["arms"]["B"]["best_epoch"],
          num(v["arms"]["B"]["min_val_bce"], 4), threshold_text(v["arms"]["B"]["threshold"])]
         for label, v in t["splits"].items()]))
    grid = t["threshold_grid"]
    out.append("### Doğrulamada eşik başına doğru yönlendirilen sorgu")
    out.append(f"Eşik sırası: {'; '.join(threshold_text(x) for x in grid)}. Eşitlikte ilk (daha yüksek) eşik seçilir.")
    out.append(markdown_table(["Bölme", "Kol", "Doğrulama", *[threshold_text(x) for x in grid]],
                              [[SPLIT_LABELS.get(label, label), arm, num(v["validation"]),
                                *[num(x) for x in v["arms"][arm]["val_successes_by_threshold"]]]
                               for label, v in t["splits"].items() for arm in ("A", "B")]))
    tp = t["trainable_parameters"]
    out.append(f"Eğitilen parametre: A {num(tp['A'])}, B {num(tp['B'])} (LoRA matrisleri {num(tp['lora_only'])}). "
               f"Resmî bölmelerde boyut aralıkları: dış eğitim {num(t['official_ranges']['outer_train'][0])}–"
               f"{num(t['official_ranges']['outer_train'][1])}, %85 eğitim {num(t['official_ranges']['fit'][0])}–"
               f"{num(t['official_ranges']['fit'][1])}, doğrulama {num(t['official_ranges']['validation'][0])}–"
               f"{num(t['official_ranges']['validation'][1])}, test {num(t['official_ranges']['test'][0])}–"
               f"{num(t['official_ranges']['test'][1])}.")

    g = r["gating"]["official_totals"]
    out.append("## 5. Eşiğin etkisi, beş resmî bölmenin toplamı")
    out.append(markdown_table(["Kol", "Sorgu", "Eşik tetiklendi", "Model değişti", "Düzeltti", "Bozdu", "Net"],
                              [[arm, num(v["n"]), num(v["triggered"]), num(v["changed_model"]), num(v["gained"]),
                                num(v["lost"]), f"{v['gained'] - v['lost']:+d}".replace("-", "−")]
                               for arm, v in g.items()]))

    c = r["calibration"]
    out.append("## 6. Olasılık kalitesi (20 adayın başarı tahmini üzerinde ortalama)")
    rows = [[SPLIT_LABELS.get(s, s), num(v["A"]["brier"], 4), num(v["B"]["brier"], 4), num(v["A"]["log_loss"], 4),
             num(v["B"]["log_loss"], 4)] for s, v in c["per_split"].items()]
    rows.append(["Beş resmî bölmenin ortalaması", num(c["official_means"]["A"]["brier"], 4),
                 num(c["official_means"]["B"]["brier"], 4), num(c["official_means"]["A"]["log_loss"], 4),
                 num(c["official_means"]["B"]["log_loss"], 4)])
    rows.append(["Sabit 0,5 tahmini (matematiksel referans)", "0,2500", "0,2500",
                 num(c["constant_half_reference"]["log_loss"], 4), num(c["constant_half_reference"]["log_loss"], 4)])
    out.append(markdown_table(["Bölme", "Brier A", "Brier B", "Log kaybı A", "Log kaybı B"], rows))

    out.append("## 7. Aktarım: eşleştirilmiş farklar ve %95 GA (Sample-Avg)")
    for label, v in r["transfer"].items():
        out.append(f"### {SPLIT_LABELS[label]} ({num(v['n_test'])} test, {num(v['n_outer_train'])} dış eğitim sorgusu)")
        out.append(markdown_table(["Kıyas", "Δ (puan)", "%95 GA"],
                                  [[" − ".join(LABELS[x] for x in pair.split("-")), pts(d["diff"]), ci(d["ci95"])]
                                   for pair, d in v["paired"].items() if not pair.endswith("best_fit")]))

    tm = r["timing"]
    out.append("## 8. Süreler ve bellek")
    out.append(markdown_table(["Betik", "Başlangıç (UTC+3)", "Bitiş (UTC+3)", "Süre (sn)"],
                              [[name, v["started_utc_plus_3"], v["finished_utc_plus_3"], num(v["seconds"], 1)]
                               for name, v in tm["runs"].items()]))
    bullets = [f"- `compare_e05_arc.py`, ilk aşamanın başlangıcından son aşamanın bitişine: "
               f"{num(tm['compare_e05_arc_total_seconds'], 1)} sn.",
               f"- `extract.py` kodlayıcı ileri geçişleri: {num(tm['extract_forward_seconds'], 1)} sn. "
               f"`train.py` kayıtlı toplam süre: {num(tm['train_elapsed_seconds'], 2)} sn; 14 kolun eğitim süreleri "
               f"toplamı {num(t['arm_seconds_total'], 1)} sn."]
    for name in ("extract.py", "release_check.py"):
        bullets.append(f"- En yüksek GPU belleği, `{name}`: {num(tm['gpu_peak_bytes'][name])} bayt = "
                       f"{num(tm['gpu_peak_gb'][name], 2)} GB = {num(tm['gpu_peak_gib'][name], 2)} GiB.")
    out.append("\n".join(bullets))
    out.append(markdown_table(["release_check modu", "Süre (sn)", "Prompt başına (ms)"],
                              [[mode, num(v["seconds"], 2), num(v["ms_per_prompt"], 1)]
                               for mode, v in tm["release_modes"].items()]))
    out.append(f"Yönlendiricinin yüklenmesi (release_check süreci içinde): CUDA "
               f"{num(tm['release_load_seconds']['load_router_cuda'], 2)} sn, CPU "
               f"{num(tm['release_load_seconds']['load_router_cpu'], 2)} sn. Mod a {tm['release_mode_a_batches']} "
               f"batch çalıştırdı; bu batch'ler ARC dışı girdiler de içerdiği için prompt başına süre verilmez.")

    k = r["checkpoints"]
    out.append("## 9. Checkpoint'ler ve yayın kontrolü")
    out.append(f"- `artifacts/checkpoints/`: {k['count']} dosya, toplam {num(k['total_bytes'])} bayt "
               f"({num(k['total_bytes'] / 1e6, 2)} MB). Her dosyanın SHA-256 özeti `training_info.json` ile, "
               f"`arcc_B.pt` özeti `release_check.json` ile aynıdır.")
    rs = r["release"]
    out.append(markdown_table(["Kıyas (referans: mod a)", "Ham seçimi değişen", "Eşikli seçimi değişen",
                               r"maks. \|Δp\|", r"ort. \|Δp\|"],
                              [[name, v["raw_changed"], v["gated_changed"], small(v["max_abs_delta"]),
                                small(v["mean_abs_delta"])] for name, v in rs["pairs"].items()]))
    out.append(f"Bütün modlarda yönlendirilmiş ARC doğruluğu (ham ve eşikli): {pct(rs['accuracy_range'][0])}–"
               f"{pct(rs['accuracy_range'][1])} ({num(rs['queries'])} sorgu).")

    out.append("## Girdi dosyaları (SHA-256)")
    out.append(markdown_table(["Dosya", "SHA-256"], [[name, f"`{h}`"] for name, h in r["inputs"].items()]))
    return "\n\n".join(out) + "\n"


def main():
    require_utf8_mode("posthoc_analysis.py")
    clock = perf_counter()
    status = git_text("status", "--porcelain", "--untracked-files=all")
    lines = [] if not status else status.splitlines()
    print(f"Started {datetime.now(timezone.utc).isoformat()} · git HEAD {git_text('rev-parse', 'HEAD')} · "
          f"tracked changes {[line for line in lines if not line.startswith('??')]} · "
          f"untracked {[line[3:] for line in lines if line.startswith('??')]}", flush=True)
    files = [SUMMARY, TRAINING, FEATURES, RUN_INFO, ARC_RUN_INFO, ARC_FIT, RELEASE]
    inputs = {path.relative_to(HERE).as_posix(): digest(path) for path in files}
    summary, train, features = read_json(SUMMARY), read_json(TRAINING), read_json(FEATURES)
    run_info, arc_run, arc_fit, release = read_json(RUN_INFO), read_json(ARC_RUN_INFO), read_json(ARC_FIT), read_json(RELEASE)
    require(run_info["inputs_sha256"]["training_info.json"] == inputs["results/training_info.json"],
            "training_info.json differs from the file evaluate.py read")
    result = {
        "script": "posthoc_analysis.py",
        "units": "accuracies are fractions (0-1); differences are fraction differences (x100 = points)",
        "official_means": official_means(summary),
        "paired_means": paired_means(summary),
        "training": training(train),
        "gating": gating(summary),
        "calibration": calibration(summary),
        "transfer": transfer(summary),
        "arc_e05_hybrid_fit": {k: arc_fit[k] for k in ("checkpoint", "fit_queries", "arc_queries", "selected",
                                                        "candidate_weights", "inner_cv", "shrinkage")},
        "timing": timing(features, train, run_info, arc_run, release),
        "checkpoints": checkpoints(train, release),
        "release": release_summary(release),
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
