"""Regenerate the manuscript's result figures from the recorded outputs (matplotlib, CPU).

* fig_information_ladder   accuracy across the staged experiment (manuscript: "Accuracy across the five splits")
* fig_per_dataset_gain     five-split mean accuracy difference from Qwen3-8B by dataset, E07-A vs Dataset Oracle
* fig_livecodebench_transfer  held-out LiveCodeBench accuracy (Online Resource 2, panel b)
* fig_e08_paired_intervals per-split paired 95% intervals of E07-A minus each matched router (Dataset-Avg)

Each figure is written as vector PDF (fonts embedded as TrueType) and PNG, together with the CSV of plotted values.
Styling follows the manuscript figures; data, not pixels, are what the tests compare.
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402
from matplotlib.ticker import MultipleLocator  # noqa: E402

from . import data as D  # noqa: E402
from . import records as R  # noqa: E402
from . import tables as T  # noqa: E402

NAVY, INK, GREY = "#215776", "#24272a", "#686c71"
STYLE = {"pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "DejaVu Sans", "font.size": 8,
         "axes.spines.top": False, "axes.spines.right": False, "axes.labelsize": 8, "legend.fontsize": 7,
         "axes.linewidth": .7, "xtick.major.width": .7, "ytick.major.width": .7, "svg.hashsalt": "mirepro"}


def _save(fig, outdir: Path, name: str, rows: list[dict]):
    outdir.mkdir(parents=True, exist_ok=True)
    fig.savefig(outdir / f"{name}.pdf", bbox_inches="tight", pad_inches=.06,
                metadata={"Creator": "mirepro", "CreationDate": None, "ModDate": None, "Producer": None})
    fig.savefig(outdir / f"{name}.png", bbox_inches="tight", pad_inches=.06, dpi=200,
                metadata={"Software": None})
    plt.close(fig)
    with open(outdir / f"{name}_data.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    return [outdir / f"{name}.{e}" for e in ("pdf", "png")] + [outdir / f"{name}_data.csv"]


def information_ladder(outdir):
    rows = T.ladder()
    bs = D.official("best_outer")
    fig, ax = plt.subplots(figsize=(4.65, 2.48))
    for key, label, color, marker, style in [("sample", "Sample-Avg", NAVY, "o", "-"),
                                             ("dataset", "Dataset-Avg", INK, "D", "--")]:
        ax.errorbar([r["stage"] for r in rows], [float(r[f"{key}_avg"]) for r in rows],
                    yerr=[float(r[f"{key}_sd"]) for r in rows], color=color, marker=marker, markersize=3.4,
                    linestyle=style, linewidth=1.1, elinewidth=.9, capsize=2, label=label)
    ax.axhline(100 * bs["sample_avg_mean"], color=GREY, linewidth=.7, linestyle=":", label="Best Single, Sample-Avg")
    ax.axhline(100 * bs["dataset_avg_mean"], color=GREY, linewidth=.7, linestyle="-.", label="Best Single, Dataset-Avg")
    ax.set(ylim=(42, 76), ylabel="Accuracy (%)", xlabel="Router or experimental stage")
    ax.grid(axis="y", alpha=.23)
    ax.legend(loc="lower right", frameon=True, ncol=2, columnspacing=1.05, handlelength=2.0)
    return _save(fig, outdir, "fig_information_ladder", rows)


def _pp(x: float) -> str:
    v = round(100 * x, 2)
    return f"{0.0 if v == 0 else v:.2f}"  # no "-0.00"


def per_dataset_gain(outdir):
    a = D.official("D423_raw")["per_dataset"]
    b = D.official("best_outer")["per_dataset"]
    do = D.dataset_oracle_paper_definition()
    rows = [{"dataset_id": d, "dataset": R.DATASET_LABEL[d], "e07a_minus_qwen3_pp": _pp(a[d] - b[d]),
             "dataset_oracle_minus_qwen3_pp": _pp(do[d] - b[d])} for d in R.DATASETS]
    rows.sort(key=lambda r: -float(r["e07a_minus_qwen3_pp"]))
    fig, ax = plt.subplots(figsize=(4.55, 3.76))
    y = list(range(len(rows)))
    ax.axvline(0, color=GREY, linewidth=.7)
    ax.scatter([float(r["e07a_minus_qwen3_pp"]) for r in rows], [n - .13 for n in y], color=NAVY, marker="o", s=15,
               label="E07-A")
    ax.scatter([float(r["dataset_oracle_minus_qwen3_pp"]) for r in rows], [n + .13 for n in y], facecolors="none",
               edgecolors=INK, marker="D", s=17, linewidths=.85, label="Dataset Oracle")
    ax.set_yticks(y, [r["dataset"] for r in rows])
    ax.set(xlim=(-3.5, 23), ylim=(len(rows) - .5, -.6), xlabel="Accuracy difference from Qwen3-8B (percentage points)")
    ax.xaxis.set_major_locator(MultipleLocator(5))
    ax.grid(axis="x", alpha=.23)
    ax.legend(loc="lower right", frameon=True)
    return _save(fig, outdir, "fig_per_dataset_gain", rows)


def livecodebench_transfer(outdir):
    rows = [r for r in T.transfer() if r["livecodebench_pct"] not in ("", "not run")]
    rows = sorted(rows, key=lambda r: -float(r["livecodebench_pct"]))
    data = [{"router": r["router"], "livecodebench_pct": r["livecodebench_pct"]} for r in rows]
    fig, ax = plt.subplots(figsize=(4.55, 2.9))
    y = list(range(len(rows)))
    colors = [NAVY if r["router"].startswith("E07-A") else (GREY if r["router"].startswith("Best Single") else "#9aa6b2")
              for r in rows]
    ax.barh(y, [float(r["livecodebench_pct"]) for r in rows], color=colors, height=.62)
    ax.set_yticks(y, [r["router"] for r in rows])
    ax.invert_yaxis()
    ax.set(xlim=(0, 75), xlabel="Accuracy on held-out LiveCodeBench (%), n = 1,055")
    for i, r in enumerate(rows):
        ax.text(float(r["livecodebench_pct"]) + .8, i, r["livecodebench_pct"], va="center", fontsize=6.5)
    ax.grid(axis="x", alpha=.23)
    return _save(fig, outdir, "fig_livecodebench_transfer", data)


def e08_paired_intervals(outdir):
    names = [("fair_avengers", "Avengers"), ("fair_embedllm", "EmbedLLM"), ("fair_graphrouter", "GraphRouter"),
             ("ctrl_gte_knn", "gte-kNN"), ("ctrl_gte_head", "gte + head"), ("E08_best_outer", "Best Single")]
    rows = []
    for label, name in names:
        c = D.contrast("E08_E07A", label)
        for s in R.OFFICIAL:
            p = c["per_split"][s]
            rows.append({"contrast": f"E07-A - {name}", "split": s, "dataset_diff_pp": f"{100 * p['dataset_diff']:.3f}",
                         "lo_pp": f"{100 * p['dataset_ci95'][0]:.3f}", "hi_pp": f"{100 * p['dataset_ci95'][1]:.3f}"})
    fig, ax = plt.subplots(figsize=(4.65, 3.4))
    yticks, ylabels = [], []
    for i, (label, name) in enumerate(names):
        for j, s in enumerate(R.OFFICIAL):
            r = rows[i * 5 + j]
            yy = i * 6 + j
            lo, hi, m = float(r["lo_pp"]), float(r["hi_pp"]), float(r["dataset_diff_pp"])
            color = NAVY if lo > 0 else ("#a33" if hi < 0 else GREY)
            ax.plot([lo, hi], [yy, yy], color=color, linewidth=1.0)
            ax.plot([m], [yy], marker="o", markersize=2.6, color=color)
        yticks.append(i * 6 + 2)
        ylabels.append(f"E07-A − {name}")
    ax.axvline(0, color=INK, linewidth=.7)
    ax.set_yticks(yticks, ylabels)
    ax.invert_yaxis()
    ax.set(xlabel="Dataset-Avg difference (pp), 95% paired interval per split" + chr(10) + "(top to bottom: 42, 999, 2024, 2025, 3407)")
    ax.grid(axis="x", alpha=.23)
    return _save(fig, outdir, "fig_e08_paired_intervals", rows)


def write_all(outdir: Path | None = None) -> list[Path]:
    outdir = outdir or (R.ROOT / "figures")
    with plt.rc_context(STYLE):
        out = []
        for fn in (information_ladder, per_dataset_gain, livecodebench_transfer, e08_paired_intervals):
            out += fn(outdir)
    return out
