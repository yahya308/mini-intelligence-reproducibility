"""Make the V2 vector figures directly from the analysis CSVs."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import numpy as np
import pandas as pd

NAVY = "#215776"
INK = "#24272a"
GREY = "#686c71"
PALE = "#9aa6b2"
plt.rcParams.update({
    "pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "DejaVu Sans", "font.size": 8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .7,
    "xtick.major.width": .7, "ytick.major.width": .7, "legend.fontsize": 7,
})


def save(fig, output):
    fig.savefig(output, bbox_inches="tight", pad_inches=.06,
                metadata={"Creator": "V2 CPU analysis", "CreationDate": None, "ModDate": None})
    plt.close(fig)


def transfer(results, output):
    data = pd.read_csv(results / "livecodebench_protocols.csv").set_index(["protocol", "method"])
    fallback = pd.read_csv(results / "recorded_fallback.csv").set_index("split_id").loc["livecodebench"]
    fig, axes = plt.subplots(1, 2, figsize=(5.2, 2.35), gridspec_kw={"width_ratios": [0.88, 1.18]})
    fig.subplots_adjust(left=.14, right=.99, bottom=.22, top=.88, wspace=.61)
    order = ["Best Single", "Dfull + fallback", "gte + success head", "E07-A", "gte-kNN", "Avengers"]
    for ax, protocol, methods, label in (
        (axes[0], "Official test splits", ["Best Single", "E07-A"], "(a) Official test splits"),
        (axes[1], "Held-out transfer", order, "(b) Held-out transfer"),
    ):
        y = [order.index(method) for method in methods] if ax is axes[1] else [0, 1]
        values = [data.at[(protocol, method), "accuracy_pct"] for method in methods]
        colors = [NAVY if m == "E07-A" else GREY if m == "Best Single" else PALE for m in methods]
        bars = ax.barh(y, values, height=.62, color=colors, edgecolor=GREY, linewidth=.35)
        for bar, method, value in zip(bars, methods, values, strict=True):
            if method == "Best Single":
                bar.set_hatch("////")
                bar.set_edgecolor("#eeeeee")
            ax.text(value + 1.4, bar.get_y() + bar.get_height() / 2, f"{value:.2f}",
                    va="center", ha="left", color=INK, fontsize=7)
        ax.set(yticks=y, yticklabels=methods, xlim=(0, 83), ylim=(5.55, -.55))
        ax.set_title(label, loc="left", fontsize=8.5, fontweight="bold", pad=7)
        ax.xaxis.set_major_locator(MultipleLocator(20))
        ax.grid(axis="x", alpha=.23)
        ax.set_axisbelow(True)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0, pad=4)
    fig.text(.56, .10, "LiveCodeBench accuracy (%)", ha="center", fontsize=8)
    assert fallback.dominant_raw_pct == 100 and fallback.activated_n == 0
    fig.text(.55, .00, f"E07-A routed all {int(fallback.n_test):,} held-out queries to {fallback.dominant_raw_model} "
             "(0 fallback activations)", ha="center", color=INK, fontsize=7)
    save(fig, output)


def reliability(results, output):
    bins = pd.read_csv(results / "calibration_bins.csv")
    fig, axes = plt.subplots(1, 3, figsize=(6.95, 2.60), sharex=True, sharey=True)
    fig.subplots_adjust(left=.09, right=.99, bottom=.24, top=.87, wspace=.14)
    for ax, run, title in zip(axes, ("official_pooled", "livecodebench", "arcc"),
                              ("Official test splits", "Held-out LiveCodeBench", "Held-out ARC-Challenge"),
                              strict=True):
        ax.plot([0, 1], [0, 1], ":", color=GREY, linewidth=.8, label="Perfect calibration")
        for view, label, color, marker, fill in (
            ("all_candidates", "All candidates", GREY, "s", "white"),
            ("selected_argmax", "Selected candidate", NAVY, "o", NAVY),
        ):
            points = bins[(bins.run == run) & (bins.view == view) & (bins["count"] > 0)]
            ax.plot(points.mean_predicted, points.observed, color=color, linewidth=.65, alpha=.75)
            ax.scatter(points.mean_predicted, points.observed, s=12 + 88 * np.sqrt(points["count"] / points["count"].sum()),
                       marker=marker, color=color, edgecolors=color, facecolors=fill, linewidths=.7, zorder=3, label=label)
        ax.set(xlim=(-.025, 1.025), ylim=(-.025, 1.025), aspect="equal", title=title,
               xticks=[0, .25, .5, .75, 1], yticks=[0, .25, .5, .75, 1],
               xticklabels=["0", ".25", ".50", ".75", "1"])
        ax.grid(alpha=.19)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Observed success frequency")
    fig.text(.54, .13, "Mean predicted probability within bin", ha="center")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=3, loc="lower center", bbox_to_anchor=(.54, -.02), frameon=False,
               scatterpoints=1, markerscale=.68, handletextpad=.55)
    save(fig, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    transfer(args.results, args.out / "Fig4.pdf")
    reliability(args.results, args.out / "reliability.pdf")


if __name__ == "__main__":
    main()
