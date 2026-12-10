"""Re-run the paired bootstrap of every stored contrast and compare with the stored intervals.

For E06, E07, E07-B and E08 every ``per_split.<split>.paired.<a>-<b>`` entry of the stored summary is recomputed from
the per-query score tables with ``mirepro.bootstrap.paired_ci`` (2,000 resamples, seed 0); for E05 the preregistered
comparisons are recomputed with E05's own resamplers (``bootstrap_indices`` for Sample-Avg and the within-dataset
index resampler for Dataset-Avg). Results are written to ``results/contrasts/``.
"""

from __future__ import annotations

import csv
from functools import lru_cache

import numpy as np

from . import records as R
from .bootstrap import BOOTSTRAP_SAMPLES, BOOTSTRAP_SEED, bootstrap_indices, direction, paired_ci
from .metrics import robust


@lru_cache(maxsize=None)
def _e06_comparison():
    return R.read_csv(R.E06 / "artifacts/comparison_scores.csv.gz")


# summary name -> (table loader, member -> column)
SPEC = {
    "e06": (_e06_comparison, lambda m: m),
    "e07": (R.e07_comparison, lambda m: m),
    "e07b": (R.e07b_routes, lambda m: f"{m}_score"),
    "e08": (R.e08_routes, lambda m: f"{m}_score"),
}
E07_CONTRASTS = {"C1": ("D423", "F423"), "C2": ("Ffull", "F423"), "C3": ("Dfull", "D423"), "C4": ("Dfull", "E06_B"),
                 "C5": ("Dfull", "F423")}
TOLERANCE = {"e06": 1e-12, "e07": 1e-12, "e07b": 1e-12, "e08": 1e-6}


def members(summary: str, pair: str) -> tuple[str, str]:
    if summary == "e07" and pair[:2] in E07_CONTRASTS and pair[2] == "_":
        a, b = E07_CONTRASTS[pair[:2]]
        v = pair[3:]
        return f"{a}_{v}", f"{b}_{v}"
    a, b = pair.split("-", 1)
    return a, b


def rerun_summary(summary: str) -> list[dict]:
    loader, colfn = SPEC[summary]
    table = loader()
    stored = R.summary(summary)["per_split"]
    rows = []
    for split, rec in stored.items():
        pairs = rec.get("paired", {})
        if not pairs:
            continue
        sub = R.split_frame(table, split)
        datasets = sub["dataset_id"].to_numpy()
        # Pairs without missing values are resampled jointly (one set of multinomial counts per split, exactly as the
        # original code does); pairs with missing rows (runs not performed on transfer sets) one by one.
        batch, single = {}, []
        for pair in pairs:
            a, b = members(summary, pair)
            ca, cb = colfn(a), colfn(b)
            if ca not in sub.columns or cb not in sub.columns:
                rows.append({"summary": summary, "split": split, "pair": pair, "status": "not-recomputable",
                             "note": f"columns {ca}/{cb} not in the published per-query table"})
                continue
            va, vb = sub[ca].to_numpy(float), sub[cb].to_numpy(float)
            mask = ~(np.isnan(va) | np.isnan(vb))
            if mask.all():
                batch[pair] = (a, b, va, vb, mask)
            else:
                single.append((pair, a, b, va, vb, mask))
        results = {}
        if batch:
            values = {f"{p}|a": v[2] for p, v in batch.items()} | {f"{p}|b": v[3] for p, v in batch.items()}
            got = paired_ci(values, datasets, {p: (f"{p}|a", f"{p}|b") for p in batch})
            for p, (a, b, va, vb, mask) in batch.items():
                results[p] = (a, b, int(mask.sum()), got[p])
        for pair, a, b, va, vb, mask in single:
            if not mask.any():
                rows.append({"summary": summary, "split": split, "pair": pair, "status": "not-recomputable",
                             "note": "no records with both routes"})
                continue
            got = paired_ci({"a": va[mask], "b": vb[mask]}, datasets[mask], {"x": ("a", "b")})["x"]
            results[pair] = (a, b, int(mask.sum()), got)
        for pair, (a, b, n, got) in results.items():
            ref = pairs[pair]
            diffs = [abs(got["sample_diff"] - ref["sample_diff"]), abs(got["dataset_diff"] - ref["dataset_diff"]),
                     *np.abs(np.subtract(got["sample_ci95"], ref["sample_ci95"])),
                     *np.abs(np.subtract(got["dataset_ci95"], ref["dataset_ci95"]))]
            worst = float(max(diffs))
            rows.append({"summary": summary, "split": split, "pair": pair, "a": a, "b": b, "n": n,
                         "sample_diff": got["sample_diff"], "sample_lo": got["sample_ci95"][0],
                         "sample_hi": got["sample_ci95"][1], "dataset_diff": got["dataset_diff"],
                         "dataset_lo": got["dataset_ci95"][0], "dataset_hi": got["dataset_ci95"][1],
                         "stored_sample_lo": ref["sample_ci95"][0], "stored_sample_hi": ref["sample_ci95"][1],
                         "stored_dataset_lo": ref["dataset_ci95"][0], "stored_dataset_hi": ref["dataset_ci95"][1],
                         "max_abs_diff_vs_stored": worst,
                         "status": "match" if worst <= TOLERANCE[summary] else "MISMATCH"})
    return rows


# --- E05 (its own resamplers) ---------------------------------------------------------------------------------------

def _e05_dataset_interval(diff, datasets):
    """Port of thesis/experiments/05_difficulty_routing/evaluate.py::paired_dataset_interval."""
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = np.zeros(BOOTSTRAP_SAMPLES)
    names = np.unique(datasets)
    for name in names:
        group = diff[datasets == name]
        idx = rng.integers(len(group), size=(BOOTSTRAP_SAMPLES, len(group)))
        draws += group[idx].mean(axis=1) / len(names)
    return np.percentile(draws, [2.5, 97.5]).tolist()


@lru_cache(maxsize=None)
def _e05_references(seed: str) -> dict:
    """E05 reference arms in the order of E05's test rows: Best Single (hybrid_scores) and the two kNN views."""
    routes = R.read_csv(R.E05 / "artifacts/test_routes.csv.gz")
    keys = routes[(routes["seed"].astype(str) == seed) & (routes["option_order"] == 0)][R.KEY]
    knn = R.read_csv(R.E05 / "artifacts/knn_scores.csv")
    knn = knn[knn["seed"].astype(str) == seed]
    hyb = R.read_csv(R.E05 / "artifacts/hybrid_scores.csv.gz")
    hyb = hyb[hyb["seed"].astype(str) == seed]
    m = keys.merge(knn[[*R.KEY, "prefix_score", "head_tail_score"]], on=R.KEY, how="left", validate="one_to_one")
    m = m.merge(hyb[[*R.KEY, "best_single"]], on=R.KEY, how="left", validate="one_to_one")
    return {"knn_prefix": m["prefix_score"].to_numpy(float), "knn_headtail": m["head_tail_score"].to_numpy(float),
            "best_single": m["best_single"].to_numpy(float)}


def rerun_e05() -> list[dict]:
    from .paper_values import e05_means
    stored = R.summary("e05")["per_seed"]
    rows = []
    for seed in R.OFFICIAL:
        means, _, datasets = e05_means()[seed]
        means = {**means, **_e05_references(seed)}
        for name, ref in stored[seed]["comparisons"].items():
            a, b = name.split("-", 1)
            if a not in means or b not in means:
                rows.append({"summary": "e05", "split": seed, "pair": name, "status": "not-recomputable",
                             "note": "arm not in the published E05 per-query tables"})
                continue
            diff = means[a] - means[b]
            s = bootstrap_indices(means[a], means[b])
            dmean = float(np.mean([diff[datasets == d].mean() for d in np.unique(datasets)]))
            dci = _e05_dataset_interval(diff, datasets)
            worst = float(max(abs(s["mean"] - ref["sample"]["mean"]), abs(dmean - ref["dataset"]["mean"]),
                              *np.abs(np.subtract(s["ci95"], ref["sample"]["ci95"])),
                              *np.abs(np.subtract(dci, ref["dataset"]["ci95"]))))
            rows.append({"summary": "e05", "split": seed, "pair": name, "a": a, "b": b, "n": int(len(diff)),
                         "sample_diff": s["mean"], "sample_lo": s["ci95"][0], "sample_hi": s["ci95"][1],
                         "dataset_diff": dmean, "dataset_lo": dci[0], "dataset_hi": dci[1],
                         "stored_sample_lo": ref["sample"]["ci95"][0], "stored_sample_hi": ref["sample"]["ci95"][1],
                         "stored_dataset_lo": ref["dataset"]["ci95"][0], "stored_dataset_hi": ref["dataset"]["ci95"][1],
                         "max_abs_diff_vs_stored": worst, "status": "match" if worst <= 1e-12 else "MISMATCH"})
    return rows


def preregistered_summary(rows: list[dict]) -> list[dict]:
    """Five-split mean differences and the 3-of-5 rule for the contrasts reported in the paper."""
    wanted = [("E05 D-A", "e05", "D-A"), ("E06 B-A", "e06", "B_raw-A_raw"), ("C1", "e07", "C1_raw"),
              ("C2", "e07", "C2_raw"), ("C3", "e07", "C3_raw"), ("C4", "e07", "C4_raw"), ("C5", "e07", "C5_raw"),
              ("E07-B - E07-A", "e07b", "B_raw-A_raw"), ("S1 E07-A - E06-B", "e07b", "A_raw-E06_B_raw"),
              ("S2 E07-A - TF-IDF kNN", "e07", "D423_raw-knn_prefix"), ("S3 E07-A - Best Single", "e07", "D423_raw-best_outer"),
              ("E07-A - Avengers (fair)", "e08", "E07A-fair_avengers"), ("E07-A - EmbedLLM (fair)", "e08", "E07A-fair_embedllm"),
              ("E07-A - GraphRouter (fair)", "e08", "E07A-fair_graphrouter"), ("E07-A - gte-kNN", "e08", "E07A-ctrl_gte_knn"),
              ("E07-A - gte + head", "e08", "E07A-ctrl_gte_head"),
              ("GraphRouter replication peak - fair", "e08", "rep_graphrouter:peak-fair_graphrouter"),
              ("Avengers replication - fair", "e08", "rep_avengers:routed-fair_avengers"),
              ("EmbedLLM replication peak - fair", "e08", "rep_embedllm_d1024:peak-fair_embedllm")]
    out = []
    for label, summ, pair in wanted:
        per = {r["split"]: r for r in rows if r["summary"] == summ and r["pair"] == pair and r["split"] in R.OFFICIAL}
        if len(per) != 5:
            continue
        row = {"contrast": label, "source_summary": summ, "pair": pair}
        for metric in ("sample", "dataset"):
            pos = [s for s in R.OFFICIAL if direction((per[s][f"{metric}_lo"], per[s][f"{metric}_hi"])) == "pos"]
            neg = [s for s in R.OFFICIAL if direction((per[s][f"{metric}_lo"], per[s][f"{metric}_hi"])) == "neg"]
            row[f"{metric}_mean_pp"] = 100 * float(np.mean([per[s][f"{metric}_diff"] for s in R.OFFICIAL]))
            row[f"{metric}_ci_above_zero"] = len(pos)
            row[f"{metric}_ci_below_zero"] = len(neg)
            row[f"{metric}_robust"] = robust(len(pos), len(neg))
            for s in R.OFFICIAL:
                row[f"{metric}_split{s}_lo_pp"] = 100 * per[s][f"{metric}_lo"]
                row[f"{metric}_split{s}_hi_pp"] = 100 * per[s][f"{metric}_hi"]
        out.append(row)
    return out


def run(write: bool = True) -> dict:
    rows = rerun_e05()
    for s in ("e06", "e07", "e07b", "e08"):
        rows += rerun_summary(s)
    pre = preregistered_summary(rows)
    if write:
        d = R.ROOT / "results/contrasts"
        d.mkdir(parents=True, exist_ok=True)
        cols = ["summary", "split", "pair", "a", "b", "n", "sample_diff", "sample_lo", "sample_hi", "dataset_diff",
                "dataset_lo", "dataset_hi", "stored_sample_lo", "stored_sample_hi", "stored_dataset_lo",
                "stored_dataset_hi", "max_abs_diff_vs_stored", "status", "note"]
        with open(d / "all_stored_intervals_rerun.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=cols, lineterminator="\n", extrasaction="ignore")
            w.writeheader()
            for r in rows:
                out = {k: (f"{v:.12g}" if isinstance(v, float) else v) for k, v in r.items()}
                if "max_abs_diff_vs_stored" in r:
                    # residuals below 1e-15 depend on the numpy build (summation order); write them as "<1e-15"
                    # so that the committed file is identical on every platform
                    resid = r["max_abs_diff_vs_stored"]
                    out["max_abs_diff_vs_stored"] = "<1e-15" if resid < 1e-15 else f"{resid:.2g}"
                w.writerow(out)
        with open(d / "preregistered_contrasts.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(pre[0]), lineterminator="\n")
            w.writeheader()
            for r in pre:
                w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})
    counts = {}
    for r in rows:
        key = (r["summary"], r["status"])
        counts[key] = counts.get(key, 0) + 1
    worst = {s: max((r["max_abs_diff_vs_stored"] for r in rows if r["summary"] == s and "max_abs_diff_vs_stored" in r),
                    default=None) for s in ("e05", "e06", "e07", "e07b", "e08")}
    return {"counts": {f"{k[0]}:{k[1]}": v for k, v in sorted(counts.items())}, "max_abs_diff": worst,
            "preregistered": pre, "rows": rows}
