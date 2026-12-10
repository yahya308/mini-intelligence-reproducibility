"""Compare the manuscript's Online Resource 2 (ESM_2.zip, aggregate CSV files) with values recomputed here.

Online Resource 2 is distributed with the manuscript, not with this repository. Pass its path:

    python scripts/analysis/compare_online_resource_2.py --zip path/to/ESM_2.zip

Each numeric cell of the five CSV files is matched to the corresponding recomputed quantity and compared at the
precision printed in the file (absolute tolerance: half a unit of the last printed digit, or 1e-4 percentage points
for the full-precision columns). A negative zero ("-0.00") is reported as a formatting note, not as a difference.
"""

from __future__ import annotations

import argparse
import csv
import io
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from mirepro import data as D  # noqa: E402
from mirepro import records as R  # noqa: E402
from mirepro import statistics as S  # noqa: E402
from mirepro import tables as T  # noqa: E402


def tol_of(text: str) -> float:
    if "." not in text:
        return 0.5
    decimals = len(text.split(".")[1])
    return 0.5 * 10 ** (-decimals) + 1e-9 if decimals <= 4 else 1e-4


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zip", required=True, type=Path)
    args = ap.parse_args()
    z = zipfile.ZipFile(args.zip)
    read = lambda name: list(csv.DictReader(io.TextIOWrapper(z.open(name), encoding="utf-8-sig")))  # noqa: E731
    results, notes = [], []

    def cmp(label, printed, value):
        ok = abs(float(printed) - value) <= tol_of(printed)
        if printed.strip().startswith("-0.0") and float(printed) == 0:
            notes.append(f"{label}: printed '{printed}' (negative zero; value {value:+.6f})")
        results.append((label, printed, value, ok))

    # information_ladder.csv
    lad = {r["stage"]: r for r in T.ladder()}
    for r in read("information_ladder.csv"):
        for k in ("sample_avg", "sample_sd", "dataset_avg", "dataset_sd"):
            cmp(f"ladder {r['stage']} {k}", r[k], float(lad[r["stage"]][k]))

    # per_dataset_accuracy.csv (full precision, percent)
    cols = {"best_outer": "best_outer", "E07A": "D423_raw", "fair_avengers": "fair_avengers",
            "fair_embedllm": "fair_embedllm", "fair_graphrouter": "fair_graphrouter", "ctrl_gte_knn": "ctrl_gte_knn",
            "ctrl_gte_head": "ctrl_gte_head"}
    for r in read("per_dataset_accuracy.csv"):
        for c, label in cols.items():
            cmp(f"per-dataset {r['dataset']} {c}", r[f"{c}_accuracy_pct"],
                100 * D.official(label)["per_dataset"][r["dataset"]])

    # dataset_and_transfer.csv
    a, b = D.official("D423_raw")["per_dataset"], D.official("best_outer")["per_dataset"]
    do = D.dataset_oracle_paper_definition()
    trans = {r["router"]: r for r in T.transfer()}
    names = {"Best Single (Qwen3-8B)": "Best Single (Qwen3-8B)", "Dfull + Best-Single fallback": "Dfull + Best-Single fallback",
             "gte + head (control)": "gte + success head (control)", "Dfull (full FT, full input)": "Dfull (full FT, full)",
             "TF-IDF kNN (E05)": "TF-IDF kNN (E05)", "F423 (frozen, 423 tokens)": "F423 (frozen, 423)",
             "E07-B (kNN blend)": "E07-B (kNN blend)", "E07-A (full FT, 423 tokens)": "E07-A (full FT, 423)",
             "gte-kNN (control)": "gte-kNN (control)", "Avengers, re-run": "Avengers, re-run (fair arm)"}
    for r in read("dataset_and_transfer.csv"):
        if r["panel"] == "a":
            d = r["item"]
            cmp(f"panel a {d} E07-A minus Qwen3-8B", r["value_a"], 100 * (a[d] - b[d]))
            cmp(f"panel a {d} Dataset Oracle minus Qwen3-8B", r["value_b"], 100 * (do[d] - b[d]))
        else:
            cmp(f"panel b {r['item']}", r["value_a"], float(trans[names[r["item"]]]["livecodebench_pct"]))

    # paired_contrasts.csv
    rows = S.run(write=False)["rows"]
    by = {(x["summary"], x["pair"], x["split"]): x for x in rows if "sample_diff" in x}
    src = {"D423_raw-best_outer": "e07", "C1_raw": "e07", "C2_raw": "e07", "C3_raw": "e07", "B_raw-A_raw": "e07b"}
    for r in read("paired_contrasts.csv"):
        summ = src.get(r["contrast"], "e08")
        m = r["metric"]
        for s in R.OFFICIAL:
            x = by[(summ, r["contrast"], s)]
            cmp(f"contrast {r['contrast']} {m} split {s} diff", r[f"split{s}_diff_pp"], 100 * x[f"{m}_diff"])
            cmp(f"contrast {r['contrast']} {m} split {s} lo", r[f"split{s}_lo_pp"], 100 * x[f"{m}_lo"])
            cmp(f"contrast {r['contrast']} {m} split {s} hi", r[f"split{s}_hi_pp"], 100 * x[f"{m}_hi"])
        cmp(f"contrast {r['contrast']} {m} mean", r["mean_pp"],
            100 * sum(by[(summ, r["contrast"], s)][f"{m}_diff"] for s in R.OFFICIAL) / 5)

    # e01_aggregation_populations.csv
    from mirepro import paper_values as P
    m = R.outcome_matrix()
    e01 = m["laya_score"].astype(float)
    rnd = m[R.candidate_models()].astype(float).mean(axis=1)
    for r in read("e01_aggregation_populations.csv"):
        if r["population"] == "full_benchmark":
            cmp("E01 full benchmark e01", r["e01_sample_avg_pct"], 100 * e01.mean())
            cmp("E01 full benchmark random", r["random_expected_pct"], 100 * rnd.mean())
            ci = P.bootstrap_indices(e01 - rnd, 0 * e01)["ci95"]
            cmp("E01 full benchmark CI low", r["paired_95_ci_low_pp"], 100 * ci[0])
            cmp("E01 full benchmark CI high", r["paired_95_ci_high_pp"], 100 * ci[1])
        else:
            (sm, _), _ = P._e03_col_official("e01_strict_zero_shot")
            cmp("E01 official splits e01", r["e01_sample_avg_pct"], 100 * sm)
            cmp("E01 official splits random", r["random_expected_pct"], 100 * D.official("random_expected")["sample_avg_mean"])

    bad = [x for x in results if not x[3]]
    print(f"{len(results) - len(bad)}/{len(results)} numeric cells of Online Resource 2 agree with the recomputation")
    for label, printed, value, _ in bad:
        print(f"  DIFF {label}: printed {printed}, recomputed {value:.6f}")
    for n in notes:
        print("  note:", n)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
