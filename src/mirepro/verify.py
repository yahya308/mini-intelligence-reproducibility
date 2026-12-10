"""Level 1 verification: integrity, internal consistency and the numbers printed in the manuscript.

Three groups of checks, all on CPU, all from files in this repository:

1. integrity      every published file of the snapshot has the SHA-256 recorded in provenance/snapshot_manifest.csv;
2. consistency    the per-query records agree with each other and with the stored summaries (routed scores equal the
                  outcome-matrix entry of the routed model; recomputed split metrics equal the stored ones);
3. paper          every number printed in the manuscript (configs/paper_reference_values.yaml) is recomputed by
                  src/mirepro/paper_values.py and compared after removing LaTeX markup.
"""

from __future__ import annotations

import csv
import hashlib
import json
import time
from dataclasses import asdict, dataclass, field

import numpy as np
import yaml

from . import data as D
from . import paper_values as P
from . import records as R


@dataclass
class Check:
    group: str
    name: str
    status: str            # pass | fail | skip
    detail: str = ""
    evidence: str = ""
    expected: str | None = None
    observed: str | None = None
    extra: dict = field(default_factory=dict)


def _fmt(x: float) -> str:
    """Differences below 1e-12 depend on the numpy build (summation order); report them platform-independently."""
    return "<1e-12" if x < 1e-12 else f"{x:.1e}"


def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------------------------------------------------

def integrity() -> list[Check]:
    out = []
    with open(R.ROOT / "provenance/snapshot_manifest.csv", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    bad, missing = [], []
    for r in rows:
        p = R.ROOT / r["release_path"]
        if not p.exists():
            missing.append(r["release_path"])
        elif _sha(p) != r["release_sha256"]:
            bad.append(r["release_path"])
    out.append(Check("integrity", "snapshot files match provenance/snapshot_manifest.csv",
                     "pass" if not bad and not missing else "fail",
                     f"{len(rows)} files; {len(bad)} hash mismatches; {len(missing)} missing"
                     + (f"; first: {(bad + missing)[:3]}" if bad or missing else ""), "sha256"))
    man = json.loads((R.ROOT / "preregistration/MANIFEST.json").read_text(encoding="utf-8"))
    pbad = [f["release_file"] for rec in man["records"] for f in rec["files"]
            if _sha(R.ROOT / f["release_file"]) != f["release_sha256"]]
    out.append(Check("integrity", "preregistration exports match preregistration/MANIFEST.json",
                     "pass" if not pbad else "fail", f"{sum(len(r['files']) for r in man['records'])} files; "
                     f"{len(pbad)} mismatches", "sha256"))
    order = [(r["id"], r["committer_date"] < r["first_results_committer_date"]) for r in man["records"]]
    out.append(Check("integrity", "every protocol/amendment commit precedes its first results commit",
                     "pass" if all(ok for _, ok in order) else "fail",
                     f"{sum(ok for _, ok in order)}/{len(order)} records (Git committer dates)", "git-metadata"))
    return out


# --------------------------------------------------------------------------------------------------------------------

def _routed_consistency(df, model_col, score_col, label, matrix, models):
    not_run = int(df[model_col].isna().sum())
    df = df[df[model_col].notna()]
    keyed = df[[*R.KEY, model_col, score_col]].merge(matrix[[*R.KEY, *models]], on=R.KEY, how="inner",
                                                      validate="many_to_one")
    idx = keyed[model_col].map({m: i for i, m in enumerate(models)})
    ok_rows = idx.notna()
    vals = keyed[models].to_numpy(float)[np.arange(len(keyed))[ok_rows.to_numpy()], idx[ok_rows].astype(int)]
    agree = np.isclose(vals, keyed.loc[ok_rows, score_col].astype(float).to_numpy())
    return Check("consistency", f"{label}: routed score = outcome of the routed model",
                 "pass" if agree.all() and ok_rows.all() else "fail",
                 f"{int(agree.sum())}/{len(keyed)} records (ARC-Challenge rows are outside the 15-dataset outcome "
                 f"matrix)" + (f"; {not_run} records without a route (run not performed)" if not_run else ""),
                 "per-query")


def consistency() -> list[Check]:
    out = []
    m = R.outcome_matrix()
    models = R.candidate_models()
    out.append(Check("consistency", "outcome matrix: 11,481 records x 20 candidates, binary",
                     "pass" if len(m) == 11481 and set(np.unique(m[models].to_numpy())) <= {0.0, 1.0} else "fail",
                     f"{len(m)} records, {len(models)} candidate columns", "per-query"))
    r7 = R.e07_routes()
    for arm in ("F423", "Ffull", "D423", "Dfull"):
        for v in ("raw", "gate"):
            out.append(_routed_consistency(r7, f"{arm}_{v}_model", f"{arm}_{v}_score", f"E07 {arm}_{v}", m, models))
    out.append(_routed_consistency(r7, "best_model", "best_score", "E07 Best Single", m, models))
    r8 = R.e08_routes()
    for k in ("E07A", "fair_avengers", "fair_embedllm", "fair_graphrouter", "ctrl_gte_knn", "ctrl_gte_head"):
        out.append(_routed_consistency(r8, f"{k}_model", f"{k}_score", f"E08 {k}", m, models))
    r6 = R.e06_routes()
    for k in ("A_raw", "B_raw"):
        out.append(_routed_consistency(r6, f"{k}_model", f"{k}_score", f"E06 {k}", m, models))
    rb = R.e07b_routes()
    out.append(_routed_consistency(rb, "B_raw_model", "B_raw_score", "E07-B", m, models))

    # E07-A rows are identical in the E07, E07-B and E08 tables
    a = r7[["split_id", *R.KEY, "D423_raw_model"]]
    b = r8[["split_id", *R.KEY, "E07A_model"]]
    j = a.merge(b, on=["split_id", *R.KEY], validate="one_to_one")
    out.append(Check("consistency", "E07-A routes identical in the E07 and E08 route tables",
                     "pass" if len(j) == len(a) and (j["D423_raw_model"] == j["E07A_model"]).all() else "fail",
                     f"{len(j)} records", "per-query"))

    # probabilities -> argmax routes (E07-A raw rule)
    p = R.probabilities("D423")
    names = list(p["model_names"])
    arg = np.asarray(names)[p["probabilities"].argmax(axis=1)]
    pk = {"split_id": p["split_id"], "dataset_id": p["dataset_id"], "split": p["split"],
          "record_index": p["record_index"]}
    import pandas as pd
    pr = pd.DataFrame(pk).assign(argmax=arg).merge(a, on=["split_id", *R.KEY], validate="one_to_one")
    out.append(Check("consistency", "E07-A stored probabilities: argmax = recorded raw route",
                     "pass" if (pr["argmax"] == pr["D423_raw_model"]).all() else "fail",
                     f"{int((pr['argmax'] == pr['D423_raw_model']).sum())}/{len(pr)} records", "per-query"))
    out.append(Check("consistency", "head output order = candidate order of the run records",
                     "pass" if names == models else "fail", ", ".join(models[:3]) + ", ...", "run-record"))

    # recomputed split metrics vs stored summaries
    def cmp_summary(summary, mapping, title, tol=1e-9, note=""):
        worst, n = 0.0, 0
        for label, stored in mapping.items():
            for s, rec in D.split_metrics(label).items():
                ref = summary["per_split"].get(s, {}).get("metrics", {}).get(stored)
                if ref is None:
                    continue
                for metric in ("sample_avg", "dataset_avg"):
                    worst = max(worst, abs(rec[metric] - ref[metric]))
                    n += 1
        return Check("consistency", f"{title}: recomputed split metrics = stored summary",
                     "pass" if n and worst < tol else "fail", f"{n} values, max |diff| {_fmt(worst)}" + note, "per-query")

    s7 = R.summary("e07")
    out.append(cmp_summary(s7, {k: k for k in ("best_outer", "knn_prefix", "knn_headtail", "e05_hybrid", "E06_A_raw",
                                                 "E06_B_raw", *[f"{a}_{v}" for a in ("F423", "Ffull", "D423", "Dfull")
                                                               for v in ("raw", "gate")])}, "E07"))
    out.append(cmp_summary(R.summary("e08"), {"E08_E07A": "E07A", "E08_best_outer": "best_outer",
                                               **{k: k for k in ("fair_avengers", "fair_embedllm", "fair_graphrouter",
                                                                 "ctrl_gte_knn", "ctrl_gte_head")}}, "E08", 1e-6,
                           " (E08 stored its metrics from float32 score arrays; tolerance 1e-6)"))
    out.append(cmp_summary(R.summary("e07b"), {"E07B": "B_raw", "E07B_A": "A_raw", "oracle": "oracle",
                                                "dataset_oracle_split": "dataset_oracle"}, "E07-B"))
    out.append(cmp_summary(R.summary("e06"), {"E06_A_routes": "A_raw", "E06_B_routes": "B_raw"}, "E06"))

    # five-split means vs stored official means
    worst, n = 0.0, 0
    for label, (summ, key) in {"D423_raw": ("e07", "D423_raw"), "best_outer": ("e07", "best_outer"),
                               "fair_avengers": ("e08", "fair_avengers"), "fair_embedllm": ("e08", "fair_embedllm"),
                               "fair_graphrouter": ("e08", "fair_graphrouter"), "ctrl_gte_knn": ("e08", "ctrl_gte_knn"),
                               "ctrl_gte_head": ("e08", "ctrl_gte_head"), "E07B": ("e07b", "B_raw"),
                               "oracle": ("e07b", "oracle")}.items():
        o, ref = D.official(label), R.summary(summ)["official_means"][key]
        for k in ("sample_avg_mean", "sample_avg_sd", "dataset_avg_mean", "dataset_avg_sd"):
            worst, n = max(worst, abs(o[k] - ref[k])), n + 1
    out.append(Check("consistency", "five-split means and population SDs = stored official means",
                     "pass" if worst < 1e-6 else "fail", f"{n} values, max |diff| {_fmt(worst)} (tolerance 1e-6: E08 "
                     "stored float32 accumulations)", "per-query"))

    # outcome-matrix references vs the Table-11 check record
    t11 = R.summary("t11")
    do = D.dataset_oracle_paper_definition()
    worst = max(abs(100 * do[d] - v) for d, v in zip(R.DATASETS, t11["dataset_oracle_paper_definition"]["ours"]))
    out.append(Check("consistency", "Dataset Oracle (LLMRouterBench definition) from the outcome matrix = Table-11 record",
                     "pass" if worst < 6e-5 else "fail", f"max |diff| {_fmt(worst)} points (record rounded to 4 dp)",
                     "per-query"))
    orc = D.official("oracle")["per_dataset"]
    worst = max(abs(100 * orc[d] - v) for d, v in zip(R.DATASETS, t11["oracle"]["ours"]))
    out.append(Check("consistency", "per-query Oracle per dataset = Table-11 record", "pass" if worst < 6e-5 else "fail",
                     f"max |diff| {_fmt(worst)} points", "per-query"))
    return out


# --------------------------------------------------------------------------------------------------------------------

def paper() -> list[Check]:
    ref = yaml.safe_load((R.ROOT / "configs/paper_reference_values.yaml").read_text(encoding="utf-8"))["numbers"]
    res = P.compute_all()
    out = []
    for k in sorted(ref):
        printed = ref[k]["printed"]
        r = res.get(k)
        if r is None:
            out.append(Check("paper", k, "fail", "no recomputation implemented", "", printed, None))
            continue
        if r["value"] is None and r.get("error"):
            out.append(Check("paper", k, "fail", r["error"], r["evidence"], printed, None))
            continue
        if r["value"] is None:
            out.append(Check("paper", k, "skip", r.get("note", ""), r["evidence"], printed, None))
            continue
        ok = P.normalise(r["value"]) == P.normalise(printed)
        out.append(Check("paper", k, "pass" if ok else "fail", "" if ok else "differs from the manuscript",
                         r["evidence"], printed, r["value"]))
    return out


def run_all() -> dict:
    t0 = time.time()
    checks = integrity() + consistency() + paper()
    summary = {g: {s: sum(1 for c in checks if c.group == g and c.status == s) for s in ("pass", "fail", "skip")}
               for g in ("integrity", "consistency", "paper")}
    evidence = {}
    for c in checks:
        if c.group == "paper" and c.status == "pass":
            evidence[c.evidence] = evidence.get(c.evidence, 0) + 1
    # no timing in the returned report: the committed report must be identical on every machine
    print(f"(checks took {time.time() - t0:.0f} s)")
    return {"summary": summary, "paper_evidence_of_passed": evidence, "checks": [asdict(c) for c in checks]}
