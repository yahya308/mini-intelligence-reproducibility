"""Recompute every number printed in the manuscript from the recorded outputs.

Each entry maps a manuscript number key (the ``\\res{...}`` keys of the LaTeX source; listed with their printed
values in ``configs/paper_reference_values.yaml``) to a function that returns the value *formatted the way the
paper prints it*, plus the evidence class:

* ``per-query``   recomputed from per-query records (routes, scores, probabilities, the outcome matrix);
* ``run-record``  read from per-run JSON records written by the experiment code (configuration, timing, counts);
* ``summary``     read from a stored summary JSON (used only where per-query inputs are not published, e.g. the
                  prompt-level metrics computed inside the baseline code, or values that need benchmark prompts);
* ``constant``    protocol constant or external fact (documented source).

Comparison with the paper ignores LaTeX markup only (``$``, ``{,}``, ``\\&``).
"""

from __future__ import annotations

import json
import math
from datetime import datetime
from functools import lru_cache

import numpy as np

from . import data as D
from . import records as R
from .bootstrap import bootstrap_indices
from .metrics import dataset_avg, gain_at_b, gap_at_o, mean_sd

REGISTRY: dict[str, tuple[str, callable]] = {}


def key(name: str, evidence: str):
    def deco(fn):
        REGISTRY[name] = (evidence, fn)
        return fn
    return deco


# --- formatting (paper conventions) -------------------------------------------------------------------------------

def p2(x: float) -> str:          # fraction -> "72.40"
    return f"{100 * x:.2f}"


def p1(x: float) -> str:
    return f"{100 * x:.1f}"


def s2(x: float) -> str:          # fraction difference -> "$+0.76$"
    v = round(100 * x, 2)
    return f"${(0.0 if v == 0 else v):+.2f}$"


def n_(x: int) -> str:            # 11481 -> "11{,}481"
    return f"{int(x):,}".replace(",", "{,}")


def ci_s(ci) -> str:              # -> "[$-12.51$, $-8.25$]"
    return f"[{s2(ci[0])}, {s2(ci[1])}]"


def ci_plain(ci) -> str:          # -> "[3.98, 7.01]"
    return f"[{100 * ci[0]:.2f}, {100 * ci[1]:.2f}]"


def splits_list(splits) -> str:
    return ", ".join(splits)


def normalise(text: str) -> str:
    return (str(text).replace("{,}", ",").replace("$", "").replace("\\&", "&").replace("\\,", "")
            .replace("−", "-").strip())


# --- helpers ------------------------------------------------------------------------------------------------------

def off(label):
    return D.official(label)


def per_ds_bs():
    return off("best_outer")["per_dataset"]


def per_ds_oracle():
    return off("oracle")["per_dataset"]


def tr(label, split):
    return D.split_metrics(label)[split]["sample_avg"]


@lru_cache(maxsize=None)
def e07_routes_split(split):
    return R.split_frame(R.e07_routes(), split)


# ====================================================================================================================
# Benchmark and data
# ====================================================================================================================

@key("n.queries", "per-query")
def _():
    return n_(len(R.outcome_matrix()))


@key("tmlr.distinct.prompts", "summary")
def _():
    return n_(sum(v["ours_unique_prompts"] for v in R.summary("t11")["dataset_sizes"].values()))


@key("n.queries.paper", "constant")
def _():
    return n_(R.summary("t11")["total_queries_paper_table9"])


@key("n.mmlupro.records", "per-query")
def _():
    return n_((R.outcome_matrix()["dataset_id"] == "mmlupro").sum())


@key("n.mmlupro.prompts", "summary")
def _():
    return n_(R.summary("t11")["dataset_sizes"]["mmlupro"]["ours_unique_prompts"])


@key("n.test.min", "per-query")
def _():
    return n_(min(len(e07_routes_split(s)) for s in R.OFFICIAL))


@key("n.test.max", "per-query")
def _():
    return n_(max(len(e07_routes_split(s)) for s in R.OFFICIAL))


@key("n.cells", "summary")
def _():
    return str(R.summary("t11")["model_cells_compared"])


@key("n.cells.ok", "summary")
def _():
    t = R.summary("t11")
    return str(t["model_cells_compared"] - len(t["model_cells_outside_tolerance"]))


@key("n.fit42", "run-record")
def _():
    return n_(R.summary("e06")["per_split"]["42"]["n_fit"])


@key("n.val42", "run-record")
def _():
    return n_(R.summary("e06")["per_split"]["42"]["n_validation"])


@key("lcb.n", "per-query")
def _():
    return n_(len(e07_routes_split("livecodebench")))


@key("arc.n", "per-query")
def _():
    return n_(len(e07_routes_split("arcc")))


@key("boot.draws", "summary")
def _():
    return n_(R.summary("e07")["bootstrap"]["draws"])


@key("q.nomodel", "per-query")
def _():
    m = R.outcome_matrix()[R.candidate_models()].to_numpy(float)
    return p1(((m > 0).sum(axis=1) == 0).mean())


@key("q.onetothree", "per-query")
def _():
    k = (R.outcome_matrix()[R.candidate_models()].to_numpy(float) > 0).sum(axis=1)
    return p1(((k >= 1) & (k <= 3)).mean())


def _model_ds(model, ds):
    return D.model_five_split_mean(model)[ds]


@key("qcoder.mbpp", "per-query")
def _():
    return p2(_model_ds("Qwen2.5-Coder-7B-Instruct", "mbpp"))


@key("qcoder.humaneval", "per-query")
def _():
    return p2(_model_ds("Qwen2.5-Coder-7B-Instruct", "humaneval"))


@key("qwen3.mbpp", "per-query")
def _():
    return p2(_model_ds("Qwen3-8B", "mbpp"))


@key("qwen3.humaneval", "per-query")
def _():
    return p2(_model_ds("Qwen3-8B", "humaneval"))


# ====================================================================================================================
# Reference points and main comparison
# ====================================================================================================================

@key("bs.davg", "per-query")
def _():
    return p2(off("best_outer")["dataset_avg_mean"])


@key("bs.savg", "per-query")
def _():
    return p2(off("best_outer")["sample_avg_mean"])


@key("rnd.davg", "per-query")
def _():
    return p2(off("random_expected")["dataset_avg_mean"])


@key("rnd.savg", "per-query")
def _():
    return p2(off("random_expected")["sample_avg_mean"])


@key("or.davg", "per-query")
def _():
    return p2(off("oracle")["dataset_avg_mean"])


@key("do.paper.davg", "per-query")
def _():
    return p2(np.mean(list(D.dataset_oracle_paper_definition().values())))


@key("do.split.davg", "per-query")
def _():
    return p2(off("dataset_oracle_split")["dataset_avg_mean"])


@key("do.paper.gainb", "per-query")
def _():
    return p2(gain_at_b(D.dataset_oracle_paper_definition(), per_ds_bs(), R.DATASETS))


@key("e07a.davg", "per-query")
def _():
    return p2(off("D423_raw")["dataset_avg_mean"])


@key("e07a.davg.sd", "per-query")
def _():
    return p2(off("D423_raw")["dataset_avg_sd"])


@key("e07a.savg", "per-query")
def _():
    return p2(off("D423_raw")["sample_avg_mean"])


@key("e07a.over.bs.davg", "per-query")
def _():
    return p2(off("D423_raw")["dataset_avg_mean"] - off("best_outer")["dataset_avg_mean"])


@key("e07a.gainb", "per-query")
def _():
    return p2(gain_at_b(off("D423_raw")["per_dataset"], per_ds_bs(), R.DATASETS))


@key("e07a.below.oracle", "per-query")
def _():
    return p2(off("oracle")["dataset_avg_mean"] - off("D423_raw")["dataset_avg_mean"])


TABLE13 = {"RouterDC": 0.6133, "GraphRouter": 0.7029, "EmbedLLM": 0.7124, "MODEL-SAT": 0.7188, "Avengers": 0.7194}


@key("pub.avengers", "constant")
def _():
    return p2(R.summary("e07")["table13_dataset_avg_context"]["Avengers"])


@key("pub.graphrouter", "constant")
def _():
    return p2(R.summary("e07")["table13_dataset_avg_context"]["GraphRouter"])


@key("e07a.minus.avengers", "per-query")
def _():
    return p2(off("D423_raw")["dataset_avg_mean"] - TABLE13["Avengers"])


@key("e07a.minus.modelsat", "per-query")
def _():
    return p2(off("D423_raw")["dataset_avg_mean"] - TABLE13["MODEL-SAT"])


# ====================================================================================================================
# Model size
# ====================================================================================================================

def _gte():
    import yaml
    with open(R.ROOT / "configs/models/gte-Qwen2-7B-instruct.yaml", encoding="utf-8") as fh:
        g = yaml.safe_load(fh)
    return g["checkpoint_parameters"] - g["vocab_size"] * g["hidden_size"]


@key("hp.encoder.params", "run-record")
def _():
    return n_(R.run_record("D423", "42")["parameters"]["encoder"])


@key("ai.encoder.gte", "constant")
def _():
    return n_(_gte())


@key("ai.encoder.ratio", "run-record")
def _():
    return f"{_gte() / R.run_record('D423', '42')['parameters']['encoder']:.2f}"


@key("ai.encoder.reduction", "run-record")
def _():
    return f"{100 * (1 - R.run_record('D423', '42')['parameters']['encoder'] / _gte()):.1f}"


@key("laya.rev", "run-record")
def _():
    return R.run_record("D423", "42")["config"]["encoder"]["revision"][:7]


@key("laya.version", "run-record")
def _():
    return R.run_record("D423", "42")["config"]["encoder"]["laya_version"]


# ====================================================================================================================
# Information ladder (E01-E07) and E01 post-hoc comparison
# ====================================================================================================================

@lru_cache(maxsize=None)
def e03_per_query():
    return R.read_csv(R.E03 / "artifacts/per_query_scores.csv")


def _e03_col_official(col):
    df = e03_per_query()
    s, d = [], []
    for seed in R.OFFICIAL:
        sub = df[df["seed"].astype(str) == seed]
        s.append(sub[col].mean())
        d.append(dataset_avg(sub[col], sub["dataset_id"]))
    return mean_sd(s), mean_sd(d)


@key("lad.e01.savg", "per-query")
def _():
    return p2(_e03_col_official("e01_strict_zero_shot")[0][0])


@key("lad.e02a.savg", "per-query")
def _():
    return p2(_e03_col_official("e02a_recorded")[0][0])


@key("lad.e03.savg", "per-query")
def _():
    return p2(_e03_col_official("e03_123_soft_gated")[0][0])


@lru_cache(maxsize=None)
def e05_means():
    """E05 per-query scores averaged over the three option orders, per seed (E05 evaluate.py convention)."""
    df = R.read_csv(R.E05 / "artifacts/test_routes.csv.gz")
    out = {}
    for seed in R.OFFICIAL:
        sub = df[df["seed"].astype(str) == seed]
        o0 = sub[sub["option_order"] == 0]
        means, choices = {}, {}
        for arm in "ABCD":
            stacked = np.stack([sub[sub["option_order"] == k][f"{arm}_score"].to_numpy(float) for k in (0, 1, 2)])
            means[arm] = stacked.mean(axis=0)
            choices[arm] = np.stack([sub[sub["option_order"] == k][f"{arm}_model"].to_numpy() for k in (0, 1, 2)])
        out[seed] = (means, choices, o0["dataset_id"].to_numpy())
    return out


@key("lad.e05d.savg", "per-query")
def _():
    return p2(np.mean([e05_means()[s][0]["D"].mean() for s in R.OFFICIAL]))


@key("lad.knn.savg", "per-query")
def _():
    df = R.read_csv(R.E05 / "artifacts/knn_scores.csv")
    return p2(np.mean([df[df["seed"].astype(str) == s]["prefix_score"].mean() for s in R.OFFICIAL]))


@key("lad.e06a.savg", "per-query")
def _():
    return p2(off("E06_A_routes")["sample_avg_mean"])


@key("lad.e07a.savg", "per-query")
def _():
    return p2(off("D423_raw")["sample_avg_mean"])


@key("ai.e01.all", "per-query")
def _():
    return p2(R.outcome_matrix()["laya_score"].astype(float).mean())


@key("ai.e01.random.all", "per-query")
def _():
    return p2(R.outcome_matrix()[R.candidate_models()].astype(float).mean(axis=1).mean())


def _e01_diff():
    m = R.outcome_matrix()
    return m["laya_score"].astype(float).to_numpy() - m[R.candidate_models()].astype(float).mean(axis=1).to_numpy()


@key("e01.minus.rnd", "per-query")
def _():
    return s2(_e01_diff().mean())


@key("e01.minus.rnd.ci", "per-query")
def _():
    return ci_s(bootstrap_indices(_e01_diff(), np.zeros_like(_e01_diff()))["ci95"])


@key("ai.e01.split.diff", "per-query")
def _():
    (e01_mean, _sd), _dataset = _e03_col_official("e01_strict_zero_shot")
    return s2(e01_mean - off("random_expected")["sample_avg_mean"])


@key("e01.optbudget", "summary")
def _():
    return str(R.summary("e01_posthoc")["option_truncation"]["head_max_len"])


@key("e01.opttokens", "summary")
def _():
    return str(R.summary("e01_posthoc")["option_truncation"]["full_option_tokens_total"])


@key("e01.trunc", "summary")
def _():
    return p1(R.summary("e01_posthoc")["query_truncation"]["truncated_share"])


@key("e03.typeoracle.savg", "summary")
def _():
    return p2(R.summary("e03")["test_split_mean_over_seeds"]["analysis_type_oracle"]["sample_avg_mean"])


@key("e03.datasetrouter.savg", "summary")
def _():
    return p2(R.summary("e03")["test_split_mean_over_seeds"]["analysis_dataset_router"]["sample_avg_mean"])


@key("e03.datasetrouter.davg", "summary")
def _():
    return p2(R.summary("e03")["test_split_mean_over_seeds"]["analysis_dataset_router"]["dataset_avg_mean"])


@key("tmlr.dslabel.gap", "per-query")
def _():
    ds = R.summary("e03")["test_split_mean_over_seeds"]["analysis_dataset_router"]["dataset_avg_mean"]
    return p2(off("D423_raw")["dataset_avg_mean"] - ds)


# ====================================================================================================================
# Preregistered contrasts
# ====================================================================================================================

def _c(a, b):
    return D.contrast(a, b)


@key("con.c1.s", "per-query")
def _():
    return s2(_c("D423_raw", "F423_raw")["sample"]["mean_diff"])


@key("con.c1.s.splits", "per-query")
def _():
    return splits_list(_c("D423_raw", "F423_raw")["sample"]["ci_pos"])


@key("con.c1.d", "per-query")
def _():
    return s2(_c("D423_raw", "F423_raw")["dataset"]["mean_diff"])


@key("con.c1.d.pos", "per-query")
def _():
    return str(len(_c("D423_raw", "F423_raw")["dataset"]["ci_pos"]))


@key("con.c2.s", "per-query")
def _():
    return s2(_c("Ffull_raw", "F423_raw")["sample"]["mean_diff"])


@key("con.c3.s", "per-query")
def _():
    return s2(_c("Dfull_raw", "D423_raw")["sample"]["mean_diff"])


@key("con.c3.s.negsplits", "per-query")
def _():
    return splits_list(_c("Dfull_raw", "D423_raw")["sample"]["ci_neg"])


@key("con.e06.s", "per-query")
def _():
    return s2(_c("E06_B_routes", "E06_A_routes")["sample"]["mean_diff"])


@key("con.e07b.s", "per-query")
def _():
    return s2(_c("E07B", "E07B_A")["sample"]["mean_diff"])


@key("con.e07b.d", "per-query")
def _():
    return s2(_c("E07B", "E07B_A")["dataset"]["mean_diff"])


@key("con.s1.s", "per-query")
def _():
    return s2(_c("E07B_A", "E07B_E06_B_raw")["sample"]["mean_diff"])


@key("con.s1.s.pos", "per-query")
def _():
    return str(len(_c("E07B_A", "E07B_E06_B_raw")["sample"]["ci_pos"]))


@key("con.s2.s", "per-query")
def _():
    return s2(_c("D423_raw", "knn_prefix")["sample"]["mean_diff"])


@key("con.s2.s.pos", "per-query")
def _():
    return str(len(_c("D423_raw", "knn_prefix")["sample"]["ci_pos"]))


@key("con.s3.s", "per-query")
def _():
    return s2(_c("D423_raw", "best_outer")["sample"]["mean_diff"])


@key("con.s3.d", "per-query")
def _():
    return s2(_c("D423_raw", "best_outer")["dataset"]["mean_diff"])


@key("sub.c3.short", "per-query")
def _():
    """C3 on records whose input is identical in both views (content <= 423 tokens)."""
    diffs = []
    from .bootstrap import paired_ci
    for s in R.OFFICIAL:
        r = e07_routes_split(s)
        mask = ~r["input_differs"].astype(str).str.lower().eq("true").to_numpy()
        a = r["Dfull_raw_score"].to_numpy(float)[mask]
        b = r["D423_raw_score"].to_numpy(float)[mask]
        diffs.append(paired_ci({"a": a, "b": b}, r["dataset_id"].to_numpy()[mask], {"x": ("a", "b")})["x"]["sample_diff"])
    return s2(np.mean(diffs))


@key("e07b.w", "run-record")
def _():
    return ", ".join(str(R.summary("e07b")["chosen_w"][s]["w"]) for s in R.OFFICIAL)


# ====================================================================================================================
# E08
# ====================================================================================================================

for _name, _router in [("avengers", "fair_avengers"), ("embedllm", "fair_embedllm"), ("graphrouter", "fair_graphrouter"),
                       ("gtehead", "ctrl_gte_head"), ("gteknn", "ctrl_gte_knn")]:
    def _mk(router):
        def d():
            return s2(_c("E08_E07A", router)["dataset"]["mean_diff"])

        def dpos():
            return str(len(_c("E08_E07A", router)["dataset"]["ci_pos"]))

        def s():
            return s2(_c("E08_E07A", router)["sample"]["mean_diff"])

        def spos():
            return str(len(_c("E08_E07A", router)["sample"]["ci_pos"]))
        return d, dpos, s, spos
    _d, _dpos, _s, _spos = _mk(_router)
    REGISTRY[f"e08.con.{_name}.d"] = ("per-query", _d)
    REGISTRY[f"e08.con.{_name}.d.pos"] = ("per-query", _dpos)
    REGISTRY[f"e08.con.{_name}.s"] = ("per-query", _s)
    REGISTRY[f"e08.con.{_name}.s.pos"] = ("per-query", _spos)

for _name, _router in [("avengers", "fair_avengers"), ("embedllm", "fair_embedllm"), ("graphrouter", "fair_graphrouter")]:
    REGISTRY[f"tmlr.vsbs.{_name}.d.pos"] = (
        "per-query", (lambda r: (lambda: str(len(_c(r, "E08_best_outer")["dataset"]["ci_pos"]))))(_router))


@key("e08.gteknn.davg", "per-query")
def _():
    return p2(off("ctrl_gte_knn")["dataset_avg_mean"])


@key("e08.peak.avengers.d", "per-query")
def _():
    return s2(_c("rep_avengers:routed", "fair_avengers")["dataset"]["mean_diff"])


@key("e08.peak.embedllm.d", "per-query")
def _():
    return s2(_c("rep_embedllm_d1024:peak", "fair_embedllm")["dataset"]["mean_diff"])


@key("e08.peak.graphrouter.d", "per-query")
def _():
    return s2(_c("rep_graphrouter:peak", "fair_graphrouter")["dataset"]["mean_diff"])


@key("e08.peak.graphrouter.d.pos", "per-query")
def _():
    return str(len(_c("rep_graphrouter:peak", "fair_graphrouter")["dataset"]["ci_pos"]))


@key("e08.emb.peak.noisefree", "per-query")
def _():
    return p2(off("rep_embedllm_d1024:peak_noisefree")["dataset_avg_mean"])


@key("e08.emb.last.noisefree", "per-query")
def _():
    return p2(off("rep_embedllm_d1024:last_noisefree")["dataset_avg_mean"])


def _rep(run):
    return R.summary("e08")["replication"][run]["code_prompt_level"]


@key("e08.rep.avengers", "run-record")
def _():
    vals = [R.read_json(R.E08 / f"results/runs/rep_avengers/{s}.json")["code_metrics"]["verdict"]["dataset_avg"]
            for s in R.OFFICIAL]
    return p2(np.mean(vals))


@key("e08.rep.avengers.delta", "run-record")
def _():
    return f"${_rep('rep_avengers')['diff_points']:+.2f}$"


@key("e08.rep.embedllm", "summary")
def _():
    return f"{_rep('rep_embedllm_d1024')['dataset_avg_mean']:.2f}"


@key("e08.rep.embedllm.delta", "summary")
def _():
    return f"${_rep('rep_embedllm_d1024')['diff_points']:+.2f}$"


@key("e08.rep.graphrouter", "summary")
def _():
    return f"{_rep('rep_graphrouter')['dataset_avg_mean']:.2f}"


@key("e08.rep.graphrouter.delta", "summary")
def _():
    return f"${_rep('rep_graphrouter')['diff_points']:+.2f}$"


@key("e08.det.epochs", "summary")
def _():
    return str(R.summary("e08")["determinism"]["embedllm"]["epochs"])


@key("e08.det.embedllm", "summary")
def _():
    return "bit-identical" if R.summary("e08")["determinism"]["embedllm"]["all_identical"] else "differ"


@key("e08.grid.edges", "run-record")
def _():
    """Fair-arm neighbourhood sizes selected at the largest value of their grid (the manuscript's definition).

    Note: EmbedLLM's fair grid is 2 x 2 (dim {1024, 3584} x lr {1e-4, 1e-3}); it has no interior point, so it is
    not counted here (see docs/REPRODUCIBILITY_AUDIT.md)."""
    sel = R.summary("e08")["selections"]
    grid = R.read_json(R.E08 / "results/run_info_replicate_avengers.json")["settings"]
    edges = []
    if sel["fair_avengers"]["k"] == max(grid["avengers_k"]):
        edges.append("Avengers")
    if sel["ctrl_gte_knn"]["k"] == max(grid["knn_k"]):
        edges.append("gte-kNN")
    return " and ".join(edges)


@key("e08.cost", "summary")
def _():
    c = json.loads((R.ROOT / "provenance/cloud_cost_summary.json").read_text(encoding="utf-8"))
    return f"{float(c['e08_total_usd_final_exports']):.2f}"


# ====================================================================================================================
# Transfer
# ====================================================================================================================

def _lcb(label):
    return D.split_metrics(label)["livecodebench"]["sample_avg"]


@key("lcb.bs", "per-query")
def _():
    return p2(_lcb("best_outer"))


@key("lcb.e07a", "per-query")
def _():
    return p2(_lcb("D423_raw"))


@key("lcb.f423", "per-query")
def _():
    return p2(_lcb("F423_raw"))


@key("lcb.dfull.gate", "per-query")
def _():
    return p2(_lcb("Dfull_gate"))


@key("e08.lcb.avengers", "per-query")
def _():
    return p2(_lcb("fair_avengers"))


@key("e08.lcb.gteknn", "per-query")
def _():
    return p2(_lcb("ctrl_gte_knn"))


@key("e08.lcb.gtehead", "per-query")
def _():
    return p2(_lcb("ctrl_gte_head"))


@key("lcb.e07a.minus.bs", "per-query")
def _():
    return s2(D.transfer_contrast("D423_raw", "best_outer", "livecodebench")["sample_diff"])


@key("lcb.e07a.minus.bs.ci", "per-query")
def _():
    return ci_s(D.transfer_contrast("D423_raw", "best_outer", "livecodebench")["sample_ci95"])


@key("lcb.c1", "per-query")
def _():
    return s2(D.transfer_contrast("D423_raw", "F423_raw", "livecodebench")["sample_diff"])


@key("lcb.c1.ci", "per-query")
def _():
    return ci_s(D.transfer_contrast("D423_raw", "F423_raw", "livecodebench")["sample_ci95"])


@key("lcb.dfullgate.minus.bs", "per-query")
def _():
    return s2(D.transfer_contrast("Dfull_gate", "best_outer", "livecodebench")["sample_diff"])


@key("ai.lcb.avengers.delta", "per-query")
def _():
    return p2(D.transfer_contrast("E08_E07A", "fair_avengers", "livecodebench")["sample_diff"])


@key("ai.lcb.avengers.ci", "per-query")
def _():
    return ci_plain(D.transfer_contrast("E08_E07A", "fair_avengers", "livecodebench")["sample_ci95"])


@key("ai.lcb.gteknn.delta", "per-query")
def _():
    return p2(D.transfer_contrast("E08_E07A", "ctrl_gte_knn", "livecodebench")["sample_diff"])


@key("ai.lcb.gteknn.ci", "per-query")
def _():
    return ci_plain(D.transfer_contrast("E08_E07A", "ctrl_gte_knn", "livecodebench")["sample_ci95"])


@key("lcbmix.e07a.model", "per-query")
def _():
    counts = e07_routes_split("livecodebench")["D423_raw_model"].value_counts()
    return str(counts.index[0])


@key("lcbmix.f423.coder", "per-query")
def _():
    r = e07_routes_split("livecodebench")
    return p1((r["F423_raw_model"] == "Qwen2.5-Coder-7B-Instruct").mean())


@key("lcb.e07a.gate.thr", "run-record")
def _():
    return str(R.run_record("D423", "livecodebench")["threshold"])


@key("tmlr.lcb.mean-selected-prob", "per-query")
def _():
    p = R.probabilities("D423")
    mask = p["split_id"] == "livecodebench"
    return p2(p["probabilities"][mask].max(axis=1).mean())


@key("len.lcb423", "per-query")
def _():
    r = e07_routes_split("livecodebench")
    return p1((r["content_tokens"].astype(int) > 423).mean())


def _unique_official():
    r = R.e07_routes()
    r = r[r["split_id"].isin(R.OFFICIAL)]
    return r.drop_duplicates(R.KEY)


@key("len.uniquetest", "per-query")
def _():
    return n_(len(_unique_official()))


@key("len.share423", "per-query")
def _():
    return p1((_unique_official()["content_tokens"].astype(int) > 423).mean())


def _arc_rows():
    return {"best_outer": tr("best_outer", "arcc"), "knn": tr("E07B_knn_prefix", "arcc"),
            "F423": tr("F423_raw", "arcc"), "Ffull": tr("Ffull_raw", "arcc"), "D423": tr("D423_raw", "arcc"),
            "Dfull": tr("Dfull_raw", "arcc"), "Dfull_gate": tr("Dfull_gate", "arcc"), "E07B": tr("E07B", "arcc"),
            "avengers": tr("fair_avengers", "arcc"), "gte_knn": tr("ctrl_gte_knn", "arcc"),
            "gte_head": tr("ctrl_gte_head", "arcc")}


@key("arc.bs", "per-query")
def _():
    return p2(tr("best_outer", "arcc"))


@key("arc.min", "per-query")
def _():
    return p2(min(v for k, v in _arc_rows().items() if k != "best_outer"))


@key("arc.max", "per-query")
def _():
    return p2(max(v for k, v in _arc_rows().items() if k != "best_outer"))


# ====================================================================================================================
# Probability quality, hardware, compute
# ====================================================================================================================

def _prob_metrics(arm, split):
    """Brier and log loss over the 20 candidates (E06 evaluate.probability_metrics); needs the outcome matrix."""
    p = R.probabilities(arm)
    mask = p["split_id"] == split
    keys = {"dataset_id": p["dataset_id"][mask], "split": p["split"][mask], "record_index": p["record_index"][mask]}
    import pandas as pd
    k = pd.DataFrame(keys)
    m = k.merge(R.outcome_matrix(), on=R.KEY, how="left", validate="many_to_one")
    names = list(p["model_names"])
    y = m[names].to_numpy(float)
    if np.isnan(y).any():
        raise LookupError(f"outcomes for split {split} are not in the published outcome matrix")
    prob = p["probabilities"][mask].astype(float)
    pc = np.clip(prob, 1e-12, 1 - 1e-12)
    ll = -(y * np.log(pc) + (1 - y) * np.log1p(-pc))
    return float(np.mean((prob - y) ** 2)), float(ll.mean())


@key("cal.d423.brier", "per-query")
def _():
    return f"{np.mean([_prob_metrics('D423', s)[0] for s in R.OFFICIAL]):.4f}"


@key("cal.f423.brier", "per-query")
def _():
    return f"{np.mean([_prob_metrics('F423', s)[0] for s in R.OFFICIAL]):.4f}"


@key("cal.d423.lcb.ll", "per-query")
def _():
    return f"{_prob_metrics('D423', 'livecodebench')[1]:.4f}"


@key("cal.const.ll", "constant")
def _():
    return f"{math.log(2):.4f}"


@key("cal.d423.arc.brier", "summary")
def _():
    return f"{R.summary('e07')['per_split']['arcc']['probabilities']['D423']['brier']:.4f}"


@key("cal.f423.arc.brier", "summary")
def _():
    return f"{R.summary('e07')['per_split']['arcc']['probabilities']['F423']['brier']:.4f}"


@lru_cache(maxsize=None)
def _hardware():
    """F423 (L40S) vs E06-A (laptop GPU) raw routes, record by record."""
    a = R.e07_routes()[["split_id", *R.KEY, "F423_raw_model", "F423_raw_score"]]
    b = R.e06_routes()[["split_id", *R.KEY, "A_raw_model", "A_raw_score"]]
    m = a.merge(b, on=["split_id", *R.KEY], how="inner", validate="one_to_one")
    with np.load(R.E06 / "artifacts/e06_probabilities.npz", allow_pickle=False) as z:
        import pandas as pd
        pa = pd.DataFrame({"split_id": z["split_id"], "dataset_id": z["dataset_id"], "split": z["split"],
                           "record_index": z["record_index"]})
        top2 = np.sort(z["A"].astype(float), axis=1)[:, -2:]
        pa["gap"] = top2[:, 1] - top2[:, 0]
    m = m.merge(pa, on=["split_id", *R.KEY], how="left", validate="one_to_one")
    m["changed"] = m["F423_raw_model"] != m["A_raw_model"]
    m["official"] = m["split_id"].isin(R.OFFICIAL)
    return m


@key("hw.rows.all", "per-query")
def _():
    return n_(len(_hardware()))


@key("hw.changed.all", "per-query")
def _():
    return n_(_hardware()["changed"].sum())


@key("hw.changed.all.pct", "per-query")
def _():
    return p1(_hardware()["changed"].mean())


@key("hw.rows.off", "per-query")
def _():
    return n_(_hardware()["official"].sum())


@key("hw.changed.off", "per-query")
def _():
    h = _hardware()
    return n_(h[h["official"]]["changed"].sum())


@key("hw.off.f423right", "per-query")
def _():
    h = _hardware()
    h = h[h["official"]]
    return str(int(((h["F423_raw_score"] > h["A_raw_score"])).sum()))


@key("hw.off.e06aright", "per-query")
def _():
    h = _hardware()
    h = h[h["official"]]
    return str(int(((h["A_raw_score"] > h["F423_raw_score"])).sum()))


@key("hw.gap.changed", "per-query")
def _():
    h = _hardware()
    h = h[h["official"]]
    return f"{h[h['changed']]['gap'].mean():.4f}"


@key("hw.gap.unchanged", "per-query")
def _():
    h = _hardware()
    h = h[h["official"]]
    return f"{h[~h['changed']]['gap'].mean():.4f}"


@key("hw.acc.s", "per-query")
def _():
    return s2(_c("F423_raw", "E06_A_raw")["sample"]["mean_diff"])


@key("cmp.e07.gpuh", "run-record")
def _():
    total = 0.0
    for stage in ("frozen", "lr", "deep423", "deepfull"):
        r = R.read_json(R.E07 / f"results/run_info_{stage}.json")
        total += (datetime.fromisoformat(r["finished_utc"]) - datetime.fromisoformat(r["started_utc"])).total_seconds()
    return f"{total / 3600:.2f}"


@key("cmp.e07.cost.total", "summary")
def _():
    c = json.loads((R.ROOT / "provenance/cloud_cost_summary.json").read_text(encoding="utf-8"))
    return f"{float(c['e07_total_usd']):.2f}"


# ====================================================================================================================
# Per-dataset breakdown
# ====================================================================================================================

EPS = 1e-9  # per-dataset means are equal when the routed and reference answers coincide (e.g. MATH-500)


def _gains():
    a, b = off("D423_raw")["per_dataset"], per_ds_bs()
    return {d: (0.0 if abs(a[d] - b[d]) < EPS else a[d] - b[d]) for d in R.DATASETS}


def _ordered_gains():
    return sorted(_gains().items(), key=lambda kv: -kv[1])


for _i in (1, 2, 3):
    REGISTRY[f"pd.gain{_i}.ds"] = ("per-query", (lambda i: (lambda: R.DATASET_LABEL[_ordered_gains()[i - 1][0]]))(_i))
    REGISTRY[f"pd.gain{_i}.pp"] = ("per-query", (lambda i: (lambda: s2(_ordered_gains()[i - 1][1])))(_i))


def _label_list(ds):
    return ", ".join(R.DATASET_LABEL[d].replace("&", "\\&") for d in ds)


@key("pd.e07a.abovebs", "per-query")
def _():
    return str(sum(1 for d, g in _gains().items() if g > 0))


@key("pd.e07a.belowbs.list", "per-query")
def _():
    return _label_list([d for d in R.DATASETS if _gains()[d] < 0])


def _below_nohead():
    do = D.dataset_oracle_paper_definition()
    b = per_ds_bs()
    return [d for d in R.DATASETS if _gains()[d] < 0 and abs(do[d] - b[d]) < 1e-12]


@key("pd.belowbs.nohead.n", "per-query")
def _():
    return str(len(_below_nohead()))


@key("pd.belowbs.nohead.list", "per-query")
def _():
    return _label_list(_below_nohead())


@key("pd.e07a.abovedo", "per-query")
def _():
    do, a = D.dataset_oracle_paper_definition(), off("D423_raw")["per_dataset"]
    return str(sum(1 for d in R.DATASETS if a[d] > do[d]))


@key("pd.e07a.abovedo.list", "per-query")
def _():
    do, a = D.dataset_oracle_paper_definition(), off("D423_raw")["per_dataset"]
    return _label_list([d for d in R.DATASETS if a[d] > do[d]])


@key("pd.e07a.within1do", "per-query")
def _():
    do, a = D.dataset_oracle_paper_definition(), off("D423_raw")["per_dataset"]
    return str(sum(1 for d in R.DATASETS if a[d] >= do[d] - 0.01))


@key("tmlr.oracle.abs1", "per-query")
def _():
    do, a = D.dataset_oracle_paper_definition(), off("D423_raw")["per_dataset"]
    return str(sum(1 for d in R.DATASETS if abs(a[d] - do[d]) <= 0.01))


@key("pd.headroom.share", "per-query")
def _():
    do = np.mean(list(D.dataset_oracle_paper_definition().values()))
    a, b = off("D423_raw")["dataset_avg_mean"], off("best_outer")["dataset_avg_mean"]
    return f"{100 * (a - b) / (do - b):.0f}"


@key("tmlr.codeshare", "per-query")
def _():
    g = _gains()
    return p1((g["mbpp"] + g["humaneval"]) / sum(g.values()))


@key("pd.e07a.livecodebench", "per-query")
def _():
    return p2(off("D423_raw")["per_dataset"]["livecodebench"])


@key("pd.bs.livecodebench", "per-query")
def _():
    return p2(per_ds_bs()["livecodebench"])


@key("pd.aime.testrows", "per-query")
def _():
    return str(round(np.mean([(e07_routes_split(s)["dataset_id"] == "aime").sum() for s in R.OFFICIAL])))


@key("pd.aime.onequery", "per-query")
def _():
    n = np.mean([(e07_routes_split(s)["dataset_id"] == "aime").sum() for s in R.OFFICIAL])
    return f"{100 / n:.2f}"


# --- values that need the benchmark prompts (not published) --------------------------------------------------------

NEEDS_BENCHMARK = {
    "tmlr.lcb.fit42": "LiveCodeBench rows in the seed-42 fitting partition (inner partition groups by prompt text)",
    "tmlr.lcb.val42": "LiveCodeBench rows in the seed-42 validation partition (inner partition groups by prompt text)",
    "tmlr.overlap.min": "seed-42 validation rows inside the other splits' test sets (needs the inner partition)",
    "tmlr.overlap.max": "seed-42 validation rows inside the other splits' test sets (needs the inner partition)",
}


def compute_all() -> dict[str, dict]:
    out = {}
    for k, (evidence, fn) in sorted(REGISTRY.items()):
        try:
            out[k] = {"value": fn(), "evidence": evidence, "error": None}
        except Exception as exc:  # noqa: BLE001 - reported, never hidden
            out[k] = {"value": None, "evidence": evidence, "error": f"{type(exc).__name__}: {exc}"}
    for k, why in NEEDS_BENCHMARK.items():
        out[k] = {"value": None, "evidence": "needs-benchmark-data", "error": None, "note": why}
    return out
