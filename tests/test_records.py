"""Integrity and the headline numbers (fast subset of scripts/verify_results.py)."""
import json

from mirepro import data as D
from mirepro import records as R
from mirepro import verify as V


def test_snapshot_and_preregistration_integrity():
    checks = V.integrity()
    assert all(c.status == "pass" for c in checks), [c for c in checks if c.status != "pass"]


def test_main_result_e07a():
    o = D.official("D423_raw")
    b = D.official("best_outer")
    assert f"{100 * o['dataset_avg_mean']:.2f}" == "72.40"
    assert f"{100 * o['sample_avg_mean']:.2f}" == "70.78"
    assert f"{100 * b['dataset_avg_mean']:.2f}" == "68.01"
    assert f"{100 * (o['dataset_avg_mean'] - b['dataset_avg_mean']):.2f}" == "4.39"
    assert f"{100 * (o['sample_avg_mean'] - b['sample_avg_mean']):.2f}" == "4.06"


def test_parameter_counts():
    p = R.run_record("D423", "42")["parameters"]
    assert p == {"encoder": 394781696, "head": 135828, "trainable": 394917524}


def test_matched_baselines_dataset_avg():
    expected = {"fair_avengers": "71.74", "fair_embedllm": "71.85", "fair_graphrouter": "69.70",
                "ctrl_gte_knn": "71.82", "ctrl_gte_head": "70.83"}
    for k, v in expected.items():
        assert f"{100 * D.official(k)['dataset_avg_mean']:.2f}" == v, k


def test_livecodebench_transfer():
    keys = ("best_outer", "D423_raw", "fair_avengers", "ctrl_gte_knn", "Dfull_gate")
    lcb = {k: f"{100 * D.split_metrics(k)['livecodebench']['sample_avg']:.2f}" for k in keys}
    assert lcb == {"best_outer": "67.68", "D423_raw": "27.87", "fair_avengers": "22.46", "ctrl_gte_knn": "25.02",
                   "Dfull_gate": "60.57"}
    routes = R.split_frame(R.e07_routes(), "livecodebench")
    assert set(routes["D423_raw_model"]) == {"Qwen2.5-Coder-7B-Instruct"}


def test_cloud_costs():
    c = json.loads((R.ROOT / "provenance/cloud_cost_summary.json").read_text(encoding="utf-8"))
    assert f"{float(c['e07_total_usd']):.2f}" == "9.08"
    assert f"{float(c['e08_total_usd_final_exports']):.2f}" == "18.08"
