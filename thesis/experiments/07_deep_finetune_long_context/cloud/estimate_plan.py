"""Time and cost of the E07 plan per GPU type from results/cloud_bench/*.json (``modal run ...::bench``).

Model per deep run (split s, view v): E epochs x (fit padded tokens / measured training tokens/s + validation padded
tokens / measured eval tokens/s) + one more validation pass (restore check) + test pass + restore_pretrained +
state copies + setup. E = 3 (best epoch 1, patience 2: the earliest possible stop) to 5 (the cap). Stage 0 = 3 lr x
D423 seed 42 without a test pass; deep423 = 7 runs on the 423 view (full fine-tuning keeps no stage-0 checkpoint, so
D423-42 is retrained); deepfull = 7 runs on the full view; frozen = encoding every unique input of both views +
14 E06 head fits. Each stage adds its startup (checkout, input file, tokenization, model load) once.
"""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RATES = {"A100-40GB": 2.10, "A100-80GB": 2.50, "L40S": 1.95, "H100": 3.95, "L4": 0.80}
CPU_MEM_PER_H = 2 * 0.047 + 10 * 0.008  # 2 cores requested, ~10 GiB used (billed at max(request, use))
SPLITS = ("42", "999", "2024", "2025", "3407", "livecodebench", "arcc")
RUN_SETUP_S = 10.0  # fresh router, data object, gc/empty_cache
HEAD_FITS_S = 14 * 4.0  # E06 head recipe on cached features (16 epochs, batch 128), per the local frozen stage


def rate_key(name):
    for key in ("A100-40GB", "A100-80GB", "L40S", "H100", "L4"):
        if key.lower().replace("-", "") in name.lower().replace("-", "").replace("sxm4", "").replace("pcie", ""):
            return key
    if "a100" in name.lower():
        return "A100-80GB" if "80" in name else "A100-40GB"
    raise KeyError(name)


def run_seconds(bench, split, view, epochs, test=True):
    v, w = bench["views"][view], bench["splits"][split][view]
    train = w["train_padded_tokens"] / v["train_padded_tokens_per_s"]
    valid = w["valid_padded_tokens"] / v["eval_padded_tokens_per_s"]
    tst = w["test_padded_tokens"] / v["eval_padded_tokens_per_s"] if test else 0.0
    # trainable_state copy after each improved epoch: at most 3 of them when stopping at E (best <= E-2)
    copies = min(epochs, 3) * v["trainable_state_copy_s"]
    return epochs * (train + valid) + valid + tst + v["restore_pretrained_s"] + copies + RUN_SETUP_S


def estimate(bench):
    startup = bench["startup"]["context_and_tokenize_s"] + bench["startup"]["model_load_s"] + 60.0  # + container/checkout
    out = {}
    for epochs in (3, 5):
        stages = {
            "frozen": startup + HEAD_FITS_S + sum(bench["all_rows"][v]["eval_padded_tokens_unique"]
                                                  / bench["views"][v]["eval_padded_tokens_per_s"] for v in ("423", "full")),
            "lr": startup + 3 * run_seconds(bench, "42", "423", epochs, test=False),
            "deep423": startup + sum(run_seconds(bench, s, "423", epochs) for s in SPLITS),
            "deepfull": startup + sum(run_seconds(bench, s, "full", epochs) for s in SPLITS),
        }
        out[epochs] = stages
    return out


def main():
    files = [Path(a) for a in sys.argv[1:]] or sorted((HERE.parent / "results" / "cloud_bench").glob("*.json"))
    rows = []
    for path in files:
        bench = json.loads(path.read_text())
        key = rate_key(bench["gpu"])
        per_h = RATES[key] + CPU_MEM_PER_H
        est = estimate(bench)
        print(f"\n## {bench['gpu']} ({key}, ${RATES[key]:.2f}/h GPU + ~${CPU_MEM_PER_H:.2f}/h CPU/mem), {path.name}")
        for view, v in bench["views"].items():
            print(f"  view {view}: train {v['train_samples_per_s']:.1f} rows/s ({v['train_padded_tokens_per_s']:,.0f} padded tok/s), "
                  f"epoch(seed 42) {v['est_epoch_train_s_by_tokens'] / 60:.2f} min by tokens / "
                  f"{v['est_epoch_train_s_by_samples'] / 60:.2f} min by rows, eval {v['eval_samples_per_s']:.0f} rows/s, "
                  f"peak alloc {v['peak_allocated_gib']:.2f} GiB (worst-case batch {v['worst_case']['peak_allocated_gib']:.2f} GiB)")
        for epochs, stages in est.items():
            total = sum(stages.values())
            parallel = max(stages["frozen"], stages["lr"]) + max(stages["deep423"], stages["deepfull"])
            parts = ", ".join(f"{k} {s / 3600:.2f} h" for k, s in stages.items())
            print(f"  {epochs} epochs/run: {parts} | GPU-hours {total / 3600:.2f}, cost ${total / 3600 * per_h:.2f}, "
                  f"wall sequential {total / 3600:.2f} h, wall 2-GPU parallel {parallel / 3600:.2f} h")
            rows.append((bench["gpu"], epochs, total / 3600, total / 3600 * per_h, parallel / 3600))
    print("\nGPU | epochs/run | GPU-h | cost $ | wall (2 GPUs) h")
    for r in rows:
        print(f"{r[0]} | {r[1]} | {r[2]:.2f} | {r[3]:.2f} | {r[4]:.2f}")


if __name__ == "__main__":
    main()
