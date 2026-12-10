"""Level 2: reproduce E07-A's recorded ARC-Challenge routing with the released checkpoint (Mini Intelligence v2.0.0).

The public checkpoint *is* the E07-A model of the ARC-Challenge transfer run (run "arcc"). This script
1. reads the 1,172 ARC-Challenge test prompts from the study's input file (rebuilt from the pinned benchmark by
   thesis/experiments/07_deep_finetune_long_context/export_inputs.py; the file is checked against its recorded hash),
2. runs the released router (fp32) on them in the recorded test-row order,
3. compares the 20 success probabilities and the routes with the recorded ones
   (thesis/experiments/07_deep_finetune_long_context/artifacts/probs_D423.npz, split "arcc"), and
4. recomputes ARC-Challenge accuracy from the 20 recorded candidate outcomes (manuscript: 94.03%, 1,102 / 1,172).

Expected: identical routes on (nearly) all rows; |delta p| at the level of floating-point differences between the
recorded bf16-autocast GPU run and an fp32 run of the exported weights (the authors observed max |delta p| ~ 2e-2 and
>99% route agreement in fp32 on split 42 with the same code path; ties decide the rest). The output never contains
prompt text.

Usage (Level 2 environment, benchmark prepared, inputs exported):
    python -X utf8 scripts/inference/reproduce_arc_transfer.py [--inputs PATH] [--device cpu|cuda] [--model-dir PATH]
Without --inputs the input file is rebuilt into a temporary folder (needs the Level 3 data dependencies).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import lzma
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
E07 = ROOT / "thesis/experiments/07_deep_finetune_long_context"
JSON_SHA256 = json.loads((E07 / "results/inputs_manifest.json").read_text(encoding="utf-8"))["json_sha256"]


def load_inputs(path: Path | None) -> dict:
    if path is None:
        tmp = Path(tempfile.mkdtemp(prefix="mirepro_arc_"))
        path = tmp / "e07_inputs.json.xz"
        subprocess.run([sys.executable, "-X", "utf8", str(E07 / "export_inputs.py"), "--out", str(path),
                        "--manifest", str(tmp / "manifest.json"), "--allow-dirty"], check=True, cwd=ROOT)
    text = lzma.decompress(Path(path).read_bytes())
    if hashlib.sha256(text).hexdigest() != JSON_SHA256:
        raise SystemExit("the input file differs from the study's (SHA-256 mismatch); rebuild it from the pinned benchmark")
    return json.loads(text)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inputs", type=Path, help="e07_inputs.json.xz (else rebuilt into a temporary folder)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--model-dir", help="local copy of the Hugging Face files (checked against the bundled SHA-256)")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--out", type=Path, default=ROOT / "outputs/level2_arc_transfer.json")
    args = ap.parse_args()
    if not sys.flags.utf8_mode:
        raise SystemExit("run with python -X utf8")
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from route_queries import load_router

    doc = load_inputs(args.inputs)
    rows, test = doc["rows"], doc["splits"]["arcc"]["test"]
    prompts = [rows["prompt"][i] for i in test]
    keys = [(rows["dataset_id"][i], rows["split"][i], int(rows["record_index"][i])) for i in test]
    labels = np.array([[int(c) for c in rows["labels"][i]] for i in test])

    with np.load(E07 / "artifacts/probs_D423.npz", allow_pickle=False) as z:
        mask = z["split_id"] == "arcc"
        rec_keys = list(zip(z["dataset_id"][mask], z["split"][mask], z["record_index"][mask].astype(int)))
        rec = z["probabilities"][mask].astype(np.float64)
        rec_models = list(z["model_names"])
    if [tuple(map(str, k[:2])) + (int(k[2]),) for k in rec_keys] != keys:
        raise SystemExit("recorded ARC rows are not in the export's test-row order")
    if rec_models != doc["models"]:
        raise SystemExit("candidate order differs between the export and the recorded probabilities")

    router = load_router(args.device, args.model_dir)
    if list(router.models) != rec_models:
        raise SystemExit("candidate order of the released router differs from the recorded one")
    t0 = time.time()
    out = router.predict_batch(prompts, batch_size=args.batch_size, policy="raw")
    secs = time.time() - t0
    p = np.array([[d["probabilities"][m] for m in rec_models] for d in out], dtype=np.float64)
    route_new, route_rec = p.argmax(axis=1), rec.argmax(axis=1)
    rows_idx = np.arange(len(test))
    acc_new = labels[rows_idx, route_new].mean()
    acc_rec = labels[rows_idx, route_rec].mean()
    gaps = np.sort(rec, axis=1)[:, -1] - np.sort(rec, axis=1)[:, -2]
    changed = route_new != route_rec
    result = {
        "checkpoint": "Yahya308/Mini-Intelligence @ 89aab85dd0a906c2c42399237786451fffc2afdb (E07-A, run arcc)",
        "device": str(router.device), "precision": router.precision, "seconds": round(secs, 1), "n": len(test),
        "max_abs_prob_diff": float(np.abs(p - rec).max()), "mean_abs_prob_diff": float(np.abs(p - rec).mean()),
        "route_agreement": float(1 - changed.mean()), "routes_changed": int(changed.sum()),
        "recorded_top2_gap_on_changed_rows": [float(g) for g in gaps[changed]],
        "accuracy_recomputed_pct": round(100 * acc_new, 2), "accuracy_recorded_routes_pct": round(100 * acc_rec, 2),
        "manuscript_accuracy_pct": 94.03,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "recorded_top2_gap_on_changed_rows"}, indent=1))
    ok = result["accuracy_recorded_routes_pct"] == 94.03 and result["route_agreement"] >= 0.99
    print("Level 2 ARC-Challenge check:", "PASSED" if ok else "CHECK THE DIFFERENCES ABOVE", f"(written {args.out})")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
