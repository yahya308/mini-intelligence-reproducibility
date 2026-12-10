"""Level 3 data check: rebuild the study's input file from the benchmark and compare it with the recorded hash.

Runs the original E07 exporter (thesis/experiments/07_deep_finetune_long_context/export_inputs.py), which loads the
benchmark with LLMRouterBench's own loader (submodule external/LLMRouterBench, commit c77cb05), applies the official
split (split_by_dataset_then_prompt, train ratio 0.7, seeds 42, 999, 2024, 2025, 3407), E06's inner 85/15 partition
and the LiveCodeBench / ARC-Challenge transfer partitions, and checks everything against E06's recorded hashes. The
exported JSON must have the SHA-256 recorded in results/inputs_manifest.json (724f578e...). If it does, the local
benchmark copy, the splits and the partitions are those of the study.

From the export it then recomputes the four manuscript numbers that need the prompts (they are skipped by
scripts/verify_results.py) and the corpus counts:
  records (11,481) and distinct prompts within datasets (11,467); LiveCodeBench rows in the seed-42 fitting and
  validation partitions (622 / 116); seed-42 validation rows that fall into the other splits' test sets (343-390);
  equality of the 20-candidate outcome matrix with the published one (thesis/experiments/01_strict_zero_shot/...).

The export contains benchmark prompt text and is written to a temporary folder outside the repository by default.

Usage (Level 3 environment, benchmark prepared):
    python -X utf8 scripts/data/verify_benchmark.py [--keep PATH]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import lzma
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
E07 = ROOT / "thesis/experiments/07_deep_finetune_long_context"
REFERENCE = json.loads((E07 / "results/inputs_manifest.json").read_text(encoding="utf-8"))


def preflight() -> None:
    problems = []
    if not (ROOT / "data/llmrouterbench/bench").exists():
        problems.append("benchmark data missing: python scripts/data/prepare_benchmark.py --download")
    if not (ROOT / "external/LLMRouterBench/baselines/data_loader.py").exists():
        problems.append("LLMRouterBench code missing: git submodule update --init external/LLMRouterBench")
    if not sys.flags.utf8_mode:
        problems.append("run with UTF-8 mode: python -X utf8 scripts/data/verify_benchmark.py")
    if not (ROOT / "thesis/experiments/03_benchmark_informed/artifacts/e03_laya_types.csv").exists():
        problems.append("the original scripts read uncompressed artifacts: python scripts/setup/restore_compressed.py")
    if problems:
        raise SystemExit("cannot run the Level 3 data check:\n  - " + "\n  - ".join(problems))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--keep", type=Path, help="keep the exported input file at this path (contains prompt text)")
    args = ap.parse_args()
    preflight()
    with tempfile.TemporaryDirectory(prefix="mirepro_inputs_") as tmp:
        out = Path(args.keep) if args.keep else Path(tmp) / "e07_inputs.json.xz"
        manifest = Path(tmp) / "inputs_manifest.json"
        cmd = [sys.executable, "-X", "utf8", str(E07 / "export_inputs.py"), "--out", str(out), "--manifest",
               str(manifest), "--allow-dirty"]
        print("running the original exporter:", " ".join(Path(c).name if i == 1 else c for i, c in enumerate(cmd[1:], 1)))
        subprocess.run(cmd, check=True, cwd=ROOT)
        text = lzma.decompress(out.read_bytes())
        doc = json.loads(text)
    got = hashlib.sha256(text).hexdigest()
    ok = got == REFERENCE["json_sha256"]
    print(f"\ninput JSON SHA-256 {got}\nrecorded           {REFERENCE['json_sha256']}  -> {'IDENTICAL' if ok else 'DIFFERENT'}")

    rows = doc["rows"]
    n = len(rows["dataset_id"])
    ds = rows["dataset_id"]
    bench15 = [i for i in range(n) if ds[i] != "arcc"]
    distinct = len({(ds[i], rows["prompt"][i]) for i in bench15})
    sp = doc["splits"]
    lcb42 = {k: sum(ds[i] == "livecodebench" for i in sp["42"][k]) for k in ("fit", "valid")}
    val42 = set(sp["42"]["valid"])
    overlap = {s: len(val42 & set(sp[s]["test"])) for s in ("999", "2024", "2025", "3407")}
    results = {
        "records (15 datasets)": (len(bench15), 11481), "ARC-Challenge records": (n - len(bench15), 1172),
        "distinct prompts within datasets": (distinct, 11467),
        "LiveCodeBench rows in seed-42 fitting partition": (lcb42["fit"], 622),
        "LiveCodeBench rows in seed-42 validation partition": (lcb42["valid"], 116),
        "seed-42 validation rows in other test sets (min)": (min(overlap.values()), 343),
        "seed-42 validation rows in other test sets (max)": (max(overlap.values()), 390),
    }
    # outcome matrix vs the published E01 table
    sys.path.insert(0, str(ROOT / "src"))
    from mirepro import records as R
    pub = R.outcome_matrix().set_index(R.KEY)[doc["models"]].astype(int)
    exp = {(ds[i], rows["split"][i], rows["record_index"][i]): rows["labels"][i] for i in bench15}
    same = all("".join(map(str, pub.loc[k].tolist())) == v for k, v in exp.items()) and len(exp) == len(pub)
    results["outcome matrix = published E01 matrix"] = (same, True)
    bad = 0
    for name, (value, expected) in results.items():
        flag = "OK " if value == expected else "DIFF"
        bad += value != expected
        print(f"[{flag}] {name}: {value} (manuscript / record: {expected})")
    return 0 if ok and not bad else 1


if __name__ == "__main__":
    sys.exit(main())
