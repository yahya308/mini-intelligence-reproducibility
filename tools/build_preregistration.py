"""Export the internal preregistration records of the study from the private repository's Git history.

The protocols were committed to the authors' private development repository *before* the corresponding test
evaluations. This public repository was created later (December 2026); it does not pre-date any experiment. This
script copies, for each protocol or amendment commit:

* the protocol document exactly as it existed at that commit (``<name>@<short sha>.md``), and
* the diff that the commit introduced to that document (``<id>.patch``; author e-mail lines are not included),

and writes ``preregistration/MANIFEST.json`` with the commit hash, parent, author and committer timestamps, the Git blob
id and SHA-256 of every original file, and the first later commit that added results (ordering evidence).

The only change applied to the copied text is the mechanical replacement of local machine paths and cloud-account
identifiers by placeholders (same rules as ``tools/build_snapshot.py``); every replacement is counted in the manifest
and the SHA-256 of the unmodified original is kept, so a reader with access to the private history can check that
nothing else differs. Git timestamps are recorded locally by Git; they are not certified by a third party.

Usage (run once by the authors):

    MASK_USER=... MASK_WORKSPACE=... MASK_CLOUD_WORKSPACE=... python -X utf8 tools/build_preregistration.py --source <private repo> --out .
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

from build_snapshot import redact

E03 = "thesis/experiments/03_benchmark_informed"
E05 = "thesis/experiments/05_difficulty_routing"
E06 = "thesis/experiments/06_model_success_prediction"
E07 = "thesis/experiments/07_deep_finetune_long_context"
E08 = "thesis/experiments/08_baseline_routers"

RECORDS = [
    # id, experiment, kind, commit, files, first results commit, English description
    ("E03-design", "E03", "exploratory-design", "2de3095", [f"{E03}/e03_design.py"], "c260942",
     "Exploratory stage. The E03 main variant (ideas 1+2+3) and its arms were fixed in code before execution; "
     "E01-E04 were not preregistered."),
    ("E05-protocol", "E05", "protocol", "b646624", [f"{E05}/README.md"], "44f3ef6",
     "Difficulty routing protocol: arms A-D, primary contrast D-A (Sample-Avg), TF-IDF kNN baselines, "
     "LiveCodeBench hold-out."),
    ("E06-protocol", "E06", "protocol", "e93a66b", [f"{E06}/README.md"], "6418b42",
     "Success-prediction head: E06-A frozen encoder vs E06-B rank-8 LoRA on the last MLP output projection; primary "
     "contrast B-A; fallback threshold grid; LiveCodeBench and ARC-Challenge transfer."),
    ("E06-amendment-1", "E06", "amendment", "de1d528", [f"{E06}/README.md"], "6418b42",
     "Dated pre-training amendment: Laya package 0.4.37 / model revision e333cb7 (byte-identical model files) "
     "instead of the protocol's revision 7b928d8; implementation choices the protocol did not specify."),
    ("E07-protocol", "E07", "protocol", "30aaf59", [f"{E07}/README.md", f"{E07}/CALISMA_GUNLUGU.md"], "7913c3c",
     "2x2 design {frozen, deep} x {423-token, full view}: arms F423, Ffull, D423, Dfull; contrasts C1-C5; "
     "3-of-5 robustness rule; learning-rate stage 0 on seed-42 validation only; release-candidate rule "
     "(lowest mean validation BCE)."),
    ("E07-amendment-1", "E07", "amendment", "e888310", [f"{E07}/README.md"], "7913c3c",
     "Pre-run audit fixes (method and contrasts unchanged) and the private transfer of the input file."),
    ("E07-amendment-2", "E07", "amendment", "cef2a94", [f"{E07}/README.md"], "7913c3c",
     "Pre-run record of the tests and smoke tests after the audit fixes."),
    ("E07-amendment-3", "E07", "amendment", "fe76c2e", [f"{E07}/README.md"], "7913c3c",
     "Hardware and deep-arm decision box filled before any real run: full fine-tuning, NVIDIA L40S on Modal, bf16 "
     "autocast with fp32 master weights, gradient-checkpoint threshold 2048, checkpoint kept for the ARC run."),
    ("E07AB-protocol", "E07-A/E07-B", "protocol", "27e7dd7", [f"{E07}/README.md"], "dae4bbc",
     "Preregistered after the E07 2x2 results were known but before any blend was computed: E07-A := D423; "
     "E07-B := E07-A blended with TF-IDF kNN, weight chosen on inner validation; primary contrast B-A."),
    ("E08-protocol", "E08", "protocol", "780e0e0", [f"{E08}/README.md", f"{E08}/CALISMA_GUNLUGU.md"], "69f2fee",
     "Re-run of Avengers, EmbedLLM, GraphRouter: replication arm (published selection, tolerance 1.0 point "
     "Dataset-Avg) and fair arm (E07-A partitions, validation-only selection); controls gte-kNN and gte + head; "
     "primary metric Dataset-Avg; RouterDC and MODEL-SAT not re-run."),
    ("E08-amendment-1", "E08", "amendment", "cabfaa4", [f"{E08}/README.md", f"{E08}/CALISMA_GUNLUGU.md"], "69f2fee",
     "Değişiklik 1 (27-28 Nov 2026), before any real run: exact (bit-identical) fast EmbedLLM evaluator, parallel "
     "Modal runner, four cuts (GraphRouter constant-task ablation, EmbedLLM d=3584 replication, seed-42 repeats "
     "replaced by a 300-epoch determinism check, fair-arm transfer runs of EmbedLLM/GraphRouter), budget cap 20 USD."),
    ("E08-amendment-2", "E08", "amendment", "eca70a7", [f"{E08}/README.md", f"{E08}/CALISMA_GUNLUGU.md"], "69f2fee",
     "Değişiklik 2 (4 Dec 2026), before the phase-1 runs: budget cap raised to 24 USD; NVIDIA L4 for both routers."),
]


def git(source: Path, *args: str) -> bytes:
    return subprocess.run(["git", "-C", str(source), *args], check=True, capture_output=True).stdout


def info(source: Path, commit: str) -> dict:
    fmt = "%H%x00%P%x00%aI%x00%cI%x00%s"
    full, parents, adate, cdate, subject = git(source, "log", "-1", f"--format={fmt}", commit).decode().split("\0")
    return {"commit": full, "parent": parents.split()[0] if parents else None, "author_date": adate,
            "committer_date": cdate, "subject": subject.strip()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    root = args.out / "preregistration"
    for sub in ("protocols", "amendments"):
        if (root / sub).exists():
            shutil.rmtree(root / sub)
    manifest = []
    for rid, exp, kind, commit, files, results_commit, desc in RECORDS:
        meta = info(args.source, commit)
        res = info(args.source, results_commit)
        assert meta["committer_date"] < res["committer_date"], (rid, "protocol must precede results")
        folder = root / ("amendments" if kind == "amendment" else "protocols") / rid
        folder.mkdir(parents=True, exist_ok=True)
        entry = {"id": rid, "experiment": exp, "kind": kind, **meta, "description": desc,
                 "first_results_commit": res["commit"], "first_results_committer_date": res["committer_date"],
                 "first_results_subject": res["subject"], "files": []}
        patch = git(args.source, "diff", f"{meta['commit']}^", meta["commit"], "--", *files).decode("utf-8")
        patch_red, patch_counts = redact(patch)
        (folder / f"{rid}.patch").write_text(patch_red, encoding="utf-8", newline="\n")
        for path in files:
            blob = git(args.source, "rev-parse", f"{meta['commit']}:{path}").decode().strip()
            data = git(args.source, "cat-file", "blob", blob)
            text, counts = redact(data.decode("utf-8"))
            name = f"{Path(path).stem}@{meta['commit'][:7]}{Path(path).suffix}"
            out = text.encode("utf-8")
            (folder / name).write_bytes(out)
            entry["files"].append({
                "source_path": path, "release_file": (folder / name).relative_to(args.out).as_posix(),
                "git_blob": blob, "source_sha256": hashlib.sha256(data).hexdigest(),
                "release_sha256": hashlib.sha256(out).hexdigest(), "redactions": counts,
            })
        entry["patch_file"] = (folder / f"{rid}.patch").relative_to(args.out).as_posix()
        entry["patch_redactions"] = patch_counts
        manifest.append(entry)
        print(f"{rid:16s} {meta['commit'][:7]} {meta['committer_date']}  results {res['commit'][:7]} "
              f"{res['committer_date']}  files={len(files)} redactions={sum(sum(f['redactions'].values()) for f in entry['files'])}")

    with open(root / "MANIFEST.json", "w", encoding="utf-8", newline="\n") as fh:
        json.dump({"source_repository": "private development repository of the authors (not public)",
                   "note": ("Timestamps are Git author/committer dates recorded locally; they are not certified by "
                            "a third party. This public repository was created after all experiments."),
                   "records": manifest}, fh, indent=1, ensure_ascii=False)
        fh.write("\n")


if __name__ == "__main__":
    main()
