"""Build the `thesis/` snapshot of this repository from the private development repository.

This script documents exactly how the public snapshot was produced. It reads committed blobs (never the working
tree) of the private repository at one pinned commit, applies the selection rules below, and writes:

* ``thesis/...``                       selected files, original relative paths preserved;
* ``provenance/snapshot_manifest.csv`` one row per published file (source path, source commit, Git blob id,
                                       SHA-256 of the original bytes, SHA-256 of the published bytes, transform);
* ``provenance/excluded_files.csv``    every tracked file under ``thesis/`` that was NOT published, with the reason;
* ``provenance/cloud_cost_summary.json`` aggregated cloud cost (the raw billing exports are not published).

Transforms (all mechanical, all recorded per file):

* ``verbatim``          bytes unchanged;
* ``redacted``          local machine paths and cloud-account identifiers replaced by placeholders (rules below);
                        nothing else is changed; the SHA-256 of the original bytes is kept in the manifest;
* ``gzip``              text file larger than 1 MB stored as ``<name>.gz`` (gzip level 9, mtime 0); decompressing it
                        restores the original bytes exactly (``scripts/setup/restore_compressed.py`` checks this);
* ``redacted+gzip`` / ``redacted+xz`` / ``redacted+gz-log``: the combinations above.

Usage (the authors ran this once; a reader does not need it):

    MASK_USER=... MASK_WORKSPACE=... MASK_CLOUD_WORKSPACE=... python -X utf8 tools/build_snapshot.py --source <private repo> --commit <sha> --out .
"""

from __future__ import annotations

import argparse
import csv
import fnmatch
import gzip
import hashlib
import io
import json
import lzma
import re
import shutil
import subprocess
from collections import defaultdict
from decimal import Decimal
from pathlib import Path

# ----------------------------------------------------------------------------------------------------------------------
# Selection rules
# ----------------------------------------------------------------------------------------------------------------------

INCLUDE = [
    "thesis/EXPERIMENTS.md",
    "thesis/config/*",
    "thesis/environment/*",
    "thesis/shared/*",
    "thesis/tools/*",
    "thesis/notes/LLMROUTERBENCH_KARSILASTIRILABILIRLIK.md",
    "thesis/notes/llmrouterbench_table11_check.json",
    "thesis/experiments/01_strict_zero_shot/*",
    "thesis/experiments/02_profile_assisted_zero_shot/*",
    "thesis/experiments/03_benchmark_informed/*",
    "thesis/experiments/04_top_k_category_routing/*",
    "thesis/experiments/05_difficulty_routing/*",
    "thesis/experiments/06_model_success_prediction/*",
    "thesis/experiments/07_deep_finetune_long_context/*",
    "thesis/experiments/08_baseline_routers/*",
]

# (pattern, reason). Checked before INCLUDE.
EXCLUDE = [
    ("thesis/DASHBOARD_FIZIBILITE.md", "feasibility study for a local demo dashboard; not part of the study"),
    ("thesis/notes/context_aware_routing.md", "early design note, not used by any reported experiment"),
    ("thesis/experiments/00_exploration/*", "pre-study exploration (MATH-500 only); not reported in the paper"),
    ("thesis/tools/build_math500_matrix.py", "builds the excluded 00_exploration matrix only"),
    ("*.docx", "Word export of a Markdown report that is published (duplicate)"),
    ("thesis/experiments/06_model_success_prediction/artifacts/checkpoints/*",
     "E06 LoRA/head checkpoints (8.5 MB, pickle format); SHA-256 listed here; available from the authors on request; "
     "the ARC-transfer arm-B weights are public as Mini Intelligence v1.0.0"),
    ("*modal_billing_*.json", "raw cloud billing export (account data); aggregated in provenance/cloud_cost_summary.json"),
    ("*/logs/eval/billing_*.json", "raw cloud billing export (account data); aggregated in provenance/cloud_cost_summary.json"),
    ("*/logs/launch/billing_*.json", "raw cloud billing export (account data); aggregated in provenance/cloud_cost_summary.json"),
]

BILLING_PATTERNS = ["*modal_billing_*.json", "*/logs/eval/billing_*.json", "*/logs/launch/billing_*.json"]

TEXT_SUFFIXES = {".md", ".py", ".json", ".csv", ".txt", ".log", ".yaml", ".yml", ".sh", ".gitignore", ".toml", ".ps1"}
COMPRESS_ABOVE = 1_000_000  # bytes; text files above this are stored gzip-compressed

# ----------------------------------------------------------------------------------------------------------------------
# Redaction rules (applied to text only, in order). Placeholders are documented in provenance/README.md.
# The machine-specific values are read from the environment so that they are not published themselves:
#   MASK_USER             Windows user-profile folder name (C:\Users\<MASK_USER>)
#   MASK_WORKSPACE        folder on the Desktop that contained the private repository
#   MASK_CLOUD_WORKSPACE  cloud (Modal) workspace / profile name
# ----------------------------------------------------------------------------------------------------------------------

_SEP = r"(?:\\\\|\\|/)"  # one path separator: JSON-escaped backslash, backslash or slash
REDACTIONS: list = []


def _rules() -> list:
    import os
    try:
        user = re.escape(os.environ["MASK_USER"])
        workspace = re.escape(os.environ["MASK_WORKSPACE"])
        cloud = re.escape(os.environ["MASK_CLOUD_WORKSPACE"])
    except KeyError as exc:
        raise SystemExit(f"set the environment variable {exc.args[0]} (see the comment above _rules)") from exc
    home = r"[Cc]:" + _SEP + r"Users" + _SEP + user
    return [
        ("local-workspace", re.compile(home + _SEP + r"Desktop" + _SEP + workspace, re.IGNORECASE), "<LOCAL_WORKSPACE>"),
        ("local-appdata", re.compile(home + _SEP + r"AppData" + _SEP + r"Local", re.IGNORECASE), "<LOCAL_APPDATA>"),
        ("local-home", re.compile(home + r"(?![A-Za-z0-9])", re.IGNORECASE), "<HOME>"),
        ("local-home-posix", re.compile(r"/c/Users/" + user + r"(?![A-Za-z0-9])", re.IGNORECASE), "<HOME>"),
        ("modal-workspace-url", re.compile(r"modal\.com/apps/" + cloud + "/"), "modal.com/apps/<modal-workspace>/"),
        ("modal-profile", re.compile(r"(profil(?:e)?\s+`)" + cloud + r"(`)"), r"\1<modal-profile>\2"),
    ]


def redact(text: str) -> tuple[str, dict[str, int]]:
    if not REDACTIONS:
        REDACTIONS.extend(_rules())
    counts: dict[str, int] = {}
    for name, pattern, repl in REDACTIONS:
        text, n = pattern.subn(repl, text)
        if n:
            counts[name] = n
    return text, counts


# ----------------------------------------------------------------------------------------------------------------------


def git(source: Path, *args: str) -> bytes:
    return subprocess.run(["git", "-C", str(source), *args], check=True, capture_output=True).stdout


def match(path: str, patterns) -> bool:
    return any(fnmatch.fnmatch(path, p) for p in patterns)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def is_text(path: str) -> bool:
    p = Path(path)
    return p.suffix.lower() in TEXT_SUFFIXES or p.name in {".gitignore"}


def gzip_bytes(data: bytes) -> bytes:
    buf = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=buf, compresslevel=9, mtime=0) as fh:
        fh.write(data)
    return buf.getvalue()


def transform(path: str, data: bytes):
    """Return (published relative path, published bytes, transform label, redaction counts)."""
    out_path = path
    label_parts: list[str] = []
    counts: dict[str, int] = {}

    if path.endswith((".log.gz", ".csv.gz", ".txt.gz")):
        inner = gzip.decompress(data)
        text = inner.decode("utf-8", "surrogateescape")
        red, counts = redact(text)
        if counts:
            return out_path, gzip_bytes(red.encode("utf-8", "surrogateescape")), "redacted+gzip", counts
        return out_path, data, "verbatim", counts
    if path.endswith(".log.xz"):
        inner = lzma.decompress(data)
        red, counts = redact(inner.decode("utf-8", "surrogateescape"))
        if counts:
            return out_path, lzma.compress(red.encode("utf-8", "surrogateescape"), preset=9), "redacted+xz", counts
        return out_path, data, "verbatim", counts

    if is_text(path):
        text = data.decode("utf-8", "surrogateescape")
        red, counts = redact(text)
        if counts:
            data = red.encode("utf-8", "surrogateescape")
            label_parts.append("redacted")
    if is_text(path) and len(data) > COMPRESS_ABOVE:
        data = gzip_bytes(data)
        out_path = path + ".gz"
        label_parts.append("gzip")
    return out_path, data, "+".join(label_parts) or "verbatim", counts


def billing_summary(source: Path, commit: str, paths: list[str]) -> dict:
    rows = []
    for p in paths:
        for r in json.loads(git(source, "show", f"{commit}:{p}").decode("utf-8", "surrogateescape")):
            rows.append((p, r))
    by = defaultdict(Decimal)
    for p, r in rows:
        exp = "E07" if "07_deep" in p else "E08"
        by[(exp, Path(p).name, r.get("description", ""), r.get("resource", "(not itemised)"))] += Decimal(r["cost"])
    files = defaultdict(Decimal)
    for (exp, name, desc, res), v in by.items():
        files[(exp, name, desc)] += v
    e07 = sum(v for (exp, name, desc), v in files.items() if exp == "E07")
    e08_final = sum(v for (exp, name, desc), v in files.items()
                    if exp == "E08" and name.endswith("_final.json") and desc.lower().startswith("e08"))
    return {
        "note": ("Aggregated from the raw Modal billing exports of the private repository (not published: account "
                 "data). Amounts in USD as exported by `modal billing report`. Paper values: E07 cloud cost "
                 "including set-up = sum over the E07 hourly export; E08 cloud cost = sum of the rows whose "
                 "description starts with 'e08' in the two *_final.json exports."),
        "source_commit": commit,
        "source_files": {p: sha256(git(source, "show", f"{commit}:{p}")) for p in paths},
        "e07_total_usd": str(e07),
        "e08_total_usd_final_exports": str(e08_final),
        "per_file_and_app_description_usd": [
            {"experiment": exp, "export_file": name, "app_description": desc, "usd": str(v)}
            for (exp, name, desc), v in sorted(files.items())
        ],
        "per_resource_usd": [
            {"experiment": exp, "export_file": name, "app_description": desc, "resource": res, "usd": str(v)}
            for (exp, name, desc, res), v in sorted(by.items())
        ],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True, type=Path, help="path of the private repository (read-only)")
    ap.add_argument("--commit", required=True, help="commit of the private repository to publish from")
    ap.add_argument("--out", required=True, type=Path, help="root of this repository")
    args = ap.parse_args()

    commit = git(args.source, "rev-parse", args.commit).decode().strip()
    listing = git(args.source, "ls-tree", "-r", "-z", commit, "thesis").decode("utf-8").split("\0")
    entries = []
    for item in filter(None, listing):
        meta, path = item.split("\t", 1)
        mode, kind, blob = meta.split()
        if kind == "blob":
            entries.append((path, blob))

    out_thesis = args.out / "thesis"
    if out_thesis.exists():
        shutil.rmtree(out_thesis)
    prov = args.out / "provenance"
    prov.mkdir(parents=True, exist_ok=True)

    manifest, excluded, billing = [], [], []
    for path, blob in sorted(entries):
        reason = next((r for p, r in EXCLUDE if fnmatch.fnmatch(path, p)), None)
        data = git(args.source, "cat-file", "blob", blob)
        if match(path, BILLING_PATTERNS):
            billing.append(path)
        if reason or not match(path, INCLUDE) and not any(path.startswith(p.rstrip("*")) for p in INCLUDE):
            excluded.append({"source_path": path, "git_blob": blob, "sha256": sha256(data), "bytes": len(data),
                             "reason": reason or "not selected"})
            continue
        out_rel, out_data, label, counts = transform(path, data)
        target = args.out / out_rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(out_data)
        manifest.append({
            "release_path": out_rel, "source_path": path, "source_commit": commit, "git_blob": blob,
            "source_sha256": sha256(data), "source_bytes": len(data), "release_sha256": sha256(out_data),
            "release_bytes": len(out_data), "transform": label,
            "redactions": ";".join(f"{k}={v}" for k, v in sorted(counts.items())),
        })

    with open(prov / "snapshot_manifest.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(manifest[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(manifest)
    with open(prov / "excluded_files.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(excluded[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(excluded)
    with open(prov / "cloud_cost_summary.json", "w", encoding="utf-8", newline="\n") as fh:
        json.dump(billing_summary(args.source, commit, billing), fh, indent=1, ensure_ascii=False)
        fh.write("\n")

    n_red = sum(1 for m in manifest if "redacted" in m["transform"])
    n_gz = sum(1 for m in manifest if m["transform"].endswith("gzip") and not m["source_path"].endswith(".gz"))
    print(f"commit {commit}: published {len(manifest)} files "
          f"({sum(m['release_bytes'] for m in manifest) / 1e6:.1f} MB; {n_red} redacted, {n_gz} gzip-compressed), "
          f"excluded {len(excluded)}")


if __name__ == "__main__":
    main()
