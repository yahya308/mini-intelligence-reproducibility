"""Download (or reuse) the pinned LLMRouterBench release and extract it where the experiment code expects it.

Source  : https://huggingface.co/datasets/NPULH/LLMRouterBench (MIT), revision b95870f9e60c589e82f7972c91ffa8de9ca89f85
Archive : bench-release.tar.gz, 1,283,503,080 bytes,
          SHA-256 b79f8cde1a6f029c2efa663a3a3b6f7748defb22341fe59f328cebef6648c8f1 (equal to the copy used in the study)
Target  : data/llmrouterbench/bench/<dataset>/<split>/<model>/*.json   (= the archive's "bench-release/" folder)

Afterwards the 320 files read by the experiments (16 datasets x 20 candidates) are checked against
data/manifests/llmrouterbench_files_used.csv. Nothing from the benchmark is ever committed (data/ is ignored by Git).
The code part of LLMRouterBench is a Git submodule: ``git submodule update --init external/LLMRouterBench``.

Usage:
    python scripts/data/prepare_benchmark.py --download            # ~1.3 GB download, ~6.6 GB extracted
    python scripts/data/prepare_benchmark.py --archive PATH        # reuse an existing copy of the archive
    python scripts/data/prepare_benchmark.py --check-only          # only verify an existing extraction
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import shutil
import sys
import tarfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REVISION = "b95870f9e60c589e82f7972c91ffa8de9ca89f85"
URL = f"https://huggingface.co/datasets/NPULH/LLMRouterBench/resolve/{REVISION}/bench-release.tar.gz"
SHA256 = "b79f8cde1a6f029c2efa663a3a3b6f7748defb22341fe59f328cebef6648c8f1"
SIZE = 1_283_503_080
DEST = ROOT / "data" / "llmrouterbench"
MANIFEST = ROOT / "data" / "manifests" / "llmrouterbench_files_used.csv"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def download(target: Path) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".part")
    print(f"downloading {URL}\n  -> {target} ({SIZE / 1e9:.2f} GB)")
    with urllib.request.urlopen(URL) as resp, open(tmp, "wb") as fh:  # noqa: S310 (fixed https URL)
        done = 0
        while chunk := resp.read(1 << 22):
            fh.write(chunk)
            done += len(chunk)
            print(f"\r  {done / SIZE:6.1%}", end="", flush=True)
    print()
    tmp.replace(target)
    return target


def extract(archive: Path) -> None:
    bench = DEST / "bench"
    if bench.exists():
        raise SystemExit(f"{bench} already exists; remove it first or use --check-only")
    DEST.mkdir(parents=True, exist_ok=True)
    print(f"extracting {archive.name} -> {bench.relative_to(ROOT)}")
    with tarfile.open(archive, "r:gz") as tar:
        members = []
        for m in tar.getmembers():
            parts = Path(m.name).parts
            if not parts or parts[0] != "bench-release" or ".." in parts or Path(m.name).is_absolute():
                raise SystemExit(f"unexpected archive member {m.name!r}")
            if not (m.isfile() or m.isdir()):
                raise SystemExit(f"refusing non-regular archive member {m.name!r}")
            m.name = "/".join(("bench", *parts[1:]))
            members.append(m)
        tar.extractall(DEST, members=members, filter="data")


def check() -> int:
    if not MANIFEST.exists():
        raise SystemExit(f"missing {MANIFEST}")
    with open(MANIFEST, encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    bad = missing = 0
    for r in rows:
        p = DEST / r["path"]
        if not p.exists():
            missing += 1
        elif p.stat().st_size != int(r["bytes"]) or sha256(p) != r["sha256"]:
            bad += 1
            print("  MISMATCH", r["path"])
    print(f"{len(rows) - bad - missing}/{len(rows)} benchmark files used by the experiments match the manifest "
          f"({missing} missing, {bad} different)")
    return 0 if not bad and not missing else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--download", action="store_true", help="download the pinned archive from Hugging Face")
    g.add_argument("--archive", type=Path, help="path of an existing bench-release.tar.gz")
    g.add_argument("--check-only", action="store_true", help="verify an existing extraction")
    ap.add_argument("--keep-archive", action="store_true", help="keep the downloaded archive in data/downloads/")
    args = ap.parse_args()
    if args.check_only:
        return check()
    archive = args.archive or download(ROOT / "data" / "downloads" / "bench-release.tar.gz")
    print(f"checking SHA-256 of {archive} ...")
    digest = sha256(archive)
    if digest != SHA256:
        raise SystemExit(f"SHA-256 mismatch: {digest} (expected {SHA256}); not the archive used in the study")
    print("  OK, identical to the archive used in the study")
    extract(archive)
    code = check()
    if args.download and not args.keep_archive:
        shutil.rmtree(ROOT / "data" / "downloads", ignore_errors=True)
    if not (ROOT / "external/LLMRouterBench/baselines").exists():
        print("next: git submodule update --init external/LLMRouterBench   (benchmark code, commit c77cb05)")
    return code


if __name__ == "__main__":
    sys.exit(main())
