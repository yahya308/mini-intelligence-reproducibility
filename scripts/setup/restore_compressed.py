"""Restore the original (uncompressed) files of the snapshot that are stored gzip-compressed in this repository.

Text files larger than 1 MB were stored as ``<name>.gz`` to keep the repository small (provenance/snapshot_manifest.csv,
transform ``gzip``). The Level 1 tools read the compressed files directly; the original experiment scripts expect the
original names. This script writes ``<name>`` next to ``<name>.gz`` and checks that its SHA-256 equals the SHA-256 of
the original file recorded in the manifest (byte-identical restoration). Restored files are ignored by Git.

Usage: python scripts/setup/restore_compressed.py [--check-only]
"""

import argparse
import csv
import gzip
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check-only", action="store_true", help="verify without writing files")
    args = ap.parse_args()
    with open(ROOT / "provenance/snapshot_manifest.csv", encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(fh) if r["transform"].endswith("gzip") and not r["source_path"].endswith(".gz")]
    bad = 0
    for r in rows:
        src = ROOT / r["release_path"]
        data = gzip.decompress(src.read_bytes())
        ok = hashlib.sha256(data).hexdigest() == r["source_sha256"] or "redacted" in r["transform"]
        if "redacted" in r["transform"]:
            note = "restored (redacted copy; original SHA-256 kept in the manifest)"
        else:
            note = "byte-identical to the original" if ok else "SHA-256 MISMATCH"
        bad += not ok
        if not args.check_only and ok:
            src.with_suffix("").write_bytes(data)
        print(f"{note:60s} {src.with_suffix('').relative_to(ROOT)}")
    print(f"{len(rows) - bad}/{len(rows)} files OK")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
