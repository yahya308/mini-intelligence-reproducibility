"""Verify the archived V2 tables from released predictions and probabilities without fitting."""

import argparse
import csv
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import pandas as pd

SCRIPT = Path(__file__).resolve().parent
REPO = SCRIPT.parents[2]
RECORDED = REPO / "results/applied_intelligence_v2"
CACHE = REPO / "data/applied_intelligence_v2"


def check_archive():
    with (RECORDED / "SHA256.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if sha256((RECORDED / row["file"]).read_bytes()).hexdigest() != row["sha256"]:
                raise ValueError("Archived output differs from its SHA-256: " + row["file"])


def verify(output):
    check_archive()
    files = sorted(RECORDED.glob("*.csv"))
    names = [p.name for p in files if p.name != "SHA256.csv"]
    names.append("per_query.csv.gz")
    subprocess.run([sys.executable, "-B", "-X", "utf8", str(SCRIPT / "analyze.py"), "--repo", str(REPO),
                    "--cached-dir", str(CACHE), "--out", str(output)], check=True)
    for name in names:
        reference = pd.read_csv(RECORDED / name)
        calculated = pd.read_csv(output / name)
        try:
            pd.testing.assert_frame_equal(reference, calculated, rtol=1e-9, atol=1e-9)
        except AssertionError as error:
            raise ValueError(f"Verification failed for {name}") from error
    print(f"{len(names) - 1} tables and {len(calculated):,} paired per-query records verified.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Optional directory for regenerated tables")
    args = parser.parse_args()
    if args.out is None:
        with TemporaryDirectory(prefix="applied-intelligence-v2-") as directory:
            verify(Path(directory))
    else:
        verify(args.out)
