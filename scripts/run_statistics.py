"""Level 1: re-run every stored paired bootstrap interval (2,000 resamples, seed 0) from the per-query records.

Usage: python scripts/run_statistics.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mirepro.cli import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main(["statistics", *sys.argv[1:]]))
