"""Level 1: integrity, internal consistency and every number printed in the manuscript, recomputed on CPU.

Usage: python scripts/verify_results.py [--verbose]
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mirepro.cli import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main(["verify", *sys.argv[1:]]))
