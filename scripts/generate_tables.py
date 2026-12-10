"""Level 1: regenerate the result tables (tables/) from the per-query records.

Usage: python scripts/generate_tables.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mirepro.cli import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main(["tables", *sys.argv[1:]]))
