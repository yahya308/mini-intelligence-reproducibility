"""Level 1: regenerate the result figures (figures/) from the per-query records.

Usage: python scripts/generate_figures.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mirepro.cli import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main(["figures", *sys.argv[1:]]))
