"""Level 1 in one command: verify, re-run the statistics, regenerate tables, figures and result CSV files.

CPU only, no network, no benchmark download, no model. Typical run time: 3-6 minutes on a laptop CPU.

Usage: python scripts/reproduce_level1.py
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mirepro.cli import main  # noqa: E402

if __name__ == "__main__":
    t0 = time.time()
    codes = {}
    for step in ("verify", "statistics", "tables", "figures", "export"):
        print(f"\n=== {step} " + "=" * (60 - len(step)), flush=True)
        codes[step] = main([step])
    print("\n=== summary " + "=" * 52)
    for step, code in codes.items():
        print(f"{step:11s} {'OK' if code == 0 else 'FAILED'}")
    print(f"total {time.time() - t0:.0f} s")
    sys.exit(max(codes.values()))
