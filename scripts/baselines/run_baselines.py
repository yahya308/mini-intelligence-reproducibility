"""Level 3: re-run the E08 baselines (Avengers, EmbedLLM, GraphRouter) and controls through the original E08 code.

This is a thin alias of ``scripts/training/run_experiment.py e08 <step>`` (same pre-flight checks). The replication arm
reproduces the published selection rules (including test-set checkpoint selection where the benchmark code uses it);
the fair arm uses E07-A's fitting/validation/test partitions and validation-only selection.

RouterDC and MODEL-SAT were NOT re-run in this study (cost); only their published values are cited.

Usage:
    python scripts/baselines/run_baselines.py --list
    python scripts/baselines/run_baselines.py fair-avengers [--dry-run]
Without the gte-Qwen2-7B-instruct embeddings (not published; ~30 GB model, GPU needed) only the CPU steps
'tests', 'texts', 'costs' and, after the runs, 'eval' can start.
"""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

if __name__ == "__main__":
    argv = sys.argv[1:]
    if not argv or argv[0] == "--list":
        argv = ["--list"]
    else:
        argv = ["e08", *argv]
    sys.exit(subprocess.run([sys.executable, str(ROOT / "scripts/training/run_experiment.py"), *argv]).returncode)
