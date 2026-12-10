"""Report which reproduction levels the current environment supports (no installation, no network).

Usage: python scripts/setup/check_environment.py
"""

import importlib
import platform
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

LEVELS = {
    "Level 1 (CPU results verification)": ["numpy", "pandas", "yaml", "matplotlib"],
    "Level 2 (inference with the released checkpoint)": ["torch", "transformers", "safetensors", "huggingface_hub"],
    "Level 3 (training, baselines)": ["torch", "transformers", "laya", "sklearn", "tokenizers", "loguru"],
}


def version(mod):
    try:
        m = importlib.import_module(mod)
        return getattr(m, "__version__", "installed")
    except Exception:  # noqa: BLE001
        return None


def main() -> int:
    print(f"Python {sys.version.split()[0]} on {platform.system()} {platform.machine()}")
    for level, mods in LEVELS.items():
        found = {m: version(m) for m in mods}
        missing = [m for m, v in found.items() if v is None]
        status = "ready" if not missing else "missing: " + ", ".join(missing)
        print(f"\n{level}: {status}")
        for m, v in found.items():
            print(f"  {m:16s} {v or '-'}")
    cuda = None
    if version("torch"):
        import torch
        cuda = torch.cuda.is_available()
        print(f"\nCUDA available: {cuda}" + (f" ({torch.cuda.get_device_name(0)})" if cuda else ""))
    bench = ROOT / "data/llmrouterbench/bench"
    print(f"\nBenchmark data (Level 2/3): {'present' if bench.exists() else 'absent'} at {bench.relative_to(ROOT)}"
          " (python scripts/data/prepare_benchmark.py)")
    sub = ROOT / "external/LLMRouterBench/baselines"
    print(f"LLMRouterBench code submodule: {'present' if sub.exists() else 'absent'} "
          "(git submodule update --init external/LLMRouterBench)")
    print(f"git: {'found' if shutil.which('git') else 'not found'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
