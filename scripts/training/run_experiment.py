"""Level 3: run one step of an original experiment pipeline, after checking that its prerequisites are present.

The steps and their commands are read from configs/experiments/*.yaml; the commands are the authors' original
scripts under thesis/experiments/ (unchanged). This wrapper adds only pre-flight checks with clear messages: benchmark
data, LLMRouterBench submodule, restored artifacts, required Python packages, GPU and the prompt-bearing input files.
It never starts anything on a cloud account. The cloud launchers of E07 and E08 (Modal) are documented in
thesis/experiments/07_deep_finetune_long_context/CLOUD.md and thesis/experiments/08_baseline_routers/README.md.

Usage:
    python scripts/training/run_experiment.py --list
    python scripts/training/run_experiment.py e07 deep423 [--dry-run] [-- extra arguments for the original script]
    python scripts/training/run_experiment.py e08 fair-avengers
Note: the original pipelines refuse to write into a Git tree with tracked changes (provenance rule); commit or stash
local edits first, or run them on a clean checkout.
"""

from __future__ import annotations

import argparse
import importlib.util
import shlex
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = {"e01-e04": "e01_e04_exploratory.yaml", "e05": "e05.yaml", "e06": "e06.yaml", "e07": "e07.yaml",
           "e07b": "e07b.yaml", "e08": "e08.yaml"}

CHECKS = {
    "benchmark": (lambda: (ROOT / "data/llmrouterbench/bench").exists(),
                  "benchmark data missing -> python scripts/data/prepare_benchmark.py --download"),
    "submodule": (lambda: (ROOT / "external/LLMRouterBench/baselines/data_loader.py").exists(),
                  "LLMRouterBench code missing -> GIT_LFS_SKIP_SMUDGE=1 git submodule update --init external/LLMRouterBench"),
    "restored_artifacts": (lambda: (ROOT / "thesis/experiments/03_benchmark_informed/artifacts/e03_laya_types.csv").exists(),
                           "compressed artifacts not restored -> python scripts/setup/restore_compressed.py"),
    "laya_old": (lambda: _version("laya", "0.3.20"), "needs laya==0.3.20 (old environment; see docs/REPRODUCTION_GUIDE.md)"),
    "laya_new": (lambda: _version("laya", "0.4.37"),
                 "needs laya 0.4.37 (pip install -r requirements-training.txt)"),
    "e08_env": (lambda: all(importlib.util.find_spec(m) for m in ("torch", "sklearn", "loguru")),
                "needs the E08 environment (thesis/experiments/08_baseline_routers/results/env_e08_pip_freeze.txt)"),
    "embeddings": (lambda: (ROOT / "thesis/experiments/08_baseline_routers/.cache/embeddings/primary").exists(),
                   "gte-Qwen2-7B-instruct embeddings missing (~181 MB, not published) -> compute them with "
                   "thesis/experiments/08_baseline_routers/embed_modal.py (cloud) and import with step embed-import"),
    "e07_cache": (lambda: (ROOT / "thesis/experiments/07_deep_finetune_long_context/.cache/runs").exists(),
                  "E07 per-run probabilities missing (.cache/runs) -> run the E07 steps frozen, deep423 and deepfull first"),
    "gpu": (lambda: _cuda(), "a CUDA GPU is required for this step"),
}


def _version(mod: str, want: str) -> bool:
    try:
        from importlib.metadata import version
        return version(mod) == want
    except Exception:  # noqa: BLE001
        return False


def _cuda() -> bool:
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:  # noqa: BLE001
        return False


def load(name: str) -> dict:
    return yaml.safe_load((ROOT / "configs/experiments" / CONFIGS[name]).read_text(encoding="utf-8"))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("experiment", nargs="?", choices=sorted(CONFIGS))
    ap.add_argument("step", nargs="?")
    ap.add_argument("--list", action="store_true", help="list experiments and steps")
    ap.add_argument("--dry-run", action="store_true", help="only run the checks and print the command")
    argv = sys.argv[1:]
    extra = argv[argv.index("--") + 1:] if "--" in argv else []
    args = ap.parse_args(argv[:argv.index("--")] if "--" in argv else argv)
    args.extra = extra

    if args.list or not args.experiment:
        for name in sorted(CONFIGS):
            cfg = load(name)
            print(f"\n{name}: {cfg.get('title', name)}")
            for s in cfg.get("steps", []):
                tags = [s.get("device", "cpu")] + (["transfer"] if s.get("transfer") else [])
                print(f"  {s['name']:22s} [{', '.join(tags)}]  {s['command']}")
        return 0

    cfg = load(args.experiment)
    steps = {s["name"]: s for s in cfg.get("steps", [])}
    if args.step not in steps:
        raise SystemExit(f"unknown step {args.step!r} for {args.experiment}; choose from: {', '.join(steps)}")
    step = steps[args.step]
    needs = list(cfg.get("needs", [])) + list(step.get("needs_extra", []))
    if step.get("device") == "gpu" and "gpu" not in needs:
        needs.append("gpu")
    problems = [msg for key in needs if key in CHECKS and not CHECKS[key][0]() for msg in [CHECKS[key][1]]]
    if step.get("vram_gb"):
        problems_note = f"(the authors used an NVIDIA L40S 48 GB; full fine-tuning needs about {step['vram_gb']} GB VRAM)"
    else:
        problems_note = ""
    command = [sys.executable, "-X", "utf8", *shlex.split(step["command"]), *args.extra]
    print("command:", " ".join(command[1:]), problems_note)
    if problems:
        print("\ncannot start this step; missing prerequisites:")
        for p in problems:
            print("  -", p)
        print("\nSee docs/REPRODUCTION_GUIDE.md (Level 3) and docs/COMPUTE_REQUIREMENTS.md.")
        return 2
    if args.dry_run:
        print("pre-flight checks passed (dry run, nothing started)")
        return 0
    return subprocess.run(command, cwd=ROOT).returncode


if __name__ == "__main__":
    sys.exit(main())
