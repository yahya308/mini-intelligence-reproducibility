"""Configuration files parse and every repository path cited in the configs and docs exists."""
import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
TICK = chr(96)  # backtick
TOP = "thesis|scripts|src|configs|results|tables|figures|preregistration|provenance|data|docs|tests"
# Paths created by the documented set-up steps (benchmark download, Level 2 outputs); absent in a fresh clone.
CREATED_BY_SETUP = ("data/llmrouterbench", "data/downloads", "outputs")
PATH_RE = re.compile(TICK + r"((?:" + TOP + r")/[^" + TICK + r"*<>{} ]+)" + TICK)


def test_yaml_files_parse():
    for f in (ROOT / "configs").rglob("*.yaml"):
        yaml.safe_load(f.read_text(encoding="utf-8"))


def test_step_commands_exist():
    for f in (ROOT / "configs/experiments").glob("e*.yaml"):
        cfg = yaml.safe_load(f.read_text(encoding="utf-8"))
        for step in cfg.get("steps", []):
            script = step["command"].split()[0]
            assert (ROOT / script).exists(), f"{f.name}: {script}"


def test_paths_in_docs_exist():
    """Every repository path written in backticks in README.md and docs/ exists (or exists as <path>.gz)."""
    missing = []
    for doc in [ROOT / "README.md", *(ROOT / "docs").glob("*.md")]:
        if not doc.exists():
            continue
        for path in PATH_RE.findall(doc.read_text(encoding="utf-8")):
            p = path.rstrip("/.,:;)")
            if p.startswith(CREATED_BY_SETUP):
                continue
            candidates = [ROOT / p, ROOT / (p + ".gz")]
            # short paths in per-experiment tables are relative to an experiment folder
            candidates += [d / q for d in (ROOT / "thesis/experiments").iterdir() for q in (p, p + ".gz")]
            if not any(c.exists() for c in candidates):
                missing.append(f"{doc.name}: {p}")
    assert not missing, missing
