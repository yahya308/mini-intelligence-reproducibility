"""Run provenance for E06 scripts: git state at start and hashes of the thesis code a process imported."""

import subprocess
import sys
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path

EXPERIMENT = Path(__file__).resolve().parent
THESIS = EXPERIMENT.parents[1]
REPO_ROOT = THESIS.parent


def git_state():
    """Commit and working-tree state; call before any input is read."""

    def git(*args):
        try:
            return subprocess.check_output(["git", *args], cwd=REPO_ROOT, text=True, encoding="utf-8",
                                           stderr=subprocess.DEVNULL)
        except (OSError, subprocess.CalledProcessError):
            return None

    commit = git("rev-parse", "HEAD")
    status = git("status", "--porcelain", "--untracked-files=all")
    lines = None if status is None else status.splitlines()
    return {
        "commit": None if commit is None else commit.strip(),
        "dirty": None if lines is None else any(not line.startswith("??") for line in lines),
        "dirty_scope": "tracked files only, captured at start; untracked paths are listed separately",
        "tracked_changes": None if lines is None else [line for line in lines if not line.startswith("??")],
        "untracked": None if lines is None else [line[3:] for line in lines if line.startswith("??")],
    }


def start_record(script):
    return {"script": script, "started_utc": datetime.now(timezone.utc).isoformat(), "git": git_state(),
            "python": sys.version.split()[0], "python_executable": sys.executable}


def loaded_sources():
    """SHA-256 of every thesis .py file imported by this process, keyed by repository path."""
    hashes = {}
    for module in list(sys.modules.values()):
        name = getattr(module, "__file__", None)
        # Some extension packages report a bare relative name (e.g. "_ops.py"); those are not thesis files.
        if not isinstance(name, str) or not Path(name).is_absolute():
            continue
        path = Path(name).resolve()
        if path.suffix == ".py" and path.is_relative_to(THESIS) and path.is_file():
            hashes[path.relative_to(REPO_ROOT).as_posix()] = sha256(path.read_bytes()).hexdigest()
    return dict(sorted(hashes.items()))
