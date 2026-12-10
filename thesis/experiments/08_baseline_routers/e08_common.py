"""E08 shared infrastructure: paths, the E07 input context, provenance, hashing, atomic IO, the laptop GPU lock.

E08 reuses E07 by importing its modules unchanged: ``pipeline`` (hashing, atomic writes, Git provenance through E06's
``provenance``) and ``datasource`` (the E06 query universe, outcomes and the seven runs' fit/validation/test indices,
verified against E06's recorded hashes). E08 module names never coincide with an E05/E06/E07 module name or with a
top-level name of ``external/LLMRouterBench``.
"""

import os
import sys
import tempfile
import time
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

EXPERIMENT = Path(__file__).resolve().parent
EXPERIMENTS = EXPERIMENT.parent
E07 = EXPERIMENTS / "07_deep_finetune_long_context"
THESIS = EXPERIMENTS.parent
REPO_ROOT = THESIS.parent
BENCH = REPO_ROOT / "external" / "LLMRouterBench"
if str(E07) not in sys.path:
    sys.path.insert(0, str(E07))
if str(THESIS) not in sys.path:
    sys.path.append(str(THESIS))  # thesis/shared (E05 bench_inputs inserts it too)

import pipeline as e07_pipeline  # noqa: E402  (E07 pipeline.py; puts E06 on sys.path)

if E07.name not in (e07_pipeline.__file__ or ""):
    raise ImportError(f"Imported the wrong pipeline module: {e07_pipeline.__file__}")

from pipeline import (OFFICIAL, SPLIT_ORDER, _atomic, array_sha256, file_sha256, index_sha256,  # noqa: E402
                      jsonable, read_json, save_npz, stable_hash, text_sha256, utc_now, write_json)
from provenance import git_state, loaded_sources, start_record  # noqa: E402  (E06 provenance.py)

INPUTS = E07 / "inputs" / "e07_inputs.json.xz"
INPUTS_MANIFEST = E07 / "results" / "inputs_manifest.json"
E07_ROUTES = E07 / "artifacts" / "routes.csv.gz"
E07_PROBS = E07 / "artifacts" / "probs_D423.npz"
E07_PROBS_MANIFEST = E07 / "results" / "probs_D423.json"
E07_EVAL_INFO = E07 / "results" / "run_info_eval.json"
DESCRIPTIONS = EXPERIMENT / "graphrouter_descriptions.yaml"
TEXTS = EXPERIMENT / "inputs" / "e08_texts.jsonl.xz"
COSTS = EXPERIMENT / "inputs" / "e08_costs.npz"
SUBMODULE_COMMIT = "c77cb0506949d8f959e97967d2fefca0e8ff1b05"
GPU_LOCK = Path(tempfile.gettempdir()) / "gpu_heavy.lock"
# tiktoken's cl100k_base (Avengers' router and the benchmark's EmbeddingGenerator ask for it; nothing is tokenized
# with it in E08). tiktoken caches the file under sha1(url); E08 keeps a copy in .cache/tiktoken so that no stage
# ever downloads it (offline laptop, Modal containers).
TIKTOKEN_URL = "https://openaipublic.blob.core.windows.net/encodings/cl100k_base.tiktoken"
TIKTOKEN_FILE = "9b5ad71b2ce5302211f9c61530b329a4922fc6a4"  # sha1 of TIKTOKEN_URL
TIKTOKEN_SHA256 = "223921b76ee99bde995b7ff738513eef100fb51d18c93597a113bcffe865b2a7"  # cl100k_base, tiktoken's own check
TIKTOKEN_DIR = EXPERIMENT / ".cache" / "tiktoken"
LOCK_OWNER = "e08-baseline-routers"
EMBED_DIM = 3584


@dataclass(frozen=True)
class Paths:
    """Output layout. The real pipeline writes into the experiment folder; the smoke test into a temp folder."""

    root: Path

    @property
    def results(self):
        return self.root / "results"

    @property
    def artifacts(self):
        return self.root / "artifacts"

    @property
    def cache(self):
        return self.root / ".cache"

    @property
    def work(self):
        return self.root / ".cache" / "work"

    def run_record(self, method, label):
        return self.results / "runs" / method / f"{label}.json"

    def run_outputs(self, method, label):
        return self.cache / "runs" / method / f"{label}.npz"

    def selection(self, method):
        return self.results / "selection" / f"{method}.json"

    def embeddings(self, name):
        return self.cache / "embeddings" / name

    def relative(self, path):
        try:
            return Path(path).relative_to(self.root).as_posix()
        except ValueError:
            return str(path)


REAL = Paths(EXPERIMENT)


def log(message):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {message}", flush=True)


# ------------------------------------------------------------------------------------------------- inputs

def load_inputs(path=INPUTS):
    """E07's input context from the private export file, checked against E07's input manifest and E06's records."""
    from datasource import load_context  # E07

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing (gitignored, private): see E07 README 'Girdi dosyası'")
    ctx = load_context(str(path))
    manifest = read_json(INPUTS_MANIFEST)
    if ctx.source["json_sha256"] != manifest["json_sha256"]:
        raise ValueError(f"Input JSON SHA-256 {ctx.source['json_sha256']} differs from E07's manifest "
                         f"{manifest['json_sha256']}")
    ctx.source["e07_manifest_json_sha256"] = manifest["json_sha256"]
    ctx.source["xz_sha256_matches_manifest"] = ctx.source["file_sha256"] == manifest["file_sha256"]
    return ctx


def submodule_state():
    import subprocess

    def git(*args):
        try:
            return subprocess.check_output(["git", "-C", str(BENCH), *args], text=True, encoding="utf-8",
                                           stderr=subprocess.DEVNULL).strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    status = git("status", "--porcelain", "--untracked-files=all")
    return dict(commit=git("rev-parse", "HEAD"), expected=SUBMODULE_COMMIT,
                clean=None if status is None else status == "", status=None if status is None else status.splitlines())


def begin_stage(name, require_clean=True):
    """Provenance record read before any input. Main stages refuse a dirty tree or a modified benchmark submodule."""
    record = start_record(f"run_e08.py --stage {name}")
    record["submodule"] = submodule_state()
    if require_clean:
        if record["git"]["dirty"] is not False:
            raise RuntimeError(f"Refusing to run stage '{name}': the Git tree has tracked changes or Git is "
                               f"unavailable ({record['git'].get('tracked_changes')}). Commit first.")
        sub = record["submodule"]
        if sub["commit"] != SUBMODULE_COMMIT or sub["clean"] is not True:
            raise RuntimeError(f"Refusing to run stage '{name}': external/LLMRouterBench is not the clean "
                               f"{SUBMODULE_COMMIT[:7]} checkout ({sub})")
    return record


def finish_stage(paths, name, record, **fields):
    record.update(fields)
    record.update(finished_utc=utc_now(), loaded_source_sha256=loaded_sources(), versions=versions())
    write_json(paths.results / f"run_info_{name}.json", record)
    return record


def versions():
    from importlib import metadata

    out = {}
    for name in ("numpy", "pandas", "scikit-learn", "scipy", "torch", "torch_geometric", "loguru", "tiktoken",
                 "datasets", "PyYAML"):
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = None
    out["python"] = sys.version.split()[0]
    try:
        import torch

        out["torch_cuda"] = torch.version.cuda
        out["gpu"] = torch.cuda.get_device_name() if torch.cuda.is_available() else None
    except ImportError:
        pass
    try:
        from threadpoolctl import threadpool_info

        out["threadpools"] = [{k: p.get(k) for k in ("internal_api", "num_threads", "version")}
                              for p in threadpool_info()]
    except ImportError:
        pass
    return out


# ------------------------------------------------------------------------------------------------- hashing

# Files whose content defines a run (data preparation, the benchmark's algorithm code, selection rules). Their
# SHA-256 (line endings normalized) enters every run's configuration hash, so a finished run is reused only if none
# changed. run_e08.py is included (Değişiklik 1, audit S4): its stage functions hold the masking, the selection
# rules and the prompt-to-record mapping. Not listed: scoring_e08.py (reads finished outputs), the Modal launcher
# and remote worker (orchestration; the remote side verifies the commit's files), embed_modal.py (its output is
# checked by the embedding manifest) and the tests.
RUN_SOURCES = (
    EXPERIMENT / "e08_common.py", EXPERIMENT / "bench_bridge.py", EXPERIMENT / "embeddings.py",
    EXPERIMENT / "avengers_wrap.py", EXPERIMENT / "embedllm_wrap.py", EXPERIMENT / "embedllm_fast.py",
    EXPERIMENT / "graphrouter_wrap.py", EXPERIMENT / "controls.py", EXPERIMENT / "bench_costs.py",
    EXPERIMENT / "run_e08.py", EXPERIMENT / "graphrouter_descriptions.yaml",
    E07 / "pipeline.py", E07 / "datasource.py",
    EXPERIMENTS / "06_model_success_prediction" / "train.py", EXPERIMENTS / "06_model_success_prediction" / "model.py",
    EXPERIMENTS / "06_model_success_prediction" / "data.py",
    BENCH / "baselines" / "schema.py", BENCH / "baselines" / "adaptors" / "common.py",
    BENCH / "baselines" / "adaptors" / "avengerspro_adaptor.py", BENCH / "baselines" / "adaptors" / "embedllm_adaptor.py",
    BENCH / "baselines" / "adaptors" / "graphrouter_adaptor.py",
    BENCH / "baselines" / "AvengersPro" / "simple_cluster_router.py", BENCH / "baselines" / "AvengersPro" / "config.py",
    BENCH / "baselines" / "EmbedLLM" / "algorithm" / "mf.py",
    BENCH / "baselines" / "GraphRouter" / "model" / "graph_nn.py",
    BENCH / "baselines" / "GraphRouter" / "model" / "multi_task_graph_router.py",
    BENCH / "generators" / "generator.py",
)


def source_hashes(files=RUN_SOURCES):
    return {Path(f).relative_to(REPO_ROOT).as_posix(): text_sha256(f) for f in files}


# ------------------------------------------------------------------------------------------------- GPU lock

def _lock_text(purpose):
    stamp = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
    return f"{LOCK_OWNER} pid={os.getpid()} since={stamp} purpose={purpose}\n"


def pid_alive(pid):
    """Is a process with this pid running (Windows and Linux)? psutil when available, else the OS call."""
    if pid <= 0:
        return False
    try:
        import psutil

        if not psutil.pid_exists(pid):
            return False
        try:
            return psutil.Process(pid).status() != psutil.STATUS_ZOMBIE
        except psutil.Error:
            return False
    except ImportError:
        pass
    if os.name == "nt":
        import ctypes

        handle = ctypes.windll.kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        code = ctypes.c_ulong()
        try:
            ok = ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(code))
            return bool(ok) and code.value == 259  # STILL_ACTIVE
        finally:
            ctypes.windll.kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def lock_pid(text):
    for part in text.split():
        if part.startswith("pid="):
            try:
                return int(part[4:])
            except ValueError:
                return None
    return None


@contextmanager
def heavy_lock(purpose, path=GPU_LOCK, poll=30.0, logger=log):
    """The laptop-wide "one heavy GPU/large-RAM job" lock: exclusive creation, owner and time inside, poll every
    ``poll`` seconds while somebody else holds it, removed (only if still ours) when the job ends.

    A lock whose ``pid=`` process is no longer running (e.g. after a power-off or a killed job) is stale and is
    removed, whoever wrote it. A lock without a readable pid is never removed automatically: delete the file by hand
    (PowerShell ``Remove-Item $env:TEMP/gpu_heavy.lock``) after checking that its owner is really gone."""
    path = Path(path)
    announced = False
    while True:
        try:
            with open(path, "x", encoding="utf-8") as stream:
                text = _lock_text(purpose)
                stream.write(text)
            break
        except FileExistsError:
            try:
                holder = path.read_text(encoding="utf-8", errors="replace").strip()
            except OSError:
                holder = "?"
            pid = lock_pid(holder)
            if pid is not None and pid != os.getpid() and not pid_alive(pid):
                logger(f"removing stale lock {path} (pid {pid} is not running): {holder}")
                try:
                    if path.read_text(encoding="utf-8", errors="replace").strip() == holder:
                        path.unlink()
                except OSError:
                    pass
                continue
            if not announced:
                hint = "" if pid is not None else " (no pid: delete the file by hand if its owner is gone)"
                logger(f"waiting for {path} (held by: {holder}){hint}; polling every {poll:.0f} s")
                announced = True
            time.sleep(poll)
    try:
        yield text
    finally:
        try:
            if path.read_text(encoding="utf-8", errors="replace") == text:
                path.unlink()
        except OSError:
            pass


# ------------------------------------------------------------------------------------------------- misc

def ensure_tiktoken_cache(target_dir=TIKTOKEN_DIR, sources=None):
    """Make cl100k_base available offline: copy it from tiktoken's default cache (``%TEMP%/data-gym-cache``) into
    ``target_dir`` if needed, check its SHA-256 and point ``TIKTOKEN_CACHE_DIR`` there. Never downloads. Returns
    the path or None (then the file must be fetched once on wifi)."""
    import hashlib
    import shutil

    target_dir = Path(target_dir)
    target = target_dir / TIKTOKEN_FILE
    candidates = [target, *(Path(s) / TIKTOKEN_FILE for s in (sources or [
        os.environ.get("TIKTOKEN_CACHE_DIR") or "", os.environ.get("DATA_GYM_CACHE_DIR") or "",
        Path(tempfile.gettempdir()) / "data-gym-cache"]) if str(s))]
    for path in candidates:
        if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == TIKTOKEN_SHA256:
            if path != target:
                target_dir.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, target)
            os.environ["TIKTOKEN_CACHE_DIR"] = str(target_dir)
            return target
    return None


def official_and_transfer(labels=None):
    return [s for s in SPLIT_ORDER if labels is None or s in labels]


def dataset_avg(values, datasets):
    from shared.metrics import dataset_avg as _dataset_avg

    return _dataset_avg(np.asarray(values, dtype=float), np.asarray(datasets))


__all__ = ["EXPERIMENT", "E07", "THESIS", "REPO_ROOT", "BENCH", "Paths", "REAL", "OFFICIAL", "SPLIT_ORDER",
           "load_inputs", "begin_stage", "finish_stage", "heavy_lock", "source_hashes", "stable_hash",
           "file_sha256", "array_sha256", "index_sha256", "write_json", "read_json", "save_npz", "_atomic", "jsonable",
           "utc_now", "git_state", "log", "versions"]
