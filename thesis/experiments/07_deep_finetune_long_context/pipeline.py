"""E07 shared infrastructure: paths, access to the E06/E05 modules, provenance guard, hashing, atomic IO, GPU setup.

E07 reuses E06 by importing its modules unchanged (data, encoder, model, train, evaluate, provenance). E07 module
names never coincide with an E06 or E05 module name, so putting the E06 folder on sys.path is unambiguous.
"""

import hashlib
import json
import os
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

EXPERIMENT = Path(__file__).resolve().parent
EXPERIMENTS = EXPERIMENT.parent
E06 = EXPERIMENTS / "06_model_success_prediction"
E05 = EXPERIMENTS / "05_difficulty_routing"
THESIS = EXPERIMENTS.parent
REPO_ROOT = THESIS.parent
if str(E06) not in sys.path:
    sys.path.insert(0, str(E06))

from provenance import git_state, loaded_sources, start_record  # noqa: E402  (E06 provenance.py)

MiB = 2 ** 20
VRAM_MARGIN_MIB = 150
ARMS = ("F423", "Ffull", "D423", "Dfull")
ARM_VIEW = {"F423": "423", "Ffull": "full", "D423": "423", "Dfull": "full"}
SPLIT_ORDER = ("42", "999", "2024", "2025", "3407", "livecodebench", "arcc")
OFFICIAL = SPLIT_ORDER[:5]
LR_SELECTION_SPLIT = "42"
# Files whose content defines how a run is trained, selected, saved or turned into probabilities. Their SHA-256
# (line endings normalized) enters every run's configuration hash, so a finished output is reused only if none of
# them changed. Not listed: run.py (orchestration only: stage order, rows of the smoke subset, file locations,
# skipping), scoring.py (reads finished probabilities), export_inputs.py (its output is checked against E06's
# recorded hashes on every load) and the tests.
TRAIN_SOURCES = (
    EXPERIMENT / "pipeline.py", EXPERIMENT / "datasource.py", EXPERIMENT / "views.py", EXPERIMENT / "deep_model.py",
    EXPERIMENT / "bucketing.py", EXPERIMENT / "deep_train.py", EXPERIMENT / "frozen_arms.py", EXPERIMENT / "recipe.py",
    E06 / "data.py", E06 / "encoder.py", E06 / "model.py", E06 / "train.py",
    E05 / "input_design.py", E05 / "bench_inputs.py", THESIS / "shared" / "benchmark.py",
)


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
    def checkpoints(self):
        return self.root / "artifacts" / "checkpoints"

    @property
    def logs(self):
        return self.root / "logs"

    def run_record(self, arm, label):
        return self.results / "runs" / arm / f"{label}.json"

    def run_outputs(self, arm, label):
        return self.cache / "runs" / arm / f"{label}.npz"

    def checkpoint(self, arm, label):
        return self.checkpoints / arm / f"{label}.pt"

    def lr_record(self, lr):
        return self.results / "lr_selection" / f"D423_{LR_SELECTION_SPLIT}_lr{lr:.0e}.json"

    def lr_outputs(self, lr):
        return self.cache / "lr_selection" / f"D423_{LR_SELECTION_SPLIT}_lr{lr:.0e}.npz"

    def lr_checkpoint(self, lr):
        return self.checkpoints / "lr_selection" / f"D423_{LR_SELECTION_SPLIT}_lr{lr:.0e}.pt"

    def relative(self, path):
        path = Path(path)
        try:
            return path.relative_to(self.root).as_posix()
        except ValueError:
            return str(path)


REAL = Paths(EXPERIMENT)


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def file_sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def index_sha256(indices):
    """Same definition as E06 train.index_hash."""
    return hashlib.sha256(np.asarray(indices, dtype="<i8").tobytes()).hexdigest()


def array_sha256(array):
    array = np.ascontiguousarray(array)
    digest = hashlib.sha256(str(array.dtype).encode() + str(array.shape).encode())
    digest.update(array.tobytes())
    return digest.hexdigest()


def jsonable(value):
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return jsonable(value.tolist())
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, Path):
        return value.as_posix()
    return value


def stable_hash(value):
    text = json.dumps(jsonable(value), sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


CRLF, LF = bytes([13, 10]), bytes([10])


def text_sha256(path):
    """SHA-256 of a text file with CRLF normalized to LF: Git (core.autocrlf) may rewrite line endings on checkout
    and a Linux clone has LF, neither of which changes the code."""
    return hashlib.sha256(Path(path).read_bytes().replace(CRLF, LF)).hexdigest()


def source_hashes(files=TRAIN_SOURCES):
    return {Path(f).relative_to(REPO_ROOT).as_posix(): text_sha256(f) for f in files}


def _atomic(path, writer):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        writer(tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def write_json(path, obj):
    text = json.dumps(jsonable(obj), indent=2, allow_nan=False) + "\n"
    _atomic(path, lambda tmp: tmp.write_text(text, encoding="utf-8"))


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_npz(path, compressed=True, **arrays):
    def writer(tmp):
        with tmp.open("wb") as stream:
            (np.savez_compressed if compressed else np.savez)(stream, **arrays)
    _atomic(path, writer)


def torch_save(path, payload):
    import torch

    _atomic(path, lambda tmp: torch.save(payload, tmp))


def begin_stage(name, require_clean):
    """Provenance record read before any input. Main stages refuse to run on a dirty tree (tracked changes)."""
    record = start_record(f"run.py --stage {name}")
    if require_clean and record["git"]["dirty"] is not False:
        raise RuntimeError(f"Refusing to run stage '{name}': the Git tree has tracked changes or Git is unavailable "
                           f"({record['git'].get('tracked_changes')}). Commit first.")
    return record


def setup_torch(vram_cap="auto", deterministic=True):
    """E06 settings plus an optional VRAM cap (``auto``: the free memory measured at start minus a small margin;
    ``none``; or a number of GiB) so an overflow raises out-of-memory instead of spilling into shared memory."""
    import torch

    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        raise RuntimeError("CUBLAS_WORKSPACE_CONFIG=:4096:8 must be set before CUDA starts (run.py sets it)")
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(deterministic)
    torch.backends.cudnn.benchmark = False
    if not torch.cuda.is_available():
        raise RuntimeError("E07 GPU stages require CUDA")
    free, total = torch.cuda.mem_get_info()
    if vram_cap == "auto":
        cap, rule = max(free - VRAM_MARGIN_MIB * MiB, 512 * MiB), f"free VRAM at start minus {VRAM_MARGIN_MIB} MiB"
    elif vram_cap in (None, "none"):
        cap, rule = None, "no cap"
    else:
        cap, rule = min(int(float(vram_cap) * 2 ** 30), total), f"{vram_cap} GiB (command line)"
    if cap is not None:
        torch.cuda.set_per_process_memory_fraction(cap / total)
    props = torch.cuda.get_device_properties(0)
    return dict(deterministic=deterministic, cublas_workspace_config=os.environ["CUBLAS_WORKSPACE_CONFIG"],
                float32_matmul_precision="highest", torch_threads=torch.get_num_threads(),
                gpu=torch.cuda.get_device_name(), gpu_capability=f"{props.major}.{props.minor}",
                bf16_supported=native_bf16((props.major, props.minor),
                                           torch.cuda.is_bf16_supported(including_emulation=False)),
                vram_total_bytes=total, vram_free_at_start_bytes=free, allocator_cap_bytes=cap,
                allocator_cap_rule=rule, torch_cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                sdpa=sdpa_probe())


def native_bf16(capability, reported):
    """bf16 only on GPUs with native support (compute capability >= 8.0); sm_75 (T4) emulates it."""
    return bool(reported) and tuple(capability) >= (8, 0)


def sdpa_probe():
    """SDPA backend PyTorch selects for E07-shaped attention (bf16/fp16, padded boolean mask or none, with and
    without gradients) under the current deterministic setting, and which backends are enabled."""
    import torch
    from torch.nn.attention import SDPBackend

    out = dict(flash_enabled=torch.backends.cuda.flash_sdp_enabled(),
               mem_efficient_enabled=torch.backends.cuda.mem_efficient_sdp_enabled(),
               math_enabled=torch.backends.cuda.math_sdp_enabled(),
               cudnn_enabled=torch.backends.cuda.cudnn_sdp_enabled(), selected={})
    for dtype in (torch.bfloat16, torch.float16):
        for grad in (False, True):
            q = torch.randn(2, 16, 256, 64, device="cuda", dtype=dtype, requires_grad=grad)
            mask = torch.ones(2, 1, 256, 256, device="cuda", dtype=torch.bool)
            mask[1, :, :, 200:] = False
            key = str(dtype).split(".")[-1] + ("_train" if grad else "_eval")
            try:
                out["selected"][key + "_masked"] = SDPBackend(torch._fused_sdp_choice(q, q, q, mask, 0.0, False)).name
                out["selected"][key + "_unmasked"] = SDPBackend(torch._fused_sdp_choice(q, q, q, None, 0.0, False)).name
            except Exception as error:  # noqa: BLE001 (informational probe; never fatal)
                out["selected"][key] = f"probe failed: {type(error).__name__}: {error}"[:200]
    return out


def recorded_hardware(paths):
    """(file, gpu, amp, deep variant, gc token threshold) of every finished E07 output under ``paths``."""
    found = []
    patterns = ["runs/*/*.json", "lr_selection/*.json", "features_*_info.json", "lr_selection.json"]
    for pattern in patterns:
        for path in sorted(paths.results.glob(pattern)):
            doc = read_json(path)
            found.append((paths.relative(path), doc.get("gpu"), doc.get("amp"), doc.get("deep_variant"),
                          doc.get("gc_tokens")))
    return found


def check_consistency(paths, gpu, amp, deep=None, gc_tokens=None):
    """All four arms of one 2x2 come from one GPU type (exact device name) and one precision; stage 0 and the deep
    arms share one variant and one gradient-checkpointing threshold (--gc-tokens)."""
    problems = []
    for name, other_gpu, other_amp, other_deep, other_gc in recorded_hardware(paths):
        if other_gpu is not None and other_gpu != gpu:
            problems.append(f"{name}: GPU {other_gpu}")
        if other_amp is not None and other_amp != amp:
            problems.append(f"{name}: precision {other_amp}")
        if deep is not None and other_deep is not None and other_deep != deep:
            problems.append(f"{name}: deep variant {other_deep}")
        if gc_tokens is not None and other_gc is not None and int(other_gc) != int(gc_tokens):
            problems.append(f"{name}: --gc-tokens {other_gc}")
    if problems:
        raise RuntimeError(f"Refusing to mix GPU/precision/variant/--gc-tokens in one 2x2 (current: {gpu}, {amp}, "
                           f"{deep}, {gc_tokens}); use another --out folder. Conflicts: {problems[:5]}")


def versions():
    from importlib import metadata

    import torch
    import transformers

    names = ("numpy", "pandas", "scikit-learn", "torch", "transformers", "laya")
    out = {name: metadata.version(name) for name in names}
    out.update(torch_cuda=torch.version.cuda, python=sys.version.split()[0])
    out["transformers_module"] = transformers.__version__
    return out


def finish_stage(paths, name, record, **fields):
    record.update(fields)
    record.update(finished_utc=utc_now(), loaded_source_sha256=loaded_sources())
    write_json(paths.results / f"run_info_{name}.json", record)
    return record


__all__ = ["EXPERIMENT", "E05", "E06", "THESIS", "REPO_ROOT", "Paths", "REAL", "ARMS", "ARM_VIEW", "SPLIT_ORDER",
           "OFFICIAL", "LR_SELECTION_SPLIT", "TRAIN_SOURCES", "git_state", "loaded_sources"]
