"""E07 (deep fine-tuning x long context) on Modal. Commands and the whole flow: ../CLOUD.md.

Run from the repository root with the separate modal-client venv (PYTHONIOENCODING=utf-8), e.g.:

    python  <E07>/cloud/push_source.py --commit <sha>                 # sources + private input file -> e07-src
    modal run <E07>/cloud/modal_e07.py::preflight --commit <sha>      # CPU check of the cloud checkout (cents)
    modal run <E07>/cloud/modal_e07.py::smoke --commit <sha>          # L40S, --deep full --amp bf16
    modal run --detach <E07>/cloud/modal_e07.py::plan --commit <sha> --save-checkpoint-for arcc
    python  <E07>/cloud/fetch_results.py --tag l40s_full_bf16_gc2048  # small result files only

Volumes: ``e07-src`` (Git packs, per-commit manifests, the private input file under /files/<sha256>; read-only in
containers), ``e07-hf`` (Hugging Face cache, read-only in GPU containers), ``e07-runs`` (outputs: ``/<tag>/`` is the
run.py ``--out`` root of one 2x2 with ``/<tag>/live_logs/``; ``/smoke/<tag>_<sha7>/``; ``/bench/``). One tag = one
GPU type, precision, deep variant and --gc-tokens; run.py refuses to mix them inside one ``--out`` root. The smoke
root is under /smoke/ and carries the commit, so it can never collide with a real tag folder.

Every container works on a shallow, sparse Git checkout of the pushed commit (HEAD = that commit, ``git status``
clean), so run.py's provenance check passes and run_info records the real commit.
"""

import os
from pathlib import Path

import modal

APP_NAME = "e07-laya"
SRC, HF, RUNS = "/src", "/hf", "/runs"
REPO = "/root/repo"
E07_REL = "thesis/experiments/07_deep_finetune_long_context"
INPUT_REL = f"{E07_REL}/inputs/e07_inputs.json.xz"
LAYA_ID = "convaiinnovations/laya"
LAYA_REVISION = "e333cb7c823cd1787276228260f56d02fbf5180b"  # E06 encoder.REVISION
KNN_TOKENIZER_REVISION = "7b928d828b7b0e022f929d9bd2e44165aa270148"  # E05 knn_baseline (evaluation only)
WEIGHTS_SHA256 = "891102d372688fc2a094dac56a384bc537b87c63f21f9f3dac0be2b7cbc8d86c"  # E06 encoder.WEIGHTS_SHA256
LAYA_GIT = "d1282e791d71e92f24f816ff3836e4fd1c2ded4a"
GPU_STAGES = ("frozen", "lr", "deep423", "deepfull", "smoke", "tests")
DEFAULT_GPU = "L40S"  # README decision box (20 Nov 2026)
INPUT_MANIFEST_REL = f"{E07_REL}/results/inputs_manifest.json"
# Per-attempt timeouts in hours (Modal maximum 24): about 2x the 5-epoch estimate from the benchmark
# (estimate_plan.py), so a hang cannot burn the budget. A timed-out attempt is retried (RETRIES) and resumes after
# the last finished run (run.py skips runs whose configuration hash is done).
STAGE_TIMEOUT_H = {
    "L40S": {"frozen": 1, "lr": 1.5, "deep423": 3, "deepfull": 5},
    "A100-40GB": {"frozen": 1, "lr": 1.5, "deep423": 3, "deepfull": 6},
    "A100-80GB": {"frozen": 1, "lr": 1.5, "deep423": 3, "deepfull": 6},
    "H100": {"frozen": 1, "lr": 1, "deep423": 2, "deepfull": 4},
    "L4": {"frozen": 1, "lr": 3, "deep423": 6, "deepfull": 10},
}
SHORT_STAGES_H = {"smoke": 1, "tests": 1}

# ------------------------------------------------------------------------------------------------- image
# requirements-cloud.txt; torch is installed first from the CUDA 13.0 index. Every stage compares the installed
# versions with the checked-out requirements-cloud.txt and refuses to run on a mismatch (check_requirements).
REQUIREMENTS = [
    "torch==2.14.0", "transformers==5.17.0", "tokenizers==0.23.2", "safetensors==0.8.0", "huggingface_hub==1.33.0",
    "numpy==2.5.3", "pandas==2.2.3", "scikit-learn==1.9.1", "scipy==1.18.1", "PyYAML==6.0.3",
    "vegaml==0.16.5", "cryptography==50.0.2",
    f"laya @ git+https://github.com/NandhaKishorM/laya.git@{LAYA_GIT}",
]
# Transitive dependencies pinned to the local .venv (`pip freeze`, 19.11.2026) so the image matches it; Windows-only
# packages, nvidia-* (torch pins its own Linux CUDA wheels), torch, laya, pip/setuptools left out. Constraints only
# apply to packages that get installed.
CONSTRAINTS = """aiohappyeyeballs==2.7.1 aiohttp==3.14.3 aiosignal==1.4.0 annotated-doc==0.0.5 annotated-types==0.8.0
anyio==4.15.1 attrs==26.1.0 certifi==2026.7.22 cffi==2.1.1 charset-normalizer==3.5.1 click==8.5.0 cloudpickle==3.1.2 cryptography==50.0.2
filelock==4.0.4 frozenlist==1.8.0 fsspec==2026.6.0 h11==0.16.0 hf-xet==1.6.0 httpcore==1.0.9 httpx==0.28.1
huggingface_hub==1.33.0 idna==3.20 Jinja2==3.1.6 joblib==1.6.0 markdown-it-py==4.2.0 MarkupSafe==3.0.3 mdurl==0.1.2
mpmath==1.3.0 multidict==6.9.1 narwhals==2.26.0 networkx==3.7 numpy==2.5.3 packaging==26.3 pandas==2.2.3 propcache==0.5.4
psutil==7.2.2 pycparser==3.12 pydantic==2.13.5 pydantic_core==2.46.5 Pygments==2.21.0 python-dateutil==2.9.0.post0
pytz==2026.4 PyYAML==6.0.3 regex==2026.9.10 requests==2.34.2 rich==15.0.0 safetensors==0.8.0 scikit-learn==1.9.1
scipy==1.18.1 shellingham==1.5.4 six==1.17.0 sniffio==1.3.1 sympy==1.14.0 threadpoolctl==3.7.0 tokenizers==0.23.2
tqdm==4.70.1 transformers==5.17.0 typer==0.27.2 typing-inspection==0.4.4 typing_extensions==4.16.0 tzdata==2026.4
urllib3==2.8.0 vegaml==0.16.5 xxhash==4.0.1 yarl==1.25.1 zipp==4.1.0""".split()
_CONSTRAINTS_CMD = "printf '%s\\n' " + " ".join(f"'{c}'" for c in CONSTRAINTS) + " > /root/constraints.txt"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .run_commands(_CONSTRAINTS_CMD)
    .pip_install("torch==2.14.0+cu130", index_url="https://download.pytorch.org/whl/cu130",
                 extra_index_url="https://pypi.org/simple", extra_options="-c /root/constraints.txt")
    .pip_install(*REQUIREMENTS, extra_options="-c /root/constraints.txt")
    .run_commands("python -m pip check", "python -m pip freeze --all > /root/image_pip_freeze.txt",
                  "python -c \"import torch, sys; print(sys.version, torch.__version__, torch.version.cuda)\"")
    .env({"PYTHONDONTWRITEBYTECODE": "1", "PYTHONUNBUFFERED": "1", "HF_HUB_CACHE": f"{HF}/hub",
          "HF_HUB_DISABLE_TELEMETRY": "1", "HF_HUB_DISABLE_SYMLINKS_WARNING": "1"})
)

src_vol = modal.Volume.from_name("e07-src", create_if_missing=True, version=2)
hf_vol = modal.Volume.from_name("e07-hf", create_if_missing=True, version=2)
runs_vol = modal.Volume.from_name("e07-runs", create_if_missing=True, version=2)
RO = dict(read_only=True)
GPU_VOLUMES = {SRC: src_vol.with_mount_options(**RO), HF: hf_vol.with_mount_options(**RO), RUNS: runs_vol}

app = modal.App(APP_NAME, image=image)
RETRIES = modal.Retries(max_retries=2, initial_delay=30.0, backoff_coefficient=1.0)


def gpu_slug(gpu):
    return gpu.replace("!", "").lower()


def default_tag(gpu, deep, amp, gc_tokens):
    return f"{gpu_slug(gpu)}_{deep}_{amp}_gc{gc_tokens}"


# ------------------------------------------------------------------------------------------------- container helpers

def prepare_repo(commit, dest=REPO):
    """Shallow, sparse checkout of ``commit`` from the packs on the e07-src volume; verified clean."""
    import hashlib
    import json
    import shutil
    import subprocess

    manifest_path = Path(SRC) / "commits" / f"{commit}.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"{commit} was not pushed (python push_source.py --commit {commit})")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    repo = Path(dest)
    if repo.exists():
        shutil.rmtree(repo)
    repo.mkdir(parents=True)

    def git(*args):
        return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True).stdout

    git("init", "-q")
    git("config", "core.autocrlf", "false")
    pack_dir = repo / ".git/objects/pack"
    for pack in sorted((Path(SRC) / "packs").glob("pack-*.pack")):
        shutil.copyfile(pack, pack_dir / pack.name)
        git("index-pack", str(pack_dir / pack.name))
    (repo / ".git/shallow").write_text(commit + "\n")
    git("update-ref", "--no-deref", "HEAD", commit)
    git("config", "core.sparseCheckout", "true")
    (repo / ".git/info").mkdir(exist_ok=True)
    (repo / ".git/info/sparse-checkout").write_text("".join(f"/{p}\n" for p in manifest["paths"]))
    git("read-tree", "-mu", "HEAD")
    # The input file: a tracked blob (commit 8451555) or, in the later layout, a gitignored local file uploaded to
    # /src/files/<sha256> by push_source.py and copied into place here.
    info = manifest.get("input") or dict(path=INPUT_REL, tracked=True, sha256=manifest["input_sha256"])
    target = repo / info["path"]
    if not info["tracked"]:
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(Path(SRC) / "files" / info["sha256"], target)
    manifest["input_path"] = str(target)
    head, status = git("rev-parse", "HEAD").strip(), git("status", "--porcelain", "--untracked-files=all")
    allowed = {f"?? {info['path']}"} if not info["tracked"] else set()  # only if the input is not gitignored
    unexpected = [line for line in status.splitlines() if line.strip() and line not in allowed]
    bad = [p for p, f in manifest["paths"].items()
           if hashlib.sha256((repo / p).read_bytes()).hexdigest() != f["sha256"]]
    if hashlib.sha256(target.read_bytes()).hexdigest() != info["sha256"]:
        bad.append(info["path"])
    manifest["input_check"] = check_input(repo, target)
    if head != commit or unexpected or bad or not manifest["input_check"]["json_sha256_matches"]:
        raise RuntimeError(f"Checkout check failed: HEAD {head}, status {unexpected}, differing files {bad}, "
                           f"input {manifest['input_check']}")
    return repo, manifest


def check_input(repo, path):
    """The input file against the commit's results/inputs_manifest.json: the uncompressed JSON SHA-256 is the
    reference (xz bytes may differ between liblzma versions); the xz SHA-256 is reported too."""
    import hashlib
    import json
    import lzma

    record_path = repo / INPUT_MANIFEST_REL
    if not record_path.exists():
        return dict(manifest=None, json_sha256_matches=False, note="no inputs_manifest.json in the commit")
    record = json.loads(record_path.read_text(encoding="utf-8"))
    with lzma.open(path, "rb") as stream:
        json_sha = hashlib.file_digest(stream, "sha256").hexdigest()
    with open(path, "rb") as stream:
        xz_sha = hashlib.file_digest(stream, "sha256").hexdigest()
    return dict(manifest=INPUT_MANIFEST_REL, json_sha256=json_sha,
                json_sha256_matches=json_sha == record.get("json_sha256"),
                xz_sha256=xz_sha, xz_sha256_matches=xz_sha == record.get("file_sha256"))


def check_requirements(repo):
    """Installed versions vs the checked-out requirements-cloud.txt (an out-of-date image must not run)."""
    import json
    import re
    from importlib import metadata

    problems = []
    for line in (repo / E07_REL / "requirements-cloud.txt").read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        if line.startswith("laya @"):
            commit = re.search(r"@([0-9a-f]{40})$", line).group(1)
            dist = metadata.distribution("laya")
            found = json.loads(dist.read_text("direct_url.json") or "{}").get("vcs_info", {}).get("commit_id")
            if found != commit:
                problems.append(f"laya: installed from {found}, wanted {commit}")
            continue
        name, want = line.split("==")
        have = metadata.version(name).split("+")[0]
        if have != want:
            problems.append(f"{name}: installed {have}, wanted {want}")
    return problems


def environment_report():
    import subprocess
    import sys

    import torch

    smi = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,power.limit",
                          "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    return dict(python=sys.version.split()[0], torch=str(torch.__version__), torch_cuda=str(torch.version.cuda),
                cudnn=torch.backends.cudnn.version(), nvidia_smi=smi, modal_task_id=os.environ.get("MODAL_TASK_ID"),
                modal_region=os.environ.get("MODAL_REGION"), modal_cloud=os.environ.get("MODAL_CLOUD_PROVIDER"),
                function_call_id=modal.current_function_call_id(), input_id=modal.current_input_id(),
                image_pip_freeze=Path("/root/image_pip_freeze.txt").read_text().splitlines())


# Lines run.py prints right after a run's outputs are written: commit the volume there.
FINISHED = (r"^\[(F423|Ffull|D423|Dfull)\] \S+: (best epoch|epoch \d)|^\[lr\] (chosen|\S+ lr \S+: fit)"
            r"|^\[(F423|Ffull|D423|Dfull)\] wrote|^\[frozen\] extracting")


def run_logged(cmd, cwd, env, log_path, header, commit_every_s=600):
    import collections
    import re
    import subprocess
    import time

    pattern = re.compile(FINISHED)
    tail = collections.deque(maxlen=60)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as log:
        log.write(header)
        log.flush()
        proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                encoding="utf-8", errors="replace", bufsize=1)
        last = time.monotonic()
        for line in proc.stdout:
            log.write(line)
            log.flush()
            print(line, end="", flush=True)
            tail.append(line)
            if pattern.search(line) or time.monotonic() - last > commit_every_s:
                runs_vol.commit()
                last = time.monotonic()
        code = proc.wait()
        log.write(f"### exit code {code}\n")
    runs_vol.commit()
    return code, "".join(tail)


# ------------------------------------------------------------------------------------------------- functions

@app.function(volumes={HF: hf_vol}, cpu=2.0, memory=4096, timeout=3600)
def download_model():
    """Pinned Laya snapshot (CLOUD.md allow-patterns) + the E05 kNN tokenizer, into the e07-hf volume, once."""
    import hashlib

    os.environ["HF_HUB_OFFLINE"] = "0"
    from huggingface_hub import snapshot_download

    path = Path(snapshot_download(LAYA_ID, revision=LAYA_REVISION,
                                  allow_patterns=["model.safetensors", "rl_agent_config.json", "tokenizer/*", "encoder/*"]))
    knn = Path(snapshot_download(LAYA_ID, revision=KNN_TOKENIZER_REVISION, allow_patterns=["tokenizer/tokenizer.json"]))
    with open(path / "model.safetensors", "rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != WEIGHTS_SHA256:
        raise ValueError(f"model.safetensors sha256 {digest} != {WEIGHTS_SHA256}")
    hf_vol.commit()
    files = {str(p.relative_to(path.parent.parent)): p.stat().st_size for p in [*path.rglob("*"), *knn.rglob("*")]
             if p.is_file()}
    return dict(snapshot=str(path), knn_snapshot=str(knn), weights_sha256=digest, files=files,
                symlinks=(path / "model.safetensors").is_symlink())


@app.function(gpu="A100-40GB", cpu=2.0, memory=8192, timeout=24 * 3600, retries=RETRIES, volumes=GPU_VOLUMES)
def run_stage(stage, commit, tag, deep="full", amp="bf16", gc_tokens=2048, save_checkpoint_for="", vram_cap="auto",
              extra=()):
    """One run.py stage in a fresh sparse checkout; outputs under /runs/<tag> (smoke: /runs/smoke/<tag>/out)."""
    import json
    import resource
    import sys
    import time
    from datetime import datetime, timezone

    if stage not in GPU_STAGES:
        raise ValueError(f"GPU stages only: {GPU_STAGES}")
    started = time.time()
    repo, manifest = prepare_repo(commit)
    problems = check_requirements(repo)
    if problems:
        raise RuntimeError(f"Image does not match requirements-cloud.txt at {commit}: {problems}")
    base = Path(RUNS) / ("smoke" if stage == "smoke" else "") / tag
    out, logs = (base / "out" if stage == "smoke" else base), base / "live_logs"
    e07 = repo / E07_REL
    env = dict(os.environ, HF_HUB_OFFLINE="1", CUBLAS_WORKSPACE_CONFIG=":4096:8")
    for name in [k for k in env if k.startswith("E07_")]:
        env.pop(name)
    report = dict(stage=stage, tag=tag, commit=commit, commit_subject=manifest["commit_subject"],
                  input_check=manifest["input_check"], started_utc=datetime.now(timezone.utc).isoformat(),
                  environment=environment_report())
    logs.mkdir(parents=True, exist_ok=True)
    # One JSON line per attempt (Modal call, container, GPU, image), named .log so run.py --stage logs copies it.
    attempt_file = logs / f"modal_{stage}.log"
    with open(attempt_file, "a", encoding="utf-8") as stream:
        stream.write(json.dumps(report) + "\n")
    if stage == "tests":
        env["E07_INPUTS"] = manifest["input_path"]
        code = 0
        for name in ("model", "training", "views", "stage0", "scoring", "inputs", "eval_integration",
                     "orchestration"):
            c, _ = run_logged([sys.executable, "-X", "utf8", "-B", f"test_e07_{name}.py", "-v"], e07, env,
                              logs / f"test_e07_{name}.log", f"### {report['started_utc']} commit {commit}\n")
            code = code or c
        tail = ""
    else:
        cmd = [sys.executable, "-X", "utf8", "run.py", "--stage", stage, "--deep", deep, "--amp", amp,
               "--inputs", manifest["input_path"], "--out", str(out), "--log-dir", str(logs),
               "--vram-cap", vram_cap, "--gc-tokens", str(gc_tokens)]
        if save_checkpoint_for:
            cmd += ["--save-checkpoint-for", save_checkpoint_for]
        cmd += list(extra)
        header = (f"### {report['started_utc']} commit {commit} gpu {report['environment']['nvidia_smi']} "
                  f"call {report['environment']['function_call_id']}\n### {' '.join(cmd)}\n")
        code, tail = run_logged(cmd, e07, env, logs / f"{stage}.log", header)
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    summary = dict(stage=stage, tag=tag, commit=commit, exit_code=code, seconds=time.time() - started,
                   child_max_rss_gib=usage.ru_maxrss / 2 ** 20, gpu=report["environment"]["nvidia_smi"],
                   out=str(out), log=str(logs / f"{stage}.log"))
    with open(attempt_file, "a", encoding="utf-8") as stream:
        stream.write(json.dumps(dict(finished=summary)) + "\n")
    runs_vol.commit()
    if code != 0:
        raise RuntimeError(f"{stage} failed (exit {code}); last lines:\n{tail}")
    return summary


def stage_timeout_h(stage, gpu):
    if stage in SHORT_STAGES_H:
        return SHORT_STAGES_H[stage]
    return STAGE_TIMEOUT_H.get(gpu.replace("!", ""), STAGE_TIMEOUT_H["A100-40GB"])[stage]


def stage_call(stage, gpu, timeout_h=None):
    return run_stage.with_options(gpu=gpu, timeout=int(3600 * min(24, timeout_h or stage_timeout_h(stage, gpu))))


@app.function(cpu=1.0, memory=2048, timeout=600, volumes={SRC: src_vol.with_mount_options(**RO)})
def preflight_check(commit):
    """CPU only (cents): the sparse checkout, the input-file hashes, the image versions and run.py's provenance
    check (begin_stage with a clean tree required), without a GPU."""
    import sys

    repo, manifest = prepare_repo(commit)
    sys.path.insert(0, str(repo / E07_REL))
    from pipeline import begin_stage  # puts E06 on sys.path (provenance.py)

    git = begin_stage("frozen", require_clean=True)["git"]
    return dict(commit=commit, commit_subject=manifest["commit_subject"], files=len(manifest["paths"]),
                input=manifest.get("input"), input_check=manifest["input_check"],
                requirement_problems=check_requirements(repo), git=git)


@app.function(cpu=0.25, memory=512, timeout=24 * 3600)
def plan_remote(commit, gpu, tag, deep, amp, gc_tokens, save_checkpoint_for, vram_cap, stages):
    """Remote orchestrator (survives a lost local connection): frozen || lr, then deep423 || deepfull, each stage on
    its own GPU container of the same type. Any other stage named (e.g. smoke) runs in the first phase."""
    kwargs = dict(commit=commit, tag=tag, deep=deep, amp=amp, gc_tokens=gc_tokens, vram_cap=vram_cap)
    results = {}

    def launch(stage):
        extra = dict(save_checkpoint_for=save_checkpoint_for) if stage in ("deep423", "deepfull") else {}
        print(f"launching {stage} on {gpu}", flush=True)
        return stage_call(stage, gpu).spawn(stage, **kwargs, **extra)

    first = {s: launch(s) for s in stages if s not in ("deep423", "deepfull")}
    if "lr" in first:  # the deep stages read results/lr_selection.json
        results["lr"] = first.pop("lr").get()
        print(results["lr"], flush=True)
    second = {s: launch(s) for s in ("deep423", "deepfull") if s in stages}
    for name, call in {**first, **second}.items():
        results[name] = call.get()
        print(results[name], flush=True)
    return results


@app.function(gpu="A100-40GB", cpu=2.0, memory=8192, timeout=3600, volumes=GPU_VOLUMES)
def bench_gpu(commit, seconds=120.0, gc_tokens=100000, views=("423", "full"), lr=2e-5, warmup_steps=6):
    """Steady-state full fine-tuning throughput with E07's own modules and recipe batching (seed-42 fit rows)."""
    import gc
    import json
    import resource
    import sys
    import time

    repo, manifest = prepare_repo(commit)
    problems = check_requirements(repo)
    e07 = repo / E07_REL
    os.environ.update(HF_HUB_OFFLINE="1", CUBLAS_WORKSPACE_CONFIG=":4096:8")
    os.chdir(e07)
    sys.path.insert(0, str(e07))
    import numpy as np
    import torch
    import torch.nn.functional as F

    from bucketing import eval_batches, logical_batches, micro_batches, padded_tokens
    from datasource import load_context
    from deep_model import (build_router, enable_dynamic_checkpointing, load_base_encoder, prepare_encoder,
                            restore_pretrained, set_checkpointing, trainable_state)
    from deep_train import DeepSettings, RunData, lr_factor, optimizer_groups, planned_steps, predict_logits
    from pipeline import SPLIT_ORDER, setup_torch
    from views import build_inputs, e06_headtail_hash, e06_recorded_headtail_hash, load_tokenizer, tokenize

    from pipeline import begin_stage

    # The main stages refuse a dirty or missing Git tree: show that the sparse checkout passes that check.
    provenance_check = begin_stage("frozen", require_clean=True)["git"]
    t0 = time.time()
    torch_info = setup_torch("none")
    ctx = load_context(manifest["input_path"])
    tok = load_tokenizer()
    contents = tokenize(ctx.prompts, tok)
    assert e06_headtail_hash(contents) == e06_recorded_headtail_hash()
    load_s = time.time() - t0
    t1 = time.time()
    encoder, _ = load_base_encoder("cuda")
    encoder = prepare_encoder(encoder, "full")
    enable_dynamic_checkpointing(encoder)
    model_load_s = time.time() - t1
    part = ctx.parts["42"]
    fit, valid = part["fit"], part["valid"]
    out = dict(commit=commit, gpu=torch_info["gpu"], requested_seconds_per_view=seconds, gc_tokens=gc_tokens,
               requirement_problems=problems, environment=environment_report(), torch_setup=torch_info,
               begin_stage_frozen_git=provenance_check,
               startup=dict(context_and_tokenize_s=load_s, model_load_s=model_load_s), views={}, splits={})
    n_out = len(ctx.models)
    built_views = {view: build_inputs(contents, view, tok.cls_token_id, tok.sep_token_id) for view in views}

    # Epoch workload of every split and view (CPU only): padded training tokens with the recipe's batching and
    # padded evaluation tokens (length-sorted batches of 8) for validation and test.
    def eval_padded(rows, lengths):
        rows = np.asarray(rows)
        return int(sum(len(b) * lengths[rows[b]].max() for b in eval_batches(rows, lengths, 8)))

    out["all_rows"] = {}
    for view, built in built_views.items():
        lengths = built["lengths"]
        unique = np.asarray(sorted({v: i for i, v in reversed(list(enumerate(built["views"])))}.values()))
        out["all_rows"][view] = dict(rows=len(lengths), unique_inputs=len(unique),
                                     eval_padded_tokens_unique=eval_padded(unique, lengths))
        for label in SPLIT_ORDER:
            p = ctx.parts[label]
            rng = np.random.default_rng(p["seed"])
            batches = logical_batches(p["fit"], lengths, rng, 16, 1024)
            train_padded = sum(padded_tokens(m, lengths) for b in batches for m in micro_batches(b, lengths, 2048))
            n_micro = sum(len(micro_batches(b, lengths, 2048)) for b in batches)
            over = int((lengths[p["fit"]] > 2048).sum())
            out["splits"].setdefault(label, {})[view] = dict(
                n_fit=len(p["fit"]), n_valid=len(p["valid"]), n_test=len(p["test"]), steps=len(batches),
                micro_batches=n_micro, train_padded_tokens=int(train_padded),
                train_real_tokens=int(lengths[p["fit"]].sum()), fit_rows_over_2048=over,
                valid_padded_tokens=eval_padded(p["valid"], lengths), test_padded_tokens=eval_padded(p["test"], lengths))

    for view, built in built_views.items():
        lengths = built["lengths"]
        data = RunData(built["inputs"], lengths, ctx.labels, tok.pad_token_id, "cuda")
        gc.collect()
        torch.cuda.empty_cache()
        t = time.time()
        restore_pretrained(encoder)
        restore_s = time.time() - t
        settings = DeepSettings(variant="full", encoder_lr=lr, amp="bf16", gc_token_threshold=gc_tokens)
        router = build_router(encoder, n_out, "full", "bf16", 42, "cuda")
        groups = optimizer_groups(router, settings)
        params = [p for g in groups for p in g["params"]]
        optimizer = torch.optim.AdamW([{k: v for k, v in g.items() if k != "name"} for g in groups],
                                      weight_decay=settings.weight_decay, foreach=False)
        total, warmup = planned_steps(len(fit), settings)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: lr_factor(s, warmup, total))
        router.train()
        torch.manual_seed(42)

        def step(batch, threshold):
            """One logical batch exactly as deep_train.train_deep (bf16: no scaler)."""
            counts = [0, 0, 0]
            for micro in micro_batches(batch, lengths, settings.micro_token_cap):
                tokens = padded_tokens(micro, lengths)
                checkpoint = tokens > threshold
                set_checkpointing(router.encoder, checkpoint)
                ids, mask = data.batch(micro)
                logits = router(ids, mask)
                loss = F.binary_cross_entropy_with_logits(logits, data.targets(micro), reduction="sum")
                (loss / (len(batch) * n_out)).backward()
                counts[0] += 1
                counts[1] += int(checkpoint)
                counts[2] += tokens
            set_checkpointing(router.encoder, False)
            torch.nn.utils.clip_grad_norm_(params, settings.clip, error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            return counts

        def timed(fn, *args):
            torch.cuda.synchronize()
            t = time.perf_counter()
            result = fn(*args)
            torch.cuda.synchronize()
            return time.perf_counter() - t, result

        # Worst case first (also a warm-up): the 16 longest fit rows as one logical batch, GC as configured and
        # forced on, plus the micro-batch(es) above 2048 tokens alone.
        torch.cuda.reset_peak_memory_stats()
        longest = fit[np.argsort(-lengths[fit], kind="stable")[:16]]
        worst = {}
        for name, threshold in (("configured", gc_tokens), ("gc_on_all", 0), ("configured_again", gc_tokens)):
            seconds_, counts = timed(step, longest, threshold)
            worst[name] = dict(seconds=seconds_, micro_batches=counts[0], checkpointed=counts[1], padded_tokens=counts[2])
        worst["peak_allocated_gib"] = torch.cuda.max_memory_allocated() / 2 ** 30
        worst["peak_reserved_gib"] = torch.cuda.max_memory_reserved() / 2 ** 30
        worst["longest_input_tokens"] = int(lengths[longest].max())

        rng = np.random.default_rng(42)
        batches = logical_batches(fit, lengths, rng, 16, 1024)
        for b in batches[:warmup_steps]:
            step(b, gc_tokens)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t = time.perf_counter()
        rows = steps = micro = ckpt = padded = real = 0
        k = warmup_steps
        while time.perf_counter() - t < seconds:
            if k >= len(batches):
                batches, k = logical_batches(fit, lengths, rng, 16, 1024), 0
            counts = step(batches[k], gc_tokens)
            rows += len(batches[k])
            real += int(lengths[batches[k]].sum())
            steps += 1
            micro += counts[0]
            ckpt += counts[1]
            padded += counts[2]
            k += 1
        torch.cuda.synchronize()
        train_s = time.perf_counter() - t
        peak_alloc, peak_res = torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()
        eval_s, _ = timed(predict_logits, router, data, valid, 8)
        state_s, _ = timed(trainable_state, router)
        router.train()
        w = out["splits"]["42"][view]
        valid_padded = w["valid_padded_tokens"]
        out["views"][view] = dict(
            train_seconds=train_s, rows=rows, steps=steps, micro_batches=micro, checkpointed_micro_batches=ckpt,
            padded_tokens=padded, real_tokens=real, train_samples_per_s=rows / train_s,
            train_padded_tokens_per_s=padded / train_s, steps_per_s=steps / train_s,
            epoch_fraction_measured=rows / len(fit),
            est_epoch_train_s_by_tokens=w["train_padded_tokens"] / (padded / train_s),
            est_epoch_train_s_by_samples=len(fit) / (rows / train_s),
            peak_allocated_gib=peak_alloc / 2 ** 30, peak_reserved_gib=peak_res / 2 ** 30,
            eval_valid_seconds=eval_s, eval_samples_per_s=len(valid) / eval_s,
            eval_padded_tokens_per_s=valid_padded / eval_s, restore_pretrained_s=restore_s,
            trainable_state_copy_s=state_s, worst_case=worst)
        print(view, json.dumps(out["views"][view], indent=1), flush=True)
        del optimizer, scheduler, router, data
    out["cpu_max_rss_gib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20
    out["wall_seconds"] = time.time() - t0
    target = Path(RUNS) / "bench" / f"{gpu_slug(torch_info['gpu']).replace(' ', '_')}_{commit[:7]}_gc{gc_tokens}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(out, indent=1))
    runs_vol.commit()
    return json.loads(json.dumps(out))  # plain types only: the local client has no torch to unpickle with


# ------------------------------------------------------------------------------------------------- local entrypoints

@app.local_entrypoint()
def download():
    print(download_model.remote())


@app.local_entrypoint()
def preflight(commit: str):
    import json

    print(json.dumps(preflight_check.remote(commit), indent=1))


@app.local_entrypoint()
def smoke(commit: str, gpu: str = DEFAULT_GPU, deep: str = "full", amp: str = "bf16", gc_tokens: int = 2048,
          save_checkpoint_for: str = "42", vram_cap: str = "auto", tag: str = "", extra: str = ""):
    """Smoke root /runs/smoke/<tag>_<sha7>/ (never a real tag folder). Saves the split-42 deep checkpoints by
    default so the checkpoint reload check runs (2 x 1.6 GB fp32 for full fine-tuning, left on the volume)."""
    tag = tag or f"{default_tag(gpu, deep, amp, gc_tokens)}_{commit[:7]}"
    print(stage_call("smoke", gpu).remote("smoke", commit, tag, deep=deep, amp=amp, gc_tokens=gc_tokens,
                                          save_checkpoint_for=save_checkpoint_for, vram_cap=vram_cap,
                                          extra=tuple(extra.split())))


@app.local_entrypoint()
def stage(stage: str, commit: str, gpu: str = DEFAULT_GPU, deep: str = "full", amp: str = "bf16",
          gc_tokens: int = 2048, save_checkpoint_for: str = "", vram_cap: str = "auto", tag: str = "",
          timeout_h: float = 0.0):
    tag = tag or default_tag(gpu, deep, amp, gc_tokens)
    print(f"stage {stage} on {gpu}, out /runs/{tag}", flush=True)
    print(stage_call(stage, gpu, timeout_h or None).remote(stage, commit, tag, deep=deep, amp=amp, gc_tokens=gc_tokens,
                                                          save_checkpoint_for=save_checkpoint_for, vram_cap=vram_cap))


@app.local_entrypoint()
def plan(commit: str, gpu: str = DEFAULT_GPU, deep: str = "full", amp: str = "bf16", gc_tokens: int = 2048,
         save_checkpoint_for: str = "arcc", vram_cap: str = "auto", tag: str = "",
         stages: str = "frozen,lr,deep423,deepfull"):
    tag = tag or default_tag(gpu, deep, amp, gc_tokens)
    print(f"plan {stages} on {gpu}, out /runs/{tag}", flush=True)
    print(plan_remote.remote(commit, gpu, tag, deep, amp, gc_tokens, save_checkpoint_for, vram_cap,
                             [s for s in stages.split(",") if s]))


@app.local_entrypoint()
def bench(commit: str, gpus: str = DEFAULT_GPU, seconds: float = 120.0, gc_tokens: int = 100000):
    """Not for --detach (it triggers several functions). Results also go to /runs/bench/ on the volume."""
    import json

    calls = {g: bench_gpu.with_options(gpu=g).spawn(commit, seconds=seconds, gc_tokens=gc_tokens)
             for g in gpus.split(",")}
    local = Path(__file__).resolve().parent.parent / "results" / "cloud_bench"
    local.mkdir(exist_ok=True)
    for g, call in calls.items():
        try:
            result = call.get()
        except Exception as error:  # report and continue with the other GPUs
            print(f"{g}: FAILED {error}")
            continue
        (local / f"{gpu_slug(g)}_{commit[:7]}_gc{gc_tokens}.json").write_text(json.dumps(result, indent=1))
        for view, v in result["views"].items():
            print(f"{g:10s} {result['gpu']:28s} view {view:4s} train {v['train_samples_per_s']:6.1f}/s "
                  f"({v['train_padded_tokens_per_s']:8.0f} tok/s), epoch ~{v['est_epoch_train_s_by_tokens'] / 60:5.2f} min, "
                  f"eval {v['eval_samples_per_s']:6.1f}/s, peak {v['peak_allocated_gib']:.2f} GiB "
                  f"(worst {v['worst_case']['peak_allocated_gib']:.2f})")
