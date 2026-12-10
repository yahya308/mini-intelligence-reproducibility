"""E08 router runs on Modal (Değişiklik 1): EmbedLLM and GraphRouter in parallel containers, fire-and-forget.

Deploy once from a CLEAN tree (the deployed file must be the commit's), then use ``modal_launch.py`` (plain Python
in the modal-client venv) to push the sources, check the budget and spawn the jobs on the DEPLOYED app. E07 lesson:
an orchestrator started with ``modal run --detach`` is cancelled when the client goes away; spawned calls of a
deployed app are not.

    modal deploy <E08>/modal_runs.py
    python -I <E08>/modal_launch.py push
    modal run <E08>/modal_runs.py::bench --commit <sha> --gpus L4,L40S      # <= ~0.5 $, a few minutes
    modal run <E08>/modal_runs.py::tests --commit <sha> --gpu <type>         # the S1 CUDA test on the Modal GPU
    python -I <E08>/modal_launch.py launch --phase 1 --commit <sha>          # spawns phase 1 + the phase-2 watcher
    python -I <E08>/modal_launch.py fetch --tag <tag>                        # small result files only
    modal app stop e08-runs                                                  # afterwards

Volumes: ``e08-runs`` (``/src/<commit>.tar.xz`` + ``.json``: the source archive and its manifest; ``/files/<sha256>``:
the private inputs; ``/out/<tag>/``: the run_e08 output root of one launch; ``/bench/``), ``e08-io`` (read-only:
``/out/primary`` = the primary gte embeddings). Containers: EmbedLLM 4 CPU / 16 GiB with two runs side by side,
GraphRouter 2 CPU / 8 GiB with one run; every run is a subprocess of ``e08_remote.py``; the volume is committed after
each finished run and every 10 minutes; a failed container is retried (finished runs are skipped by their hash).
Module level imports only ``modal`` and the standard library.
"""

import hashlib
import io
import json
import lzma
import os
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import modal

APP_NAME = "e08-runs"
RUNS, IO = "/runs", "/io"
REPO = "/root/repo"
E08_REL = "thesis/experiments/08_baseline_routers"
SRC_MANIFEST = "/root/src_manifest.json"
EMBED_NAME = "primary"
DEFAULT_GPU = "L4"

# The local .venv-e08 versions (results/env_e08_pip_freeze.txt); torch from the CUDA 13.0 index as in E07's image.
PINS = ["torch-geometric==2.8.1", "pyparsing==3.3.3", "numpy==2.5.3", "pandas==2.2.3", "scikit-learn==1.9.1",
        "scipy==1.18.1", "PyYAML==6.0.3", "loguru==0.7.3", "tiktoken==0.14.0", "openai==2.54.0", "tenacity==9.1.4",
        "httpx==0.28.1", "tqdm==4.70.1", "psutil==7.2.2", "PyMySQL==1.2.3", "transformers==5.17.0",
        "tokenizers==0.23.2", "huggingface_hub==1.33.0", "pyarrow==25.0.1", "xxhash==4.0.1", "fsspec==2026.6.0",
        "Jinja2==3.1.6", "requests==2.34.2", "aiohttp==3.14.3", "threadpoolctl==3.7.0", "joblib==1.6.0"]
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.14.0+cu130", index_url="https://download.pytorch.org/whl/cu130",
                 extra_index_url="https://pypi.org/simple")
    .pip_install(*PINS)
    .run_commands("python -m pip check", "python -m pip freeze --all > /root/image_pip_freeze.txt",
                  "python -c \"import torch, sys; print(sys.version, torch.__version__, torch.version.cuda)\"")
    .env({"PYTHONDONTWRITEBYTECODE": "1", "PYTHONUNBUFFERED": "1", "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
          "WANDB_MODE": "disabled", "HF_HUB_OFFLINE": "1"})
)
runs_vol = modal.Volume.from_name("e08-runs", create_if_missing=True, version=2)
io_vol = modal.Volume.from_name("e08-io", create_if_missing=True, version=2)
VOLUMES = {RUNS: runs_vol, IO: io_vol.with_mount_options(read_only=True)}
RETRIES = modal.Retries(max_retries=2, initial_delay=30.0, backoff_coefficient=1.0)
app = modal.App(APP_NAME, image=image)


# ------------------------------------------------------------------------------------------------- container helpers

def _blob_id(data):
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def prepare(commit, need_embeddings=True, embed_names=(EMBED_NAME,)):
    """Extract the commit's source archive, verify every file's blob id, copy the private inputs (checked against the
    commit's manifests) and, if needed, the primary embeddings. Returns the verified source manifest."""
    manifest = json.loads(Path(RUNS, "src", f"{commit}.json").read_text(encoding="utf-8"))
    packed = Path(RUNS, "src", f"{commit}.tar.xz").read_bytes()
    if hashlib.sha256(packed).hexdigest() != manifest["archive_sha256"]:
        raise RuntimeError("source archive differs from its manifest")
    repo = Path(REPO)
    if repo.exists():
        shutil.rmtree(repo)
    repo.mkdir(parents=True)
    with tarfile.open(fileobj=io.BytesIO(lzma.decompress(packed)), mode="r") as tar:
        tar.extractall(repo, filter="data")
    bad = [p for p, oid in manifest["files"].items()
           if not (repo / p).is_file() or _blob_id((repo / p).read_bytes()) != oid]
    if bad:
        raise RuntimeError(f"extracted files differ from the commit's blobs: {bad[:5]}")
    for item in manifest["private_inputs"]:
        target = repo / item["path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(Path(RUNS, "files", item["sha256"]), target)
    sys.path.insert(0, str(repo / E08_REL))
    import e08_cloud  # from the verified archive

    checks = e08_cloud.check_private_inputs(repo)
    if not all(checks.values()):
        raise RuntimeError(f"private inputs differ from the commit's manifests: {checks}")
    if need_embeddings:
        # The text list (prompt text; already on e08-io for the embedding job) is needed to align the embeddings to
        # the records; checked against the commit's texts_manifest.json here and against the inputs by load_env.
        texts_manifest = json.loads((repo / E08_REL / "results" / "texts_manifest.json").read_text(encoding="utf-8"))
        info = texts_manifest["full"]
        texts_target = repo / E08_REL / "inputs" / info["file"]
        texts_target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(Path(IO, "texts", info["file"]), texts_target)
        with lzma.open(texts_target, "rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != info["json_sha256"]:
                raise RuntimeError("the text file on e08-io differs from the commit's texts_manifest.json")
        checks["texts_json_sha256"] = True
        for embed_name in embed_names:
            source = Path(IO, "out", embed_name)
            target = repo / E08_REL / ".cache" / "embeddings" / embed_name
            target.mkdir(parents=True, exist_ok=True)
            for name in ("embeddings.npy", "meta.json"):
                shutil.copyfile(source / name, target / name)
    manifest = dict(manifest, verified_files=len(manifest["files"]), private_inputs=checks)
    Path(SRC_MANIFEST).write_text(json.dumps(manifest), encoding="utf-8")
    return manifest


def environment_report():
    smi = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip()
    return dict(nvidia_smi=smi, modal_task_id=os.environ.get("MODAL_TASK_ID"), region=os.environ.get("MODAL_REGION"),
                function_call_id=modal.current_function_call_id())


def run_specs(specs, commit, tag, standin=False, commit_every_s=600):
    """Run the specs side by side (one subprocess each) into /runs/out/<tag>; commit the volume as runs finish."""
    prepare(commit, need_embeddings=not standin,
            embed_names=sorted({s.get("embeddings", EMBED_NAME) for s in specs}))
    root = Path(RUNS, "out", tag)
    (root / "logs").mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(Path(REPO, E08_REL)))
    from e08_cloud import spec_id

    env = dict(os.environ, CUBLAS_WORKSPACE_CONFIG=":4096:8")
    procs = []
    for spec in specs:
        log = open(root / "logs" / f"{spec_id(spec)}.log", "a", encoding="utf-8")
        log.write(f"### {time.strftime('%Y-%m-%dT%H:%M:%S')} commit {commit} {json.dumps(environment_report())}\n")
        log.flush()
        cmd = [sys.executable, "-X", "utf8", "e08_remote.py", "--spec", json.dumps(spec), "--root", str(root),
               "--src", SRC_MANIFEST] + (["--standin"] if standin else [])
        procs.append((spec, subprocess.Popen(cmd, cwd=Path(REPO, E08_REL), env=env, stdout=log,
                                             stderr=subprocess.STDOUT), log))
    last, codes = time.monotonic(), {}
    while len(codes) < len(procs):
        time.sleep(20)
        finished = False
        for spec, proc, log in procs:
            key = spec_id(spec)
            if key not in codes and proc.poll() is not None:
                codes[key] = proc.returncode
                log.write(f"### exit code {proc.returncode}\n")
                log.close()
                finished = True
        if finished or time.monotonic() - last > commit_every_s:
            runs_vol.commit()
            last = time.monotonic()
    runs_vol.commit()
    failed = {k: c for k, c in codes.items() if c != 0}
    if failed:
        raise RuntimeError(f"runs failed (exit codes {failed}); the retry skips the finished ones")
    return codes


# ------------------------------------------------------------------------------------------------- functions

@app.function(gpu=DEFAULT_GPU, cpu=4.0, memory=16384, timeout=8 * 3600, retries=RETRIES, volumes=VOLUMES)
def run_embedllm(specs, commit, tag):
    return run_specs(specs, commit, tag)


@app.function(gpu=DEFAULT_GPU, cpu=2.0, memory=8192, timeout=8 * 3600, retries=RETRIES, volumes=VOLUMES)
def run_graphrouter(specs, commit, tag):
    return run_specs(specs, commit, tag)


@app.function(cpu=0.25, memory=1024, timeout=20 * 3600, volumes=VOLUMES)
def phase2_watch(commit, tag, gpu, grid_tags, specs_per_container, poll_s=300):
    """Wait until the four seed-42 EmbedLLM grid points exist on the volume, then spawn the phase-2 EmbedLLM fair
    runs on ``gpu`` (two per container). CPU only; independent of the local client."""
    folder = Path(RUNS, "out", tag, "results", "selection", "fair_embedllm_grid")
    while True:
        runs_vol.reload()
        if all((folder / f"{t}.json").exists() for t in grid_tags):
            break
        time.sleep(poll_s)
    calls = []
    for specs in specs_per_container:
        call = run_embedllm.with_options(gpu=gpu).spawn(specs, commit, tag)
        calls.append(dict(specs=specs, call=call.object_id))
    Path(RUNS, "out", tag, "results").mkdir(parents=True, exist_ok=True)
    Path(RUNS, "out", tag, "results", "phase2_calls.json").write_text(json.dumps(calls, indent=1), encoding="utf-8")
    runs_vol.commit()
    return calls


@app.function(gpu=DEFAULT_GPU, cpu=4.0, memory=16384, timeout=2 * 3600, volumes=VOLUMES)
def bench_remote(commit, gpu_name):
    """Benchmark on this GPU type with stand-in embeddings (no primary embeddings needed): one process (GraphRouter
    20 and 300 epochs, EmbedLLM d1024 2 and 6 epochs) and two EmbedLLM processes side by side (2 and 6 epochs
    each). Also records torch / CUDA / driver (does the cu130 build run on Modal's driver?)."""
    prepare(commit, need_embeddings=False)
    out = Path(RUNS, "bench", f"{commit[:7]}_{gpu_name}")
    out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, CUBLAS_WORKSPACE_CONFIG=":4096:8")
    cwd = Path(REPO, E08_REL)

    def launch(mode, tag):
        cmd = [sys.executable, "-X", "utf8", "e08_bench.py", "--mode", mode, "--out", str(out / f"{tag}.json"),
               "--src", SRC_MANIFEST]
        return subprocess.Popen(cmd, cwd=cwd, env=env, stdout=open(out / f"{tag}.log", "w"), stderr=subprocess.STDOUT)

    single = launch("single", "single")
    single.wait()
    pair = [launch("embedllm", "packed_a"), launch("embedllm", "packed_b")]
    for proc in pair:
        proc.wait()
    runs_vol.commit()
    result = dict(gpu=gpu_name, environment=environment_report(),
                  codes=dict(single=single.returncode, packed=[p.returncode for p in pair]))
    for tag in ("single", "packed_a", "packed_b"):
        path = out / f"{tag}.json"
        result[tag] = json.loads(path.read_text()) if path.exists() else None
    return result


@app.function(gpu=DEFAULT_GPU, cpu=4.0, memory=16384, timeout=2 * 3600, volumes=VOLUMES)
def tests_remote(commit):
    """S1's CUDA equivalence test (test_e08_embedllm_fast.py, real seed-42 rows, stand-in embeddings) on this GPU."""
    prepare(commit, need_embeddings=False)
    env = dict(os.environ, CUBLAS_WORKSPACE_CONFIG=":4096:8", E08_TEST_NO_LOCK="1")
    proc = subprocess.run([sys.executable, "-X", "utf8", "-B", "test_e08_embedllm_fast.py", "-v"],
                          cwd=Path(REPO, E08_REL), env=env, capture_output=True, text=True)
    out = Path(RUNS, "tests")
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{commit[:7]}_embedllm_fast.log").write_text(proc.stdout + proc.stderr, encoding="utf-8")
    runs_vol.commit()
    return dict(returncode=proc.returncode, tail=(proc.stdout + proc.stderr)[-3000:], environment=environment_report())


# ------------------------------------------------------------------------------------------------- local entrypoints

@app.local_entrypoint()
def bench(commit: str, gpus: str = "L4,L40S"):
    """Short, attached: one benchmark container per GPU type; the result goes to results/modal_benchmark.json."""
    results = {}
    for gpu in [g.strip() for g in gpus.split(",") if g.strip()]:
        results[gpu] = bench_remote.with_options(gpu=gpu).remote(commit, gpu)
        print(json.dumps({gpu: {k: results[gpu].get(k) for k in ("codes", "environment")}}), flush=True)
    target = Path(__file__).resolve().parent / "results" / "modal_benchmark_raw.json"
    target.write_text(json.dumps(dict(commit=commit, results=results), indent=1), encoding="utf-8")
    print(f"wrote {target}; summarize with: python -I modal_launch.py bench-summary", flush=True)


@app.local_entrypoint()
def tests(commit: str, gpu: str = DEFAULT_GPU):
    result = tests_remote.with_options(gpu=gpu).remote(commit)
    print(json.dumps(dict(returncode=result["returncode"], environment=result["environment"])), flush=True)
    print(result["tail"], flush=True)
