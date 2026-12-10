"""E08 on Modal (Değişiklik 1): the source archive, its verification, the job plan, the cost estimate and the budget
guard. Standard library only, so the modal-client venv (``modal_launch.py``), the Modal containers (``modal_runs.py``)
and the tests can all import it.

* **Source archive** instead of a working-tree check: the files the remote side needs are read from the Git objects
  of one commit (superproject) and of the submodule commit that commit records, never from the working tree. The
  manifest lists every file with its git blob id; the remote side recomputes each blob id from the extracted bytes,
  so the code that runs is cryptographically the commit's. The working tree must be clean (tracked files) anyway.
* **Private inputs** (not in Git) travel as separate files, identified by SHA-256 and checked against the commit's
  manifests on the remote side: the E07 input file, the cost matrix, tiktoken's cl100k_base. Embeddings are already
  on the ``e08-io`` volume (checked against ``results/embedding_manifest_primary.json``).
* **Plan:** phase 1 = every independent run (EmbedLLM replication d1024 x 5, the four seed-42 EmbedLLM grid points,
  GraphRouter replication x 5, GraphRouter fair x 5, the two 300-epoch determinism checks); phase 2 = the EmbedLLM
  fair runs, which need the grid selection (a CPU watcher spawns them when the four grid points exist).
* **Cost:** per-epoch times from the benchmark (``modal_runs.py::bench``), Modal list prices, and the cap
  (Değişiklik 1: 20 $; Değişiklik 2: 24 $ for all E08 Modal work); a launch whose estimate exceeds what is left
  is refused.
"""

import hashlib
import io
import json
import lzma
import subprocess
import tarfile
from pathlib import Path

E08_REL = "thesis/experiments/08_baseline_routers"
SUB_REL = "external/LLMRouterBench"
INPUTS_REL = "thesis/experiments/07_deep_finetune_long_context/inputs/e07_inputs.json.xz"
COSTS_REL = f"{E08_REL}/inputs/e08_costs.npz"
TIKTOKEN_REL = f"{E08_REL}/.cache/tiktoken/9b5ad71b2ce5302211f9c61530b329a4922fc6a4"
OFFICIAL = ("42", "999", "2024", "2025", "3407")
BUDGET_CAP = 24.0  # $ for all E08 Modal work (Değişiklik 1: 20 $; Değişiklik 2, 4 Dec 2026: 24 $)
RUN_MARGIN = 1.15  # per-run time margin of the estimate; the guard adds its own factor (1.10)
BILLING_START = "2026-11-24"

# Modal list prices (per hour; as used for E07, CLOUD.md / estimate_plan.py).
GPU_PRICE = {"L4": 0.80, "A10G": 1.10, "L40S": 1.95, "A100-40GB": 2.10, "A100-80GB": 2.50, "H100": 3.95}
CPU_CORE_H = 0.047
MEM_GIB_H = 0.008
CONTAINERS = {"embedllm": dict(cpu=4.0, memory_gib=16, runs_per_container=2),
              "graphrouter": dict(cpu=2.0, memory_gib=8, runs_per_container=1)}

SUPER_RULES = (  # (directory prefix, allowed suffixes, recursive)
    (f"{E08_REL}/", (".py", ".yaml"), False),
    (f"{E08_REL}/results/", (".json",), False),
    ("thesis/experiments/07_deep_finetune_long_context/", (".py",), False),
    ("thesis/experiments/07_deep_finetune_long_context/results/inputs_manifest.json", ("",), False),
    ("thesis/experiments/07_deep_finetune_long_context/results/run_info_eval.json", ("",), False),
    ("thesis/experiments/06_model_success_prediction/", (".py",), False),
    ("thesis/experiments/06_model_success_prediction/results/features_info.json", ("",), False),
    ("thesis/experiments/06_model_success_prediction/results/training_info.json", ("",), False),
    ("thesis/experiments/05_difficulty_routing/", (".py",), False),
    ("thesis/shared/", (".py",), False),
    ("thesis/config/", (".yaml",), False),
    ("thesis/tools/check_llmrouterbench_table11.py", ("",), False),
)
SUB_RULES = (
    ("baselines/", (".py",), False), ("baselines/adaptors/", (".py",), False),
    ("baselines/AvengersPro/", (".py",), False), ("baselines/EmbedLLM/algorithm/", (".py",), False),
    ("baselines/GraphRouter/", (".py",), False), ("baselines/GraphRouter/model/", (".py",), False),
    ("baselines/GraphRouter/configs/", (".yaml",), False), ("generators/", (".py",), False),
    ("common/", (".py",), True), ("config/", (".yaml",), False),
)


# ------------------------------------------------------------------------------------------------- git

def git(repo, *args, data=None):
    return subprocess.run(["git", "-c", "core.autocrlf=false", "-C", str(repo), *args], input=data,
                          capture_output=True, check=True).stdout


def blob_id(data):
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def tree_files(repo, commit):
    """path -> (mode, type, oid) of every entry of the commit (recursive; submodules are 'commit' entries)."""
    out = {}
    for record in git(repo, "ls-tree", "-r", "-z", "--full-tree", commit).split(b"\0"):
        if record:
            meta, path = record.split(b"\t", 1)
            mode, kind, oid = meta.decode().split()
            out[path.decode("utf-8")] = (mode, kind, oid)
    return out


def matches(path, rules):
    for prefix, suffixes, recursive in rules:
        if prefix.endswith("/"):
            if not path.startswith(prefix):
                continue
            rest = path[len(prefix):]
            if (recursive or "/" not in rest) and rest.endswith(tuple(s for s in suffixes if s)):
                return True
        elif path == prefix:
            return True
    return False


def read_blobs(repo, oids):
    """oid -> bytes through one ``git cat-file --batch``."""
    request = "".join(f"{o}\n" for o in oids).encode()
    raw = git(repo, "cat-file", "--batch", data=request)
    out, pos = {}, 0
    for oid in oids:
        header_end = raw.index(b"\n", pos)
        got, kind, size = raw[pos:header_end].decode().split()
        start = header_end + 1
        out[got] = raw[start:start + int(size)]
        pos = start + int(size) + 1
    if set(out) != set(oids):
        raise RuntimeError("git cat-file did not return every blob")
    return out


def working_tree_clean(repo):
    status = git(repo, "status", "--porcelain", "--untracked-files=no").decode()
    return status.strip() == "", status


def build_archive(repo, commit="HEAD"):
    """(tar.xz bytes, manifest) of the files the remote runs need, from the Git objects of ``commit`` and of the
    submodule commit it records."""
    repo = Path(repo)
    commit = git(repo, "rev-parse", commit).decode().strip()
    entries = tree_files(repo, commit)
    sub_entry = entries.get(SUB_REL)
    if not sub_entry or sub_entry[1] != "commit":
        raise RuntimeError(f"{SUB_REL} is not a submodule entry of {commit}")
    sub_commit = sub_entry[2]
    files = {p: e[2] for p, e in entries.items() if e[1] == "blob" and matches(p, SUPER_RULES)}
    sub_repo = repo / SUB_REL
    sub_entries = tree_files(sub_repo, sub_commit)
    sub_files = {f"{SUB_REL}/{p}": e[2] for p, e in sub_entries.items() if e[1] == "blob" and matches(p, SUB_RULES)}
    blobs = read_blobs(repo, sorted(set(files.values())))
    blobs.update(read_blobs(sub_repo, sorted(set(sub_files.values()))))
    listing = {**files, **sub_files}
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as tar:
        for path in sorted(listing):
            data = blobs[listing[path]]
            info = tarfile.TarInfo(path)
            info.size, info.mtime, info.mode = len(data), 0, 0o644
            tar.addfile(info, io.BytesIO(data))
    packed = lzma.compress(buffer.getvalue(), preset=9)
    manifest = dict(format="e08-src/1", commit=commit, submodule_commit=sub_commit,
                    commit_subject=git(repo, "log", "-1", "--format=%s", commit).decode().strip(),
                    files={p: listing[p] for p in sorted(listing)}, n_files=len(listing),
                    archive_sha256=hashlib.sha256(packed).hexdigest(), archive_bytes=len(packed))
    return packed, manifest


def extract_archive(packed, dest):
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(lzma.decompress(packed)), mode="r") as tar:
        tar.extractall(dest, filter="data")


def verify_tree(root, manifest):
    """Files whose bytes do not hash to the commit's blob id (empty list = the commit's code)."""
    root = Path(root)
    bad = []
    for path, oid in manifest["files"].items():
        target = root / path
        if not target.is_file() or blob_id(target.read_bytes()) != oid:
            bad.append(path)
    return bad


def file_sha256(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def private_inputs(repo):
    """The not-in-Git files the remote runs need: (repo path, sha256, bytes)."""
    out = []
    for rel in (INPUTS_REL, COSTS_REL, TIKTOKEN_REL):
        path = Path(repo) / rel
        if not path.is_file():
            raise FileNotFoundError(f"{rel} is missing locally")
        out.append(dict(path=rel, sha256=file_sha256(path), bytes=path.stat().st_size))
    return out


def check_private_inputs(root):
    """Remote side: the copied private files against the commit's own manifests."""
    root = Path(root)
    results = {}
    inputs_manifest = json.loads((root / "thesis/experiments/07_deep_finetune_long_context/results/inputs_manifest.json")
                                 .read_text(encoding="utf-8"))
    with lzma.open(root / INPUTS_REL, "rb") as stream:
        results["inputs_json_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest() == inputs_manifest["json_sha256"]
    costs_manifest = json.loads((root / E08_REL / "results/costs_manifest.json").read_text(encoding="utf-8"))
    results["costs_sha256"] = file_sha256(root / COSTS_REL) == costs_manifest["output"]["file_sha256"]
    results["tiktoken_sha256"] = file_sha256(root / TIKTOKEN_REL) == (
        "223921b76ee99bde995b7ff738513eef100fb51d18c93597a113bcffe865b2a7")
    return results


# ------------------------------------------------------------------------------------------------- plan

def spec_id(spec):
    keys = [spec["kind"], spec.get("label", ""), str(spec.get("dim", "")), f"{spec['lr']:.0e}" if "lr" in spec else "",
            str(spec.get("epochs", "")), spec.get("router", ""),
            "" if spec.get("embeddings", "primary") == "primary" else spec["embeddings"]]
    return "_".join(k for k in keys if k)


def pack(specs, size):
    return [specs[i:i + size] for i in range(0, len(specs), size)]


def phase1_specs():
    rep_mf = [dict(kind="rep_embedllm", label=s, dim=1024) for s in OFFICIAL]
    grid = [dict(kind="embedllm_grid", dim=d, lr=lr) for d in (1024, 3584) for lr in (1e-4, 1e-3)]
    gr = [dict(kind="rep_graphrouter", label=s) for s in OFFICIAL] + [dict(kind="fair_graphrouter", label=s)
                                                                      for s in OFFICIAL]
    det = [dict(kind="determinism", router="graphrouter", epochs=300), dict(kind="determinism", router="embedllm",
                                                                            epochs=300)]
    return dict(embedllm=rep_mf + grid, graphrouter=gr, determinism=det)


def phase2_specs():
    return dict(embedllm=[dict(kind="fair_embedllm", label=s) for s in OFFICIAL])


def phase3_specs(embeddings):
    """The preregistered second embedding variant (only if the Avengers gate fails): the replication arm of EmbedLLM
    d1024 and GraphRouter on 5 seeds with ``embeddings`` (Avengers' variant run is local)."""
    return dict(embedllm=[dict(kind="rep_embedllm", label=s, dim=1024, embeddings=embeddings) for s in OFFICIAL],
                graphrouter=[dict(kind="rep_graphrouter", label=s, embeddings=embeddings) for s in OFFICIAL])


def plan(phase, gpu_embedllm, gpu_graphrouter, embeddings="primary"):
    """Containers of one phase: (function, gpu, specs). EmbedLLM runs go two per container (they share a GPU well:
    1.5x throughput locally); GraphRouter is GPU-bound and runs alone. The determinism checks run their two copies
    one after the other in one container each, on the router's GPU type."""
    jobs = []
    groups = {1: phase1_specs, 2: phase2_specs}[phase]() if phase in (1, 2) else phase3_specs(embeddings)
    mf = groups.get("embedllm", [])
    order = sorted(mf, key=lambda s: (s["kind"] != "rep_embedllm", -s.get("dim", 1024)))  # pair similar runs
    for specs in pack(order, CONTAINERS["embedllm"]["runs_per_container"]):
        jobs.append(dict(function="run_embedllm", gpu=gpu_embedllm, specs=specs))
    for spec in groups.get("graphrouter", []):
        jobs.append(dict(function="run_graphrouter", gpu=gpu_graphrouter, specs=[spec]))
    for spec in groups.get("determinism", []):
        router = spec["router"]
        jobs.append(dict(function=f"run_{router}", gpu=gpu_embedllm if router == "embedllm" else gpu_graphrouter,
                         specs=[spec]))
    return jobs


# ------------------------------------------------------------------------------------------------- cost

PROMPTS_PER_EPOCH = {"rep_embedllm": 11481, "embedllm_grid": 8031, "fair_embedllm": 8031}
DIM_FACTOR = {1024: 1.0, 3584: 1.25}  # d3584 / d1024 per-epoch time (local: 13.4 / 11.1 official, 4.8 / 3.9 fast)


def spec_hours(spec, bench, gpu, packed):
    """Estimated wall hours of one run on ``gpu`` from the benchmark (per-epoch seconds measured on the
    replication-size seed-42 data; EmbedLLM scaled by evaluated prompts per epoch; +15 % margin)."""
    b = bench[gpu]
    if spec["kind"] in PROMPTS_PER_EPOCH or (spec["kind"] == "determinism" and spec["router"] == "embedllm"):
        per_epoch = b["embedllm_s_per_epoch_packed" if packed else "embedllm_s_per_epoch"]
        kind = "rep_embedllm" if spec["kind"] == "determinism" else spec["kind"]
        per_epoch *= PROMPTS_PER_EPOCH[kind] / PROMPTS_PER_EPOCH["rep_embedllm"] * DIM_FACTOR[spec.get("dim", 1024)]
        epochs = spec.get("epochs", 512)
        copies = 2 if spec["kind"] == "determinism" else 1
        seconds = copies * (b.get("embedllm_setup_s", 60) + epochs * per_epoch)
        if spec["kind"] == "fair_embedllm" and spec.get("label") == "42":
            seconds = 120  # reuses the selected grid state; routes test only
    else:
        epochs = spec.get("epochs", 10000)
        copies = 2 if spec["kind"] == "determinism" else 1
        seconds = copies * (b.get("graphrouter_setup_s", 60) + epochs * b["graphrouter_s_per_epoch"])
    return RUN_MARGIN * (seconds + b.get("container_start_s", 180)) / 3600


def job_cost(job, bench):
    router = "embedllm" if job["function"] == "run_embedllm" else "graphrouter"
    res = CONTAINERS[router]
    packed = len(job["specs"]) > 1
    hours = max(spec_hours(s, bench, job["gpu"], packed) for s in job["specs"])  # runs of one container are parallel
    rate = GPU_PRICE[job["gpu"]] + res["cpu"] * CPU_CORE_H + res["memory_gib"] * MEM_GIB_H
    return dict(hours=hours, dollars=hours * rate, rate=rate)


def estimate(jobs, bench):
    rows = [dict(job, **job_cost(job, bench)) for job in jobs]
    return rows, sum(r["dollars"] for r in rows)


def billing_spent(rows, prefix="e08"):
    """Sum of a ``modal billing report --json`` listing for the E08 apps (description starts with ``prefix``)."""
    total = 0.0
    for row in rows:
        description = str(row.get("Description") or row.get("description") or "")
        if description.startswith(prefix):
            total += float(row.get("Cost") or row.get("cost") or 0)
    return total


def guard(estimate_dollars, spent, cap=BUDGET_CAP, margin=1.10):
    """Refuse a launch whose estimate (times ``margin``) does not fit in what is left of the cap."""
    left = cap - spent
    ok = estimate_dollars * margin <= left
    return ok, dict(cap=cap, spent=spent, left=left, estimate=estimate_dollars, margin=margin,
                    estimate_with_margin=estimate_dollars * margin)


def choose_gpu(bench, router, packed):
    """The cheaper GPU per replication-size run of ``router`` from the benchmark (one type per router)."""
    best = None
    for gpu, b in bench.items():
        if router == "embedllm":
            hours = (b["embedllm_s_per_epoch_packed" if packed else "embedllm_s_per_epoch"] * 512) / 3600
            per_run = hours * (GPU_PRICE[gpu] + 4 * CPU_CORE_H + 16 * MEM_GIB_H) / (2 if packed else 1)
        else:
            hours = b["graphrouter_s_per_epoch"] * 10000 / 3600
            per_run = hours * (GPU_PRICE[gpu] + 2 * CPU_CORE_H + 8 * MEM_GIB_H)
        if best is None or per_run < best[1]:
            best = (gpu, per_run)
    return best
