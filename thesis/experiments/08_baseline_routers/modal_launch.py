"""Local side of the E08 Modal runs (Değişiklik 1). Plain Python in the modal-client venv, run from anywhere:

    python -I <E08>/modal_launch.py push [--commit HEAD]          # source archive + private inputs -> volume e08-runs
    python -I <E08>/modal_launch.py bench-summary                 # results/modal_benchmark_raw.json -> ..._benchmark.json
    python -I <E08>/modal_launch.py plan --phase 1                # jobs, GPU per router, estimated $
    python -I <E08>/modal_launch.py launch --phase 1 --commit <sha> [--spent auto] [--yes]
    python -I <E08>/modal_launch.py status --tag <tag>
    python -I <E08>/modal_launch.py fetch --tag <tag>             # small result files only (never .pth states)

``launch`` spawns on the DEPLOYED app (``modal deploy <E08>/modal_runs.py`` first), so the runs do not depend on this
client: phase 1 = every independent run + the phase-2 watcher (it spawns the EmbedLLM fair runs once the four
seed-42 grid points exist). The budget guard refuses a launch whose estimate (x 1.10) exceeds the cap (24 $) minus
what ``modal billing report`` already shows for the e08 apps since 24 Nov 2026.
"""

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE))
import e08_cloud as cloud  # noqa: E402  (standard library only)

APP_NAME = "e08-runs"
BENCH_RAW = HERE / "results" / "modal_benchmark_raw.json"
BENCH = HERE / "results" / "modal_benchmark.json"
LOCAL = HERE / ".cache" / "modal"


def modal_volume():
    import modal

    return modal.Volume.from_name("e08-runs", create_if_missing=True, version=2)


def now():
    return datetime.now(timezone.utc).isoformat()


def default_tag(commit):
    return f"real_{commit[:7]}"


# ------------------------------------------------------------------------------------------------- push

def cmd_push(args):
    clean, status = cloud.working_tree_clean(REPO)
    if not clean:
        raise SystemExit(f"refusing to push: tracked changes in the working tree\n{status}")
    packed, manifest = cloud.build_archive(REPO, args.commit)
    manifest["private_inputs"] = cloud.private_inputs(REPO)
    manifest["pushed_utc"] = now()
    size = len(packed) + sum(i["bytes"] for i in manifest["private_inputs"])
    print(json.dumps(dict(commit=manifest["commit"], files=manifest["n_files"], archive_bytes=len(packed),
                          private_inputs=[(i["path"], i["bytes"]) for i in manifest["private_inputs"]],
                          upload_bytes_at_most=size)), flush=True)
    if args.dry_run:
        return
    import io

    vol = modal_volume()
    have = set()
    try:
        have = {e.path.rsplit("/", 1)[-1] for e in vol.listdir("/files")}
    except Exception:  # noqa: BLE001 (first push: no folder yet)
        pass
    with vol.batch_upload(force=True) as batch:
        batch.put_file(io.BytesIO(packed), f"/src/{manifest['commit']}.tar.xz")
        batch.put_file(io.BytesIO(json.dumps(manifest, indent=1).encode()), f"/src/{manifest['commit']}.json")
        for item in manifest["private_inputs"]:
            if item["sha256"] not in have:
                batch.put_file(str(REPO / item["path"]), f"/files/{item['sha256']}")
    LOCAL.mkdir(parents=True, exist_ok=True)
    (LOCAL / f"push_{manifest['commit'][:7]}.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(f"pushed {manifest['commit']} (new private files: "
          f"{[i['path'] for i in manifest['private_inputs'] if i['sha256'] not in have]})", flush=True)


# ------------------------------------------------------------------------------------------------- benchmark / plan

def cmd_bench_summary(args):
    raw = json.loads(BENCH_RAW.read_text(encoding="utf-8"))
    summary = dict(commit=raw["commit"], written_utc=now(), gpus={})
    for gpu, r in raw["results"].items():
        single, a, b = r["single"], r.get("packed_a"), r.get("packed_b")
        packed = max(a["embedllm_s_per_epoch"], b["embedllm_s_per_epoch"]) if a and b else None
        summary["gpus"][gpu] = dict(
            graphrouter_s_per_epoch=single["graphrouter_s_per_epoch"], graphrouter_setup_s=single["graphrouter_setup_s"],
            embedllm_s_per_epoch=single["embedllm_s_per_epoch"], embedllm_setup_s=single["embedllm_setup_s"],
            embedllm_s_per_epoch_packed=packed, environment=single["environment"], nvidia_smi=r["environment"]["nvidia_smi"],
            cu130_ok=bool(single["environment"]["cuda_available"]) and r["codes"]["single"] == 0)
    BENCH.write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))


def load_bench():
    if not BENCH.exists():
        raise SystemExit(f"{BENCH} is missing: run the benchmark first (modal run modal_runs.py::bench ...)")
    return json.loads(BENCH.read_text(encoding="utf-8"))["gpus"]


def gpus(args, bench):
    out = {}
    for router, given in (("embedllm", args.gpu_embedllm), ("graphrouter", args.gpu_graphrouter)):
        if given and given != "auto":
            out[router] = given
        else:
            out[router] = cloud.choose_gpu(bench, router, packed=router == "embedllm")[0]
    return out


def print_plan(rows, total):
    for r in rows:
        print(f"  {r['function']:16s} {r['gpu']:6s} {len(r['specs'])} run(s) {r['hours']:5.2f} h  ${r['dollars']:.2f}  "
              f"{[cloud.spec_id(s) for s in r['specs']]}")
    print(f"  estimated total: ${total:.2f}")


def cmd_plan(args):
    bench = load_bench()
    chosen = gpus(args, bench)
    total_all = 0.0
    for phase in ((1, 2) if args.phase == 0 else (args.phase,)):
        rows, total = cloud.estimate(cloud.plan(phase, chosen["embedllm"], chosen["graphrouter"], args.embeddings),
                                     bench)
        print(f"phase {phase} (EmbedLLM on {chosen['embedllm']}, GraphRouter on {chosen['graphrouter']}):")
        print_plan(rows, total)
        total_all += total
    print(f"total: ${total_all:.2f}")
    return chosen, total_all


def spent_so_far(args):
    if args.spent != "auto":
        return float(args.spent)
    exe = Path(sys.executable).with_name("modal.exe" if sys.platform == "win32" else "modal")
    out = subprocess.run([str(exe), "billing", "report", "--start", cloud.BILLING_START, "--json"],
                         capture_output=True, text=True)
    if out.returncode != 0:
        raise SystemExit(f"modal billing report failed ({out.stderr.strip()[:300]}); pass --spent <dollars>")
    return cloud.billing_spent(json.loads(out.stdout))


# ------------------------------------------------------------------------------------------------- launch

def cmd_launch(args):
    import modal

    commit = cloud.git(REPO, "rev-parse", args.commit).decode().strip()
    tag = args.tag or (default_tag(commit) + ("" if args.embeddings == "primary" else f"_{args.embeddings}"))
    vol = modal_volume()
    if not any(e.path.endswith(f"{commit}.json") for e in vol.listdir("/src")):
        raise SystemExit(f"{commit} was not pushed (modal_launch.py push --commit {commit})")
    bench = load_bench()
    chosen = gpus(args, bench)
    if args.phase == 3 and args.embeddings == "primary":
        raise SystemExit("phase 3 needs --embeddings <variant>")
    phases = {1: (1, 2), 2: (2,), 3: (3,)}[args.phase]
    estimate_total = 0.0
    for phase in phases:  # phase 1 also commits to phase 2 (the watcher spawns it)
        rows, total = cloud.estimate(cloud.plan(phase, chosen["embedllm"], chosen["graphrouter"], args.embeddings),
                                     bench)
        print(f"phase {phase}:")
        print_plan(rows, total)
        estimate_total += total
    spent = spent_so_far(args)
    ok, info = cloud.guard(estimate_total, spent, args.cap)
    print(json.dumps(info))
    if not ok:
        raise SystemExit("REFUSED: the estimate does not fit in the budget cap (Değişiklik 2: 24 $ for all E08 Modal "
                         "work). Cut the plan or raise the cap only with the student's approval.")
    if not args.yes:
        raise SystemExit("estimate fits; rerun with --yes to spawn")
    calls = []
    if args.phase in (1, 3):
        for job in cloud.plan(args.phase, chosen["embedllm"], chosen["graphrouter"], args.embeddings):
            fn = modal.Function.from_name(APP_NAME, job["function"]).with_options(gpu=job["gpu"])
            call = fn.spawn(job["specs"], commit, tag)
            calls.append(dict(function=job["function"], gpu=job["gpu"], specs=job["specs"], call=call.object_id))
            print(f"spawned {job['function']} on {job['gpu']}: {[cloud.spec_id(s) for s in job['specs']]} "
                  f"-> {call.object_id}", flush=True)
    if args.phase in (1, 2):
        phase2 = cloud.plan(2, chosen["embedllm"], chosen["graphrouter"])
        grid_tags = [f"d{d}_lr{lr:.0e}" for d in (1024, 3584) for lr in (1e-4, 1e-3)]
        watcher = modal.Function.from_name(APP_NAME, "phase2_watch").spawn(
            commit, tag, chosen["embedllm"], grid_tags, [j["specs"] for j in phase2])
        calls.append(dict(function="phase2_watch", call=watcher.object_id))
        print(f"spawned phase2_watch -> {watcher.object_id}", flush=True)
    LOCAL.mkdir(parents=True, exist_ok=True)
    record = dict(commit=commit, tag=tag, phase=args.phase, gpus=chosen, budget=info, calls=calls, launched_utc=now())
    (LOCAL / f"launch_{tag}_phase{args.phase}.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
    print("Bulutta, bu bilgisayardan bağımsız çalışıyor; bilgisayar kapatılabilir.", flush=True)


# ------------------------------------------------------------------------------------------------- status / fetch

FETCH_PATTERNS = ("results/runs/", "results/selection/", "results/remote/", "results/determinism_", "results/phase2",
                  "logs/")


def remote_files(vol, tag):
    from modal.volume import FileEntryType

    return [e for e in vol.listdir(f"/out/{tag}", recursive=True) if e.type == FileEntryType.FILE]


def wanted(rel):
    if rel.endswith(".pth"):
        return False
    if rel.startswith(".cache/runs/") and rel.endswith(".npz"):
        return True
    if rel.startswith("logs_xz/") and rel.endswith(".log.xz"):
        return True
    return rel.startswith(FETCH_PATTERNS) and rel.endswith((".json", ".log"))


def select(rels):
    """The wanted files; a log compressed on the volume (modal_logs.py: logs_xz/<name>.log.xz) replaces the raw one."""
    packed = {r[len("logs_xz/"):-len(".xz")] for r in rels if r.startswith("logs_xz/")}
    return [r for r in rels if wanted(r) and not (r.startswith("logs/") and r[len("logs/"):] in packed)]


def local_target(rel, tag):
    if rel.startswith(("logs/", "logs_xz/")):
        return HERE / "logs" / f"modal_{tag}" / rel.split("/", 1)[1]
    return HERE / rel


def relative(path, tag):
    """A volume entry path relative to the launch root. Modal lists paths without the leading slash
    ("out/<tag>/results/..."), so accept both forms; anything outside the root is returned unchanged."""
    path = path.lstrip("/")
    prefix = f"out/{tag}/"
    return path[len(prefix):] if path.startswith(prefix) else path


def cmd_status(args):
    vol = modal_volume()
    files = [relative(e.path, args.tag) for e in remote_files(vol, args.tag)]
    done = sorted(f for f in files if f.startswith("results/remote/"))
    print(f"{len(done)} finished specs:")
    for f in done:
        print("  ", f)


def cmd_fetch(args):
    vol = modal_volume()
    entries = {relative(e.path, args.tag): e for e in remote_files(vol, args.tag)}
    entries = [(rel, entries[rel]) for rel in select(sorted(entries))]
    total = sum(e.size for _, e in entries)
    print(f"{len(entries)} files to fetch, {total / 1e6:.2f} MB", flush=True)
    if args.dry_run:
        return
    if total > args.max_mb * 1e6:
        sys.exit(f"refusing: {total / 1e6:.1f} MB > --max-mb {args.max_mb}")
    got = 0
    for rel, entry in entries:
        target = local_target(rel, args.tag)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(f".{target.name}.tmp")
        with open(tmp, "wb") as stream:
            vol.read_file_into_fileobj(entry.path, stream)
        tmp.replace(target)
        got += 1
    print(f"fetched {got} files into {HERE}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("push")
    p.add_argument("--commit", default="HEAD")
    p.add_argument("--dry-run", action="store_true")
    sub.add_parser("bench-summary")
    for name in ("plan", "launch"):
        p = sub.add_parser(name)
        p.add_argument("--phase", type=int, default=1 if name == "launch" else 0,
                       choices=(0, 1, 2, 3) if name == "plan" else (1, 2, 3),
                       help="plan: 0 = phases 1 and 2; 3 = the second embedding variant (replication only)")
        p.add_argument("--embeddings", default="primary", help="phase 3: the variant name (e.g. causal)")
        p.add_argument("--gpu-embedllm", default="auto")
        p.add_argument("--gpu-graphrouter", default="auto")
        if name == "launch":
            p.add_argument("--commit", default="HEAD")
            p.add_argument("--tag", default=None)
            p.add_argument("--cap", type=float, default=cloud.BUDGET_CAP)
            p.add_argument("--spent", default="auto", help="dollars already spent on E08 Modal work, or 'auto'")
            p.add_argument("--yes", action="store_true")
    for name in ("status", "fetch"):
        p = sub.add_parser(name)
        p.add_argument("--tag", required=True)
        if name == "fetch":
            p.add_argument("--dry-run", action="store_true", help="only count the files and their size")
            p.add_argument("--max-mb", type=float, default=20.0, help="refuse a larger download (mobile internet)")
    args = parser.parse_args(argv)
    {"push": cmd_push, "bench-summary": cmd_bench_summary, "plan": cmd_plan, "launch": cmd_launch,
     "status": cmd_status, "fetch": cmd_fetch}[args.cmd](args)


if __name__ == "__main__":
    main()
