"""Run one E08 run spec (Değişiklik 1) in a Modal container, from the verified extracted repository.

    python -X utf8 e08_remote.py --spec '<json>' --root /runs/out/<tag> --src /root/src_manifest.json [--standin]

Provenance: there is no ``.git`` in the container; the record carries the commit of the source archive and the result
of ``e08_cloud.verify_tree`` (every file's git blob id recomputed from its bytes) and of the private-input checks,
instead of ``git status``. Everything else is run_e08.py's own code: the same Env, the same run functions, the same
skip-by-hash and atomic writes, the same deterministic mode. ``--standin`` (benchmark and local tests only) uses
random stand-in embeddings instead of the primary gte embeddings.
"""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
import sys  # noqa: E402

sys.dont_write_bytecode = True

import argparse  # noqa: E402
import json  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from pathlib import Path  # noqa: E402
from time import perf_counter  # noqa: E402
from types import SimpleNamespace  # noqa: E402

import e08_common as C  # noqa: E402
import run_e08  # noqa: E402

NEEDS_COSTS = ("rep_graphrouter", "fair_graphrouter")


def remote_record(src, script="e08_remote.py"):
    """The provenance record of a remote run (no working tree): the archive's commit, verified file by file."""
    return dict(script=script, started_utc=datetime.now(timezone.utc).isoformat(),
                git=dict(commit=src["commit"], dirty=False, dirty_scope="git archive of the commit, every file's blob "
                         "id recomputed in the container (e08_cloud.verify_tree)", tracked_changes=[], untracked=[],
                         verified_files=src.get("verified_files"), archive_sha256=src.get("archive_sha256")),
                submodule=dict(commit=src["submodule_commit"], expected=C.SUBMODULE_COMMIT,
                               clean=src["submodule_commit"] == C.SUBMODULE_COMMIT, status=[]),
                private_inputs=src.get("private_inputs"), python=sys.version.split()[0],
                python_executable=sys.executable, modal_task_id=os.environ.get("MODAL_TASK_ID"))


def make_env(spec, root, src, standin=False, settings=None, parts=None):
    args = SimpleNamespace(device=spec.get("device", "cuda"), splits=None, no_repeat=True, router=spec.get("router"),
                           embeddings=spec.get("embeddings", "primary"), inputs=str(C.INPUTS),
                           epochs=spec.get("epochs", 300))
    if args.embeddings != "primary" and spec["kind"] not in ("rep_embedllm", "rep_graphrouter"):
        raise RuntimeError("a non-primary embedding variant is for the replication arm only (preregistration 2)")
    record = remote_record(src)
    if record["submodule"]["clean"] is not True:
        raise RuntimeError(f"submodule commit {src['submodule_commit']} is not {C.SUBMODULE_COMMIT}")
    settings = settings or run_e08.real_settings()
    paths = C.Paths(Path(root))
    if standin:
        import embeddings as E

        ctx = C.load_inputs(args.inputs)
        descriptions = E.load_descriptions(models=ctx.models, datasets=sorted(set(ctx.frame.dataset_id)))
        table = E.standin_table(E.build_texts(ctx.frame, ctx.models, descriptions))
        env = run_e08.Env(args, paths, record, settings, ctx, table, parts)
    else:
        env = run_e08.load_env(args, paths, record, settings, parts=parts)
    if spec["kind"] in NEEDS_COSTS or (spec["kind"] == "determinism" and spec.get("router") == "graphrouter"):
        run_e08.load_real_costs(env)
    return env


def run_spec(spec, root, src, standin=False, settings=None, parts=None):
    clock = perf_counter()
    env = make_env(spec, root, src, standin, settings, parts)
    kind = spec["kind"]
    with run_e08._deterministic(env):
        if kind == "rep_embedllm":
            run_e08.rep_embedllm(env, spec["label"], spec["dim"])
        elif kind == "rep_graphrouter":
            run_e08.rep_graphrouter(env, spec["label"])
        elif kind == "fair_graphrouter":
            run_e08.fair_graphrouter(env, spec["label"], "task")
        elif kind == "embedllm_grid":
            run_e08.embedllm_grid_point(env, spec["dim"], spec["lr"])
        elif kind == "fair_embedllm":
            run_e08.fair_embedllm(env, spec["label"], run_e08.select_embedllm(env, train_missing=False))
        elif kind == "determinism":
            run_e08.determinism_check(env, spec["router"], spec["epochs"])
        else:
            raise ValueError(f"unknown spec kind {kind}")
    status = dict(spec=spec, ok=True, seconds=perf_counter() - clock, finished_utc=datetime.now(timezone.utc).isoformat(),
                  gpu=env.versions.get("gpu"), commit=src["commit"])
    from e08_cloud import spec_id

    C.write_json(env.paths.results / "remote" / f"{spec_id(spec)}.json", status)
    return status


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--spec", required=True)
    parser.add_argument("--root", required=True)
    parser.add_argument("--src", required=True, help="the source manifest after verification (JSON file)")
    parser.add_argument("--standin", action="store_true")
    args = parser.parse_args(argv)
    src = json.loads(Path(args.src).read_text(encoding="utf-8"))
    status = run_spec(json.loads(args.spec), args.root, src, args.standin)
    print("E08_REMOTE_DONE " + json.dumps(status), flush=True)


if __name__ == "__main__":
    main()
