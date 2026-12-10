"""Timing benchmark for the Modal GPU choice (Değişiklik 1), with stand-in embeddings on the full seed-42 data.

    python -X utf8 e08_bench.py --mode single|embedllm --out <json> [--src <verified source manifest>] [--device cuda]

* ``single``: GraphRouter replication run for 20 and 300 epochs (per epoch = the difference / 280), then EmbedLLM d1024
  replication (exact fast path) for 2 and 6 epochs (per epoch = the difference / 4). Each part starts with a short
  untimed warm-up run.
* ``embedllm``: only the EmbedLLM part; two of these run side by side to measure packing (two runs per container).
Deterministic mode as in the real runs. Writes nothing outside a temp folder except ``--out``.
"""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import sys  # noqa: E402

sys.dont_write_bytecode = True

import argparse  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402
import tempfile  # noqa: E402
from pathlib import Path  # noqa: E402
from time import perf_counter  # noqa: E402

import numpy as np  # noqa: E402


def environment():
    import torch

    return dict(torch=str(torch.__version__), torch_cuda=str(torch.version.cuda),
                cuda_available=bool(torch.cuda.is_available()),
                device=torch.cuda.get_device_name() if torch.cuda.is_available() else None,
                capability=".".join(map(str, torch.cuda.get_device_capability())) if torch.cuda.is_available() else None)


def bench(mode, device="cuda", gr_epochs=(20, 300), mf_epochs=(2, 6), src=None, rows=None):
    import embedllm_wrap as M
    import graphrouter_wrap as G
    import run_e08
    from e08_remote import make_env

    work = Path(tempfile.mkdtemp(prefix="e08_bench_"))
    src = src or dict(commit="local", submodule_commit=run_e08.C.SUBMODULE_COMMIT)
    env = make_env(dict(kind="bench", device=device), work / "out", src, standin=True)
    part = env.parts["42"] if rows is None else rows
    out = dict(mode=mode, environment=environment(), device=env.device, gr_epochs=list(gr_epochs),
               mf_epochs=list(mf_epochs))
    clock = perf_counter()
    with run_e08._deterministic(env):
        if mode == "single":
            costs = np.zeros((len(env.frame), len(env.models)))
            df, queries = G.replication_frame(env.frame, env.models, part["train"], part["test"], costs)
            q, t = G.query_task_matrices(env.table, [x["prompt"] for x in queries], [x["task_id"] for x in queries],
                                         "task")
            G.run_router(df, q, t, env.table.model_matrix(env.models), env.models,  # warm-up (CUDA context, kernels)
                         G.paper_config(work / "gr_warmup.pth", train_epoch=2), env.device)
            times = []
            for epochs in gr_epochs:
                start = perf_counter()
                G.run_router(df, q, t, env.table.model_matrix(env.models), env.models,
                             G.paper_config(work / f"gr{epochs}.pth", train_epoch=epochs), env.device)
                times.append(perf_counter() - start)
            per = (times[1] - times[0]) / (gr_epochs[1] - gr_epochs[0])
            out.update(graphrouter_seconds=times, graphrouter_s_per_epoch=per,
                       graphrouter_setup_s=times[0] - gr_epochs[0] * per, graphrouter_queries=len(queries))
        rows_all = np.sort(np.concatenate([part["train"], part["test"]]))
        files = M.write_replication_inputs(env.frame, env.models, rows_all, part["train"], part["test"],
                                           env.vectors(rows_all), work / "mf")
        M.run_mf(files["files"]["train_ours.csv"], files["files"]["test_ours.csv"], files["question_embeddings"],
                 1024, 1e-4, work / "mf_warmup", env.device, num_epochs=1)  # warm-up
        times = []
        for epochs in mf_epochs:
            start = perf_counter()
            M.run_mf(files["files"]["train_ours.csv"], files["files"]["test_ours.csv"], files["question_embeddings"],
                     1024, 1e-4, work / f"mf{epochs}", env.device, num_epochs=epochs)
            times.append(perf_counter() - start)
        per = (times[1] - times[0]) / (mf_epochs[1] - mf_epochs[0])
        out.update(embedllm_seconds=times, embedllm_s_per_epoch=per, embedllm_setup_s=times[0] - mf_epochs[0] * per)
    out["total_seconds"] = perf_counter() - clock
    shutil.rmtree(work, ignore_errors=True)
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mode", choices=("single", "embedllm"), required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--src", default=None)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    src = json.loads(Path(args.src).read_text(encoding="utf-8")) if args.src else None
    result = bench(args.mode, args.device, src=src)
    Path(args.out).write_text(json.dumps(result, indent=1), encoding="utf-8")
    print("E08_BENCH " + json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
