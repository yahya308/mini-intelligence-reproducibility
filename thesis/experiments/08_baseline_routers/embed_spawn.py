"""Spawn an E08 embedding job on the DEPLOYED ``e08-gte`` app (fire-and-forget; independent of this client).

E07 lesson (EXPERIMENTS.md "Modal'da ayrık mod"): ``modal run --detach`` of an orchestrator is cancelled when the
client disconnects. A ``spawn`` on a deployed app is not. Run with the modal-client venv from the repository root:

    modal deploy thesis/experiments/08_baseline_routers/embed_modal.py
    python -I thesis/experiments/08_baseline_routers/embed_spawn.py embed --name primary
    python -I thesis/experiments/08_baseline_routers/embed_spawn.py sensitivity --name sens500
    python -I thesis/experiments/08_baseline_routers/embed_spawn.py embed --name causal --causal   # only if the
                                                     # preregistered second-variant rule applies

The text file must already be on the volume (``modal run .../embed_modal.py::upload --which full``). Outputs land in
the volume ``e08-io`` under ``/out/<name>/``; fetch with ``modal run .../embed_modal.py::fetch --name <name>``.
Stop the deployed app afterwards (``modal app stop e08-gte``).
"""

import argparse
import json
from pathlib import Path

import modal

EXPERIMENT = Path(__file__).resolve().parent
APP_NAME = "e08-gte"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("function", choices=("embed", "sensitivity"))
    parser.add_argument("--name", required=True)
    parser.add_argument("--causal", action="store_true", help="embed: causal attention (second variant only)")
    parser.add_argument("--dtype", default="bf16", choices=("bf16", "fp32"))
    args = parser.parse_args()
    info = json.loads((EXPERIMENT / "results" / "texts_manifest.json").read_text(encoding="utf-8"))["full"]
    job = dict(texts=info["file"], texts_json_sha256=info["json_sha256"], name=args.name, dtype=args.dtype,
               causal=args.causal, order="length", checks=args.function == "embed")
    call = modal.Function.from_name(APP_NAME, args.function).spawn(job)
    print(json.dumps(dict(function=args.function, call=call.object_id, job=job)), flush=True)


if __name__ == "__main__":
    main()
