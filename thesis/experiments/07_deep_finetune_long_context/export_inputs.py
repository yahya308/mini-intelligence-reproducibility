"""Write E07's self-contained input file: keys, prompts, 20 outcomes and the seven runs' row indices.

The file lets every E07 stage run without the local LLMRouterBench ``data/`` folder (e.g. on a cloud GPU):
``run.py --inputs <file>``. Content comes from E06's own loader and inner partition and is verified against the
hashes E06 recorded before it is written.

**Privacy.** The file contains benchmark prompt text (GPQA asks that its questions not be published in plain text).
It is never committed (``inputs/`` is in the E07 ``.gitignore``) and is moved to a cloud machine only by a private
transfer (e.g. a Modal Volume upload, see CLOUD.md). Only the manifest is tracked.

**Reproducible.** The file holds only data: no timestamp, no Git state. The JSON is serialized with sorted keys and
fixed separators and compressed with a fixed xz preset, so the same inputs give the same bytes. The manifest
(default ``results/inputs_manifest.json``) records the creation time, the Git state, the SHA-256 of the xz file and
of the uncompressed JSON (xz bytes could differ between liblzma versions; the JSON hash is the reference).

    python -X utf8 export_inputs.py [--out PATH] [--manifest PATH]
"""

import argparse
import hashlib
import json
import lzma
import sys
from pathlib import Path

import numpy as np

from datasource import EXPORT_FORMAT, keys_sha256, load_context, prompts_sha256, score_matrix_sha256
from pipeline import EXPERIMENT, SPLIT_ORDER, begin_stage, file_sha256, index_sha256, utc_now, write_json

DEFAULT_OUT = EXPERIMENT / "inputs" / "e07_inputs.json.xz"
DEFAULT_MANIFEST = EXPERIMENT / "results" / "inputs_manifest.json"
XZ_PRESET = 9 | lzma.PRESET_EXTREME
XZ_CHECK = lzma.CHECK_CRC64
PARTS = ("train", "test", "fit", "valid")


def serialize(doc):
    """Deterministic JSON text: sorted keys, no whitespace, UTF-8 characters kept."""
    return json.dumps(doc, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def document(ctx):
    frame, models = ctx.frame, ctx.models
    labels = frame[models].to_numpy(dtype=np.int64)
    return {
        "format": EXPORT_FORMAT,
        "source": "E06 data.load_data() and train.inner_partition(); verified against E06 recorded hashes",
        "models": models,
        "rows": {"dataset_id": frame.dataset_id.tolist(), "split": frame.split.tolist(),
                 "record_index": frame.record_index.astype(int).tolist(), "prompt": frame.prompt.tolist(),
                 "labels": ["".join(map(str, row)) for row in labels]},
        "splits": {label: {"seed": int(part["seed"]),
                           **{name: np.asarray(part[name]).astype(int).tolist() for name in PARTS}}
                   for label, part in ctx.parts.items()},
        "checks": {"keys_sha256": keys_sha256(frame), "score_matrix_sha256": score_matrix_sha256(frame, models),
                   "prompts_sha256": prompts_sha256(frame.prompt),
                   "index_sha256": {label: {name: index_sha256(part[name]) for name in PARTS}
                                    for label, part in ctx.parts.items()}},
    }


def export(out, manifest, require_clean=True):
    record = begin_stage("export_inputs", require_clean)
    record["script"] = "export_inputs.py"
    ctx = load_context("bench")
    doc = document(ctx)
    if set(doc["splits"]) != set(SPLIT_ORDER):
        raise ValueError("Unexpected split labels")
    text = serialize(doc).encode("utf-8")
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f".{out.name}.tmp")
    tmp.write_bytes(lzma.compress(text, format=lzma.FORMAT_XZ, check=XZ_CHECK, preset=XZ_PRESET))
    tmp.replace(out)
    again = load_context(str(out))  # the file alone must give the same verified context
    if not again.frame.equals(ctx.frame) or any(
            not np.array_equal(again.parts[k][n], ctx.parts[k][n]) for k in SPLIT_ORDER for n in PARTS):
        raise ValueError("Export round trip differs")
    info = dict(record, file=out.name, file_sha256=file_sha256(out), file_bytes=out.stat().st_size,
                json_sha256=hashlib.sha256(text).hexdigest(), json_bytes=len(text),
                serialization="json.dumps(sort_keys=True, separators=(',', ':'), ensure_ascii=False), UTF-8",
                compression=f"lzma.compress(FORMAT_XZ, CHECK_CRC64, preset 9 | PRESET_EXTREME), Python "
                            f"{sys.version.split()[0]}",
                reference_hash="json_sha256 (xz bytes may differ between liblzma versions)",
                rows=len(ctx.frame), models=ctx.models, checks=doc["checks"], e06_checks=ctx.source["e06_checks"],
                split_sizes={k: {n: len(p[n]) for n in PARTS} for k, p in ctx.parts.items()},
                privacy="contains benchmark prompt text: never committed; move only by private transfer",
                finished_utc=utc_now())
    write_json(manifest, info)
    print(f"Wrote {out} ({info['file_bytes']:,} bytes, sha256 {info['file_sha256']}; "
          f"JSON {info['json_bytes']:,} bytes, sha256 {info['json_sha256']})", flush=True)
    return info


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--allow-dirty", action="store_true", help="only for tests writing into a temp folder")
    args = parser.parse_args(argv)
    if not sys.flags.utf8_mode:
        raise RuntimeError("Run with python -X utf8")
    export(args.out, args.manifest, require_clean=not args.allow_dirty)


if __name__ == "__main__":
    main()
