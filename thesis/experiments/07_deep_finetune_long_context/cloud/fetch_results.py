"""Download the small E07 result files from the Modal Volume ``e07-runs`` (run locally, modal-client venv).

``--tag <tag>`` (one 2x2, e.g. l40s_full_bf16_gc2048):

* ``results/**``, ``artifacts/probs_*.npz``, ``artifacts/*.csv.gz`` -> the experiment folder (default ``--dest``),
  where ``run.py --stage eval`` reads them and from where they are committed. A file tracked by Git is never
  overwritten (identical content is skipped; different content stops the download).
* ``live_logs/*`` (stage logs and the per-attempt ``modal_<stage>.log`` records) -> ``--log-dir`` (default
  ``%TEMP%/e07_cloud_logs/<tag>``), from where ``run.py --stage logs --log-dir ... --log-subdir run_<gpu>``
  copies them into ``logs/``.

``--path <folder>`` (e.g. ``smoke/l40s_full_bf16_gc2048_<sha7>`` or ``bench``): the same small files, kept in their
volume layout under ``--dest`` (default ``%TEMP%/e07_cloud_fetch/<folder>``).

Never downloaded: ``artifacts/checkpoints/**`` (frozen heads; the 1.6 GB fp32 ``arcc`` checkpoints), ``.cache/**``
(52 MB feature caches; per-run probabilities unless ``--with-run-cache``), temp files, anything above ``--max-mb``.
Files whose local copy has the remote size and modification time are skipped, so it can be re-run during a stage.
"""

import argparse
import fnmatch
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXPERIMENT = HERE.parent
REPO = HERE.parents[3]
RESULTS = ["results/*", "artifacts/probs_*.npz", "artifacts/*.csv.gz"]
LOGS = ["live_logs/*"]
SMOKE = ["out/results/*", "out/artifacts/probs_*.npz", "out/artifacts/*.csv.gz", "*.json"]
RUN_CACHE = [".cache/runs/*.npz", ".cache/lr_selection/*.npz", "out/.cache/runs/*.npz"]
EXCLUDE = ["*artifacts/checkpoints/*", "*.tmp", "*/.*.tmp"]


def tracked_files():
    out = subprocess.run(["git", "-C", str(REPO), "ls-files", "-z", "--", str(EXPERIMENT)], capture_output=True,
                         check=True).stdout
    return {(REPO / p).resolve() for p in out.decode("utf-8").split("\0") if p}


def matches(rel, patterns):
    return any(fnmatch.fnmatch(rel, p) for p in patterns)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--tag", help="one 2x2 output root, /runs/<tag>")
    target.add_argument("--path", help="any folder of the volume, e.g. smoke/<tag>_<sha7> or bench")
    parser.add_argument("--dest", type=Path, help="default: the experiment folder (--tag) or a temp folder (--path)")
    parser.add_argument("--log-dir", type=Path, help="--tag only; default %%TEMP%%/e07_cloud_logs/<tag>")
    parser.add_argument("--max-mb", type=float, default=20.0)
    parser.add_argument("--with-run-cache", action="store_true", help="also .cache/runs/*.npz (~0.4 MB each)")
    parser.add_argument("--list", action="store_true", help="only list what would be downloaded")
    args = parser.parse_args()

    import modal
    from modal.volume import FileEntryType

    volume = modal.Volume.from_name("e07-runs", version=2)
    root = (args.tag or args.path).strip("/")
    temp = Path(tempfile.gettempdir())
    if args.tag:
        dest = args.dest or EXPERIMENT
        log_dir = args.log_dir or temp / "e07_cloud_logs" / root
        wanted = RESULTS + LOGS
    else:
        dest = args.dest or temp / "e07_cloud_fetch" / root
        log_dir = None
        wanted = RESULTS + LOGS + SMOKE
    if args.with_run_cache:
        wanted = wanted + RUN_CACHE
    tracked = tracked_files()

    entries = [e for e in volume.listdir(f"/{root}", recursive=True) if e.type == FileEntryType.FILE]
    plan, skipped = [], []
    for entry in entries:
        rel = entry.path.strip("/")[len(root):].strip("/")
        if not matches(rel, wanted) or matches(rel, EXCLUDE):
            skipped.append((rel, entry.size, "excluded"))
            continue
        if entry.size > args.max_mb * 2 ** 20:
            skipped.append((rel, entry.size, "too large"))
            continue
        if log_dir is not None and matches(rel, LOGS):
            local = log_dir / rel[len("live_logs/"):]
        else:
            local = dest / rel
        plan.append((rel, entry, local))

    got = unchanged = 0
    for rel, entry, local in plan:
        if local.exists() and local.stat().st_size == entry.size and int(local.stat().st_mtime) == int(entry.mtime):
            unchanged += 1
            continue
        if args.list:
            print(f"would get {rel} -> {local} ({entry.size:,} B)")
            continue
        local.parent.mkdir(parents=True, exist_ok=True)
        tmp = local.with_name(f".{local.name}.part")
        with open(tmp, "wb") as stream:
            volume.read_file_into_fileobj(entry.path, stream)
        if local.resolve() in tracked:
            if local.read_bytes() == tmp.read_bytes():
                tmp.unlink()
                unchanged += 1
                continue
            tmp.unlink()
            sys.exit(f"{local} is tracked by Git and differs from the cloud copy; refusing to overwrite it")
        os.replace(tmp, local)
        os.utime(local, (entry.mtime, entry.mtime))
        got += 1
        print(f"got {rel} ({entry.size:,} B)")
    print(f"/{root}: {len(plan)} wanted files, {got} downloaded, {unchanged} unchanged -> {dest}"
          + (f" (logs -> {log_dir})" if log_dir else ""))
    for rel, size, why in skipped:
        if why == "too large" or size > 2 ** 20:
            print(f"not downloaded ({why}): {rel} ({size / 2 ** 20:.1f} MiB)", file=sys.stderr)


if __name__ == "__main__":
    main()
