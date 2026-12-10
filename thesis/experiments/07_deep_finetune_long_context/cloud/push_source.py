"""Upload the E07 sources of one Git commit to the Modal Volume ``e07-src`` (run locally, modal-client venv).

What is uploaded is a Git pack, not loose files: the commit object, every tree object of the commit (46 trees,
~12 KB) and the blobs of the paths in ``e07_paths.txt`` only. In the cloud ``modal_e07.prepare_repo`` indexes the
pack into an empty repository and makes a shallow, sparse checkout of the commit, so ``git rev-parse HEAD`` is the
real commit and ``git status`` is clean (paths outside the list are skip-worktree, i.e. "not checked out"). Git
recomputes every object id from its content, so the checked-out files are cryptographically tied to the commit.

Only objects the volume does not already have are packed (each uploaded pack is listed in a ``.objects`` file), so
after the first upload (~5 MB) a later commit costs only its changed blobs and trees (a few KB).

Every top-level ``.py`` file of the E07 folder at the commit is added to the list automatically (new modules need
no list edit; other new dependencies: rerun ``trace_deps.py`` and update ``e07_paths.txt``).

The input file ``inputs/e07_inputs.json.xz`` is not in Git (benchmark prompt text). The local file is checked
against the commit's ``results/inputs_manifest.json`` (uncompressed-JSON SHA-256 = the reference; the xz SHA-256 is
compared too), uploaded once to ``/files/<xz sha256>`` of the private volume (only the account owner can read it)
and copied into the checkout in the cloud, where both hashes are checked again (``modal_e07.check_input``).

    python push_source.py --commit <rev> [--repo <adaptive-llm-routing>] [--dry-run]
"""

import argparse
import hashlib
import io
import json
import lzma
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
VOLUME = "e07-src"
INPUT = "thesis/experiments/07_deep_finetune_long_context/inputs/e07_inputs.json.xz"
INPUT_MANIFEST = "thesis/experiments/07_deep_finetune_long_context/results/inputs_manifest.json"
E07 = "thesis/experiments/07_deep_finetune_long_context/"


def git(repo, *args, data=None):
    return subprocess.run(["git", "-c", "core.autocrlf=false", "-C", str(repo), *args], input=data,
                          capture_output=True, check=True).stdout


def read_paths(path):
    lines = [line.strip() for line in Path(path).read_text(encoding="utf-8").splitlines()]
    return [line for line in lines if line and not line.startswith("#")]


def tree_entries(repo, commit):
    """path -> (mode, type, oid) for every blob and tree of the commit (recursive)."""
    out = {}
    for record in git(repo, "ls-tree", "-r", "-t", "-z", "--full-tree", commit).split(b"\0"):
        if not record:
            continue
        meta, path = record.split(b"\t", 1)
        mode, kind, oid = meta.decode().split()
        out[path.decode("utf-8")] = (mode, kind, oid)
    return out


def remote_objects(volume):
    """Object ids already on the volume (union of every uploaded pack's .objects list)."""
    present, packs = set(), []
    try:
        entries = volume.listdir("/packs")
    except Exception:  # the folder does not exist yet
        return present, packs
    for entry in entries:
        name = entry.path.rsplit("/", 1)[-1]
        if name.endswith(".objects"):
            data = b"".join(volume.read_file(f"/packs/{name}"))
            present.update(data.decode().split())
            packs.append(name[:-len(".objects")])
    return present, packs


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo", type=Path, default=HERE.parents[3], help="repository root (default: this checkout)")
    parser.add_argument("--commit", default="HEAD")
    parser.add_argument("--paths", type=Path, default=HERE / "e07_paths.txt")
    parser.add_argument("--input", default=INPUT, help="repo-relative input file (tracked or a local untracked file)")
    parser.add_argument("--dry-run", action="store_true", help="build the pack and manifest, upload nothing")
    args = parser.parse_args()

    commit = git(args.repo, "rev-parse", "--verify", f"{args.commit}^{{commit}}").decode().strip()
    entries = tree_entries(args.repo, commit)
    listed = read_paths(args.paths)
    e07_py = sorted(p for p, (_, kind, _) in entries.items()
                    if kind == "blob" and p.startswith(E07) and "/" not in p[len(E07):] and p.endswith(".py"))
    paths = list(dict.fromkeys([*listed, *e07_py]))
    untracked_input = args.input not in entries
    if untracked_input:
        paths = [p for p in paths if p != args.input]
    missing = [p for p in paths if p not in entries or entries[p][1] != "blob"]
    if missing:
        sys.exit(f"Listed paths that are not blobs in {commit} (update e07_paths.txt): {missing}")

    files = {}
    for path in paths:
        content = git(args.repo, "cat-file", "blob", entries[path][2])
        files[path] = dict(oid=entries[path][2], mode=entries[path][0], bytes=len(content),
                           sha256=hashlib.sha256(content).hexdigest())
    if untracked_input:
        data = (args.repo / args.input).read_bytes()
        input_info = dict(path=args.input, tracked=False, bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
    else:
        data = git(args.repo, "cat-file", "blob", entries[args.input][2])
        input_info = dict(path=args.input, tracked=True, **{k: files[args.input][k] for k in ("bytes", "sha256")})
    input_info["json_sha256"] = hashlib.sha256(lzma.decompress(data)).hexdigest()
    if INPUT_MANIFEST not in entries:
        sys.exit(f"{INPUT_MANIFEST} is not in {commit}: the input file cannot be checked")
    recorded = json.loads(git(args.repo, "show", f"{commit}:{INPUT_MANIFEST}"))
    json_ok = input_info["json_sha256"] == recorded.get("json_sha256")
    xz_ok = input_info["sha256"] == recorded.get("file_sha256")
    if "json_sha256" in recorded and not json_ok:
        sys.exit(f"{args.input}: uncompressed JSON SHA-256 differs from {INPUT_MANIFEST} at {commit}")
    if "json_sha256" not in recorded and not xz_ok:
        sys.exit(f"{args.input}: SHA-256 differs from {INPUT_MANIFEST} at {commit}")
    if not xz_ok:
        print(f"note: xz bytes differ from the manifest (other liblzma?); the JSON SHA-256 matches")
    input_info.update(checked_against=INPUT_MANIFEST, json_sha256_matches=json_ok, xz_sha256_matches=xz_ok)
    if not untracked_input:
        data = None  # the tracked input is already in the pack

    root_tree = git(args.repo, "rev-parse", f"{commit}^{{tree}}").decode().strip()
    needed = {commit, root_tree} | {oid for _, kind, oid in entries.values() if kind == "tree"}
    needed |= {files[p]["oid"] for p in paths}

    manifest = dict(format="e07-src/1", commit=commit, root_tree=root_tree,
                    commit_subject=git(args.repo, "log", "-1", "--format=%s", commit).decode().strip(),
                    created_utc=datetime.now(timezone.utc).isoformat(), input=input_info,
                    input_sha256=input_info["sha256"], paths=files, objects=sorted(needed))

    import modal

    volume = modal.Volume.from_name(VOLUME, create_if_missing=True, version=2)
    present, packs = remote_objects(volume)
    todo = sorted(needed - present)
    upload_input = False
    if untracked_input:
        try:
            have = {e.path.rsplit("/", 1)[-1] for e in volume.listdir("/files")}
        except Exception:
            have = set()
        upload_input = input_info["sha256"] not in have
    pack = git(args.repo, "pack-objects", "--stdout", data=("\n".join(todo) + "\n").encode()) if todo else b""
    name = f"pack-{hashlib.sha1(pack).hexdigest()}" if todo else None
    print(f"commit {commit} ({manifest['commit_subject']})")
    print(f"{len(paths)} files, {sum(f['bytes'] for f in files.values()):,} bytes raw; {len(needed)} objects needed, "
          f"{len(needed) - len(todo)} already on volume '{VOLUME}', {len(todo)} to upload ({len(pack):,} bytes packed)")
    if untracked_input:
        print(f"untracked input {args.input}: {input_info['bytes']:,} bytes, "
              f"{'to upload' if upload_input else 'already on the volume'}")
    if args.dry_run:
        print("dry run: nothing uploaded")
        return
    with volume.batch_upload(force=True) as batch:
        if todo:
            batch.put_file(io.BytesIO(pack), f"/packs/{name}.pack")
            batch.put_file(io.BytesIO(("\n".join(todo) + "\n").encode()), f"/packs/{name}.objects")
        if upload_input:
            batch.put_file(io.BytesIO(data), f"/files/{input_info['sha256']}")
        batch.put_file(io.BytesIO(json.dumps(manifest, indent=1).encode()), f"/commits/{commit}.json")
    print(f"uploaded {'/packs/' + name + '.pack and ' if todo else ''}/commits/{commit}.json")
    print(f"launch with: --commit {commit}")


if __name__ == "__main__":
    main()
