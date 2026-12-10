"""E08 texts and gte-Qwen2-7B-instruct embeddings: the text list, the embedding files, verification, alignment.

* ``build_texts``: every unique prompt of the seven runs (E06 row order of first appearance) followed by the
  GraphRouter descriptions (20 models in candidate order, 16 tasks sorted, the constant task text). Each entry has
  the SHA-256 of its UTF-8 text; the list digest identifies the whole list.
* The text file (``inputs/e08_texts.jsonl.xz``) holds benchmark prompt text, so like E07's input file it is never
  committed (``inputs/`` is gitignored); ``results/texts_manifest.json`` (committed) records its hashes.
* Embedding files live in ``.cache/embeddings/<name>/`` (gitignored): ``embeddings.npy`` (float32, one row per text
  in text-file order) and ``meta.json`` (written on Modal). ``results/embedding_manifest_<name>.json`` (committed)
  records the SHA-256 of both and the checks.
* ``record_matrix`` aligns embedding rows to the E07 frame rows by exact text; every row is checked by SHA-256.
"""

import hashlib
import json
import lzma
from pathlib import Path

import numpy as np
import yaml

from e08_common import (DESCRIPTIONS, EMBED_DIM, _atomic, array_sha256, file_sha256, read_json, stable_hash,
                        text_sha256, utc_now)

TEXT_FORMAT = "e08-texts/1"
KINDS = ("prompt", "model_description", "task_description", "constant_task")
NORM_TOLERANCE = 0.02  # bf16 pooling + normalization: |norm - 1| stays far below this


def sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_descriptions(path=DESCRIPTIONS, models=None, datasets=None):
    doc = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    out = dict(models=dict(doc["models"]), tasks=dict(doc["tasks"]), constant_task=str(doc["constant_task"]),
               file_sha256=text_sha256(path))
    if models is not None and list(out["models"]) != list(models):
        raise ValueError("graphrouter_descriptions.yaml models differ from the candidate order")
    if datasets is not None and set(datasets) - set(out["tasks"]):
        raise ValueError(f"Missing task descriptions: {sorted(set(datasets) - set(out['tasks']))}")
    for text in [*out["models"].values(), *out["tasks"].values(), out["constant_task"]]:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Empty description")
    return out


def build_texts(frame, models, descriptions):
    entries, seen = [], set()
    for prompt in frame.prompt:
        if prompt in seen:
            continue
        seen.add(prompt)
        entries.append(dict(kind="prompt", key="prompt", text=prompt))
    for model in models:
        entries.append(dict(kind="model_description", key=model, text=descriptions["models"][model]))
    for task in sorted(descriptions["tasks"]):
        entries.append(dict(kind="task_description", key=task, text=descriptions["tasks"][task]))
    entries.append(dict(kind="constant_task", key="constant_task", text=descriptions["constant_task"]))
    texts = [e["text"] for e in entries]
    if len(set(texts)) != len(texts):
        raise ValueError("A description text equals a prompt or another description")
    for i, entry in enumerate(entries):
        entry["i"] = i
        entry["sha256"] = sha256_text(entry["text"])
    return entries


def smoke_subset(entries, n=50, n_longest=10, seed=0):
    """The Modal smoke texts: the ``n_longest`` longest prompts (characters), two model descriptions, one task
    description and random other prompts (seeded); entries keep their position ``i`` in the full list."""
    prompts = [e for e in entries if e["kind"] == "prompt"]
    longest = sorted(prompts, key=lambda e: (-len(e["text"]), e["i"]))[:n_longest]
    chosen = {e["i"] for e in longest}
    extra = [e for e in entries if e["kind"] == "model_description"][:2]
    extra += [e for e in entries if e["kind"] == "task_description"][:1]
    chosen |= {e["i"] for e in extra}
    rest = [e for e in prompts if e["i"] not in chosen]
    rng = np.random.default_rng(seed)
    for k in rng.choice(len(rest), size=n - len(chosen), replace=False):
        chosen.add(rest[int(k)]["i"])
    return [entries[i] for i in sorted(chosen)]


def texts_digest(entries):
    return hashlib.sha256("\n".join(e["sha256"] for e in entries).encode()).hexdigest()


def serialize_texts(entries, subset_of=None):
    header = dict(format=TEXT_FORMAT, count=len(entries), digest=texts_digest(entries))
    if subset_of:
        header["subset_of"] = subset_of
    lines = [json.dumps(header, sort_keys=True, ensure_ascii=False, separators=(",", ":"))]
    lines += [json.dumps({k: e[k] for k in ("i", "kind", "key", "sha256", "text")}, sort_keys=True,
                         ensure_ascii=False, separators=(",", ":")) for e in entries]
    return ("\n".join(lines) + "\n").encode("utf-8")


def write_texts(path, entries, subset_of=None):
    data = serialize_texts(entries, subset_of)
    packed = lzma.compress(data, format=lzma.FORMAT_XZ, check=lzma.CHECK_CRC64, preset=9 | lzma.PRESET_EXTREME)
    _atomic(path, lambda tmp: tmp.write_bytes(packed))
    return dict(file=Path(path).name, file_sha256=file_sha256(path), file_bytes=len(packed),
                json_sha256=hashlib.sha256(data).hexdigest(), json_bytes=len(data), count=len(entries),
                digest=texts_digest(entries), kinds={k: sum(e["kind"] == k for e in entries) for k in KINDS},
                serialization="JSON lines (header + one object per text), sort_keys, ensure_ascii=False, UTF-8",
                compression="lzma FORMAT_XZ, CHECK_CRC64, preset 9 | PRESET_EXTREME",
                reference_hash="json_sha256 (xz bytes may differ between liblzma versions)")


def read_texts(path):
    with lzma.open(path, "rb") as stream:
        data = stream.read()
    lines = data.decode("utf-8").splitlines()
    header = json.loads(lines[0])
    if header.get("format") != TEXT_FORMAT:
        raise ValueError(f"Unexpected text file format: {header.get('format')}")
    entries = [json.loads(line) for line in lines[1:]]
    for i, entry in enumerate(entries):
        if (entry["i"] != i and not header.get("subset_of")) or sha256_text(entry["text"]) != entry["sha256"]:
            raise ValueError(f"Text entry {i} does not match its SHA-256")
    if len(entries) != header["count"] or texts_digest(entries) != header["digest"]:
        raise ValueError("Text file digest mismatch")
    return entries, hashlib.sha256(data).hexdigest()


def check_texts_against(entries, frame, models, descriptions):
    """The text file must be exactly what build_texts produces from the inputs and descriptions."""
    expected = build_texts(frame, models, descriptions)
    same = [(e["kind"], e["key"], e["text"]) for e in expected] == [(e["kind"], e["key"], e["text"]) for e in entries]
    if texts_digest(expected) != texts_digest(entries) or not same:
        raise ValueError("The text file differs from the text list built from the inputs and the descriptions")
    return texts_digest(entries)


# ------------------------------------------------------------------------------------------------- embeddings

class EmbeddingTable:
    """Embedding rows aligned to the text list (row i = entries[i])."""

    def __init__(self, entries, matrix, name="", meta=None):
        matrix = np.asarray(matrix)
        if matrix.ndim != 2 or len(matrix) != len(entries):
            raise ValueError(f"Embedding matrix shape {matrix.shape} does not match {len(entries)} texts")
        self.entries, self.matrix, self.name, self.meta = entries, matrix, name, meta or {}
        self.row_of_sha = {e["sha256"]: i for i, e in enumerate(entries)}
        self.row_of_text = {e["text"]: i for i, e in enumerate(entries)}
        self.row_of_key = {(e["kind"], e["key"]): i for i, e in enumerate(entries) if e["kind"] != "prompt"}

    @property
    def dim(self):
        return self.matrix.shape[1]

    def rows_for_texts(self, texts):
        try:
            return np.asarray([self.row_of_text[t] for t in texts], dtype=np.int64)
        except KeyError as error:
            raise KeyError("A text has no embedding row") from error

    def for_texts(self, texts):
        return self.matrix[self.rows_for_texts(texts)]

    def by_text(self, texts=None):
        """text -> vector for the cache-only generator / Avengers' class-level cache."""
        keys = self.row_of_text if texts is None else dict.fromkeys(texts)
        return {t: self.matrix[self.row_of_text[t]] for t in keys}

    def description(self, kind, key):
        return self.matrix[self.row_of_key[(kind, key)]]

    def model_matrix(self, models):
        return np.stack([self.description("model_description", m) for m in models])


def record_matrix(frame, table):
    """[n_frame_rows, dim] embeddings in E07 frame order, each row checked by the SHA-256 of its prompt."""
    rows = table.rows_for_texts(frame.prompt.tolist())
    shas = [table.entries[r]["sha256"] for r in rows]
    for prompt, sha in zip(frame.prompt, shas):
        if sha256_text(prompt) != sha:
            raise ValueError("Embedding row and record prompt disagree")
    return table.matrix[rows], rows


def verify_matrix(matrix, expected_rows, dim=EMBED_DIM, norm_tolerance=NORM_TOLERANCE):
    matrix = np.asarray(matrix)
    problems = []
    if matrix.dtype != np.float32:
        problems.append(f"dtype {matrix.dtype}")
    if matrix.shape != (expected_rows, dim):
        problems.append(f"shape {matrix.shape}, expected {(expected_rows, dim)}")
    if not np.isfinite(matrix).all():
        problems.append("non-finite values")
    norms = np.linalg.norm(matrix.astype(np.float64), axis=1)
    if len(norms) and float(np.abs(norms - 1).max()) > norm_tolerance:
        problems.append(f"L2 norm off by {float(np.abs(norms - 1).max()):.4g}")
    stats = dict(norm_min=float(norms.min()) if len(norms) else None, norm_max=float(norms.max()) if len(norms) else None,
                 norm_mean=float(norms.mean()) if len(norms) else None)
    return problems, stats


def import_embeddings(source_dir, entries, texts_json_sha256):
    """Check a fetched Modal output folder (embeddings.npy + meta.json) against the text list. Returns
    (table, manifest)."""
    source_dir = Path(source_dir)
    matrix = np.load(source_dir / "embeddings.npy", allow_pickle=False)
    meta = json.loads((source_dir / "meta.json").read_text(encoding="utf-8"))
    problems, stats = verify_matrix(matrix, len(entries))
    if meta.get("texts_digest") != texts_digest(entries):
        problems.append("meta texts_digest differs from the local text list")
    if meta.get("texts_json_sha256") != texts_json_sha256:
        problems.append("meta texts_json_sha256 differs from the local text file")
    if meta.get("subset") not in (None, "all"):
        problems.append(f"subset {meta.get('subset')} is not the full list")
    if meta.get("embeddings_sha256") and meta["embeddings_sha256"] != file_sha256(source_dir / "embeddings.npy"):
        problems.append("embeddings.npy SHA-256 differs from meta.json")
    if problems:
        raise ValueError(f"Embedding import refused: {problems}")
    manifest = dict(name=source_dir.name, imported_utc=utc_now(), rows=int(matrix.shape[0]), dim=int(matrix.shape[1]),
                    dtype=str(matrix.dtype), embeddings_file_sha256=file_sha256(source_dir / "embeddings.npy"),
                    embeddings_array_sha256=array_sha256(matrix), meta_file_sha256=file_sha256(source_dir / "meta.json"),
                    texts_digest=texts_digest(entries), texts_json_sha256=texts_json_sha256, norms=stats,
                    meta={k: v for k, v in meta.items() if k not in ("token_counts",)},
                    storage="gitignored .cache/embeddings/<name>/ and the Modal volume e08-io; not in Git")
    return EmbeddingTable(entries, matrix, source_dir.name, meta), manifest


def load_table(paths, name, entries):
    """The embedding table of an imported variant, checked against its committed manifest."""
    manifest = read_json(paths.results / f"embedding_manifest_{name}.json")
    folder = paths.embeddings(name)
    if file_sha256(folder / "embeddings.npy") != manifest["embeddings_file_sha256"]:
        raise ValueError(f"{folder / 'embeddings.npy'} differs from its manifest")
    if manifest["texts_digest"] != texts_digest(entries):
        raise ValueError("Embedding manifest belongs to another text list")
    if file_sha256(folder / "meta.json") != manifest["meta_file_sha256"]:
        raise ValueError(f"{folder / 'meta.json'} differs from its manifest")
    matrix = np.load(folder / "embeddings.npy", allow_pickle=False)
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    return EmbeddingTable(entries, matrix, name, meta), manifest


def standin_table(entries, dim=EMBED_DIM, seed=0):
    """Deterministic random unit vectors (smoke tests and unit tests only; never used for a real run). Each text's
    vector depends only on its SHA-256 and the seed, so subsets agree with the full list."""
    rows = []
    for e in entries:
        rng = np.random.default_rng([seed, int(e["sha256"][:15], 16)])
        v = rng.standard_normal(dim)
        rows.append(v / np.linalg.norm(v))
    return EmbeddingTable(entries, np.asarray(rows, dtype=np.float32), f"standin_seed{seed}",
                          dict(standin=True, seed=seed, digest=stable_hash([seed, texts_digest(entries)])))


__all__ = ["sha256_text", "load_descriptions", "build_texts", "texts_digest", "write_texts", "read_texts",
           "check_texts_against", "smoke_subset", "EmbeddingTable", "record_matrix", "verify_matrix", "import_embeddings", "load_table",
           "standin_table"]
