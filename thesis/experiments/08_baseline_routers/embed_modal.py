"""E08 gte-Qwen2-7B-instruct embeddings on Modal (README "Gömmeler"; commands in "Yeniden çalıştırma").

Run from the repository root with the separate modal-client venv (``PYTHONIOENCODING=utf-8``), e.g.

    modal run    <E08>/embed_modal.py::upload --which smoke50        # private text file -> volume e08-io (small)
    modal run    <E08>/embed_modal.py::download                      # CPU only: model snapshot -> volume e08-hf
    modal run    <E08>/embed_modal.py::smoke                         # L40S: 50 texts + pooling / EOS / path checks
    modal run    <E08>/embed_modal.py::upload --which full           # the full list (~2 MB), before the real run
    modal deploy <E08>/embed_modal.py                                # real run: deploy, then spawn (client-independent)
    python -I    <E08>/embed_spawn.py embed --name primary
    python -I    <E08>/embed_spawn.py sensitivity --name sens500
    modal run    <E08>/embed_modal.py::fetch --name primary          # -> .cache/embeddings/primary/
    modal app stop e08-gte                                           # afterwards; delete volume e08-hf when done

Model: ``Alibaba-NLP/gte-Qwen2-7B-instruct`` at revision ``a8d08b3`` (pinned; files verified against the Hub's
SHA-256 / git blob ids). Official sentence-transformers path: Transformer (remote code ``modeling_qwen.Qwen2Model``,
``is_causal=False`` = bidirectional attention, SDPA) -> last-token pooling (the appended EOS token) -> L2 normalize;
no instruction prefix; no truncation (max_seq_length 32,768; our longest text is ~3k tokens); weights cast to
bfloat16. The image pins the versions the model card was tested with (sentence-transformers 2.7.0, transformers
4.41.2) because the remote code imports transformers internals that changed in 5.x.

Only this file, the private text files and small JSON/NumPy results move between the laptop and Modal; the 30.5 GB
snapshot goes from the Hugging Face Hub to the ``e08-hf`` volume inside Modal (CPU function, no GPU time).
Module level imports only ``modal`` and the standard library (the local client venv has nothing else).
"""

import hashlib
import io
import json
import os
from pathlib import Path

import modal

APP_NAME = "e08-gte"
MODEL_ID = "Alibaba-NLP/gte-Qwen2-7B-instruct"
REVISION = "a8d08b36ada9cacfe34c4d6f80957772a025daf2"
HF, IO = "/hf", "/io"
MODEL_DIR = f"{HF}/gte-qwen2-7b-instruct/{REVISION}"
EXPERIMENT = Path(__file__).resolve().parent
GPU = "L40S"
EMBED_DIM = 3584
EOS_ID = 151643
TEXT_FORMAT = "e08-texts/1"
SENSITIVITY_N = 500
BATCH_TOKENS = 16384  # padded tokens per batch (length-sorted batches); batch order is checked by the sensitivity job
MAX_BATCH = 64

PINS = ["transformers==4.41.2", "sentence-transformers==2.7.0", "tokenizers==0.19.1", "safetensors==0.4.3",
        "huggingface_hub==0.23.4", "numpy==1.26.4", "scikit-learn==1.4.2", "scipy==1.13.1"]
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.3.1", index_url="https://download.pytorch.org/whl/cu121")
    .pip_install(*PINS)
    .run_commands("python -m pip check", "python -m pip freeze --all > /root/image_pip_freeze.txt")
    .env({"PYTHONDONTWRITEBYTECODE": "1", "PYTHONUNBUFFERED": "1", "HF_HUB_DISABLE_TELEMETRY": "1",
          "TOKENIZERS_PARALLELISM": "false"})
)
hf_vol = modal.Volume.from_name("e08-hf", create_if_missing=True, version=2)
io_vol = modal.Volume.from_name("e08-io", create_if_missing=True, version=2)
app = modal.App(APP_NAME, image=image)


# ------------------------------------------------------------------------------------------------- helpers

def git_blob_sha1(data):
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def read_text_file(path, expected_json_sha256=None):
    """The E08 text file (xz JSON lines: header + one entry per text); every entry checked by its SHA-256."""
    import lzma

    data = lzma.decompress(Path(path).read_bytes())
    json_sha = hashlib.sha256(data).hexdigest()
    if expected_json_sha256 and json_sha != expected_json_sha256:
        raise ValueError(f"text file JSON SHA-256 {json_sha} != expected {expected_json_sha256}")
    lines = data.decode("utf-8").splitlines()
    header = json.loads(lines[0])
    if header.get("format") != TEXT_FORMAT:
        raise ValueError(f"unexpected format {header.get('format')}")
    entries = [json.loads(line) for line in lines[1:]]
    for e in entries:
        if hashlib.sha256(e["text"].encode("utf-8")).hexdigest() != e["sha256"]:
            raise ValueError(f"text {e['i']} does not match its SHA-256")
    digest = hashlib.sha256("\n".join(e["sha256"] for e in entries).encode()).hexdigest()
    if digest != header["digest"] or len(entries) != header["count"]:
        raise ValueError("text file digest mismatch")
    return header, entries, json_sha


def environment():
    import subprocess
    import sys

    import sentence_transformers
    import torch
    import transformers

    smi = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip()
    return dict(python=sys.version.split()[0], torch=str(torch.__version__), torch_cuda=str(torch.version.cuda),
                transformers=str(transformers.__version__),
                sentence_transformers=str(sentence_transformers.__version__),
                gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else None, nvidia_smi=smi,
                modal_task_id=os.environ.get("MODAL_TASK_ID"), modal_region=os.environ.get("MODAL_REGION"),
                function_call_id=modal.current_function_call_id(),
                image_pip_freeze=Path("/root/image_pip_freeze.txt").read_text().splitlines())


def load_model(dtype_name, causal=False):
    """sentence-transformers 2.7.0 has no ``model_kwargs``: load (fp32, the checkpoint dtype) and cast."""
    import functools
    import time

    import torch
    from sentence_transformers import SentenceTransformer

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    manifest = json.loads(Path(MODEL_DIR, "_e08_download_manifest.json").read_text())
    if not manifest.get("verified"):
        raise RuntimeError("model snapshot not verified")
    clock = time.time()
    # transformers 4.41 refuses remote code whose source names a package that is not installed. modeling_qwen.py
    # names flash_attn but imports it only under is_flash_attn_2_available() (False here), so flash_attn is taken
    # out of that pre-check only; attention stays SDPA (recorded below).
    import transformers.dynamic_module_utils as dmu
    from transformers.utils import is_flash_attn_2_available

    original_get_imports = dmu.get_imports

    def get_imports(filename):
        return [name for name in original_get_imports(filename) if name != "flash_attn"]

    dmu.get_imports = get_imports
    try:
        model = SentenceTransformer(MODEL_DIR, device="cuda", trust_remote_code=True)
    finally:
        dmu.get_imports = original_get_imports
    if dtype_name == "bf16":
        model = model.to(torch.bfloat16)
    elif dtype_name != "fp32":
        raise ValueError(dtype_name)
    model.eval()
    auto = model[0].auto_model
    if causal:
        auto.forward = functools.partial(auto.forward, is_causal=True)
    info = dict(load_seconds=time.time() - clock, dtype=dtype_name, attention="causal" if causal else "bidirectional",
                attn_implementation=getattr(auto.config, "_attn_implementation", None),
                flash_attn_2_available=bool(is_flash_attn_2_available()),
                import_check="flash_attn removed from transformers' remote-code import pre-check (get_imports)",
                modules=[type(m).__name__ for m in model], pooling=getattr(model[1], "get_pooling_mode_str", lambda: None)(),
                max_seq_length=model.max_seq_length, param_dtype=str(next(auto.parameters()).dtype),
                download_manifest_sha256=hashlib.sha256(
                    Path(MODEL_DIR, "_e08_download_manifest.json").read_bytes()).hexdigest())
    return model, info


def st_text(text):
    """What sentence-transformers 2.7.0 tokenizes: ``Transformer.tokenize`` applies ``str(s).strip()`` to every
    text (outer whitespace removed; audit S1-emb). The primary embeddings are of these texts."""
    return str(text).strip()


def token_lengths(model, texts):
    """Token counts (with the appended EOS) and last token ids of the texts as sentence-transformers sees them."""
    ids = model.tokenizer([st_text(t) for t in texts], add_special_tokens=True, truncation=False)["input_ids"]
    return [len(x) for x in ids], [x[-1] for x in ids]


def last_token_pool(last_hidden_states, attention_mask):
    """Model card README."""
    import torch

    left_padding = (attention_mask[:, -1].sum() == attention_mask.shape[0])
    if left_padding:
        return last_hidden_states[:, -1]
    sequence_lengths = attention_mask.sum(dim=1) - 1
    return last_hidden_states[torch.arange(last_hidden_states.shape[0], device=last_hidden_states.device),
                              sequence_lengths]


def encode_manual(model, texts, batches):
    """The model card's transformers path on the given texts (no strip): tokenizer with padding -> AutoModel ->
    last_token_pool -> L2 normalize."""
    import time

    import numpy as np
    import torch
    import torch.nn.functional as F

    out = np.zeros((len(texts), EMBED_DIM), dtype=np.float32)
    clock = time.time()
    with torch.no_grad():
        for batch in batches:
            enc = model.tokenizer([texts[i] for i in batch], padding=True, truncation=False,
                                  return_tensors="pt").to("cuda")
            hidden = model[0].auto_model(**enc).last_hidden_state
            out[batch] = F.normalize(last_token_pool(hidden, enc["attention_mask"]), p=2, dim=1).float().cpu().numpy()
    torch.cuda.synchronize()
    return out, time.time() - clock


def force_eager_attention(model):
    """Explicit attention mode: the remote code's eager attention always receives a 4-D mask, so a pad-free batch
    cannot fall back to SDPA's ``is_causal`` (used only if the pre-flight fails)."""
    import sys

    auto = model[0].auto_model
    remote = sys.modules[type(auto).__module__]
    eager = remote.QWEN2_ATTENTION_CLASSES["eager"]
    for layer in auto.layers:
        layer.self_attn.__class__ = eager
    auto._attn_implementation = "eager"
    auto.config._attn_implementation = "eager"


def attention_preflight(model, texts, causal=False):
    """Audit S2: is the primary (bidirectional) setting bidirectional also for pad-free batches? transformers 4.41
    passes no mask to SDPA when a batch has no padding, and SDPA is then causal iff its ``is_causal`` argument is.
    (1) the remote modeling file's ``is_causal`` lines are recorded; (2) a text is embedded alone (pad-free), inside a
    padded batch, and alone with ``is_causal=True``: bidirectional means alone == padded (bf16 noise only) and both
    clearly differ from causal. If the check fails the attention is switched to the explicit (eager) mode and checked
    again; if it still fails the job stops."""
    import functools

    import numpy as np

    source = Path(MODEL_DIR, "modeling_qwen.py").read_text(encoding="utf-8")
    lines = [f"{n + 1}: {line.strip()}" for n, line in enumerate(source.splitlines()) if "is_causal" in line]
    by_length = sorted(range(len(texts)), key=lambda i: len(st_text(texts[i])))
    short, long = texts[by_length[len(by_length) // 4]], texts[by_length[-1]]

    def unit(x):
        x = np.asarray(x, dtype=np.float64)
        return x / np.linalg.norm(x)

    def run_checks():
        alone = unit(encode(model, [short], [[0]])[0][0])
        padded = unit(encode(model, [short, long], [[0, 1]])[0][0])
        auto = model[0].auto_model
        original = auto.forward
        auto.forward = functools.partial(original, is_causal=True)
        try:
            causal_ref = unit(encode(model, [short], [[0]])[0][0])
        finally:
            auto.forward = original
        return dict(cos_alone_vs_padded=float(alone @ padded), cos_alone_vs_causal=float(alone @ causal_ref),
                    cos_padded_vs_causal=float(padded @ causal_ref))

    def passes(stats):
        return (stats["cos_alone_vs_padded"] >= 0.999
                and stats["cos_alone_vs_causal"] < stats["cos_alone_vs_padded"] - 1e-3)

    result = dict(source_lines=lines, sdpa_uses_forward_argument=any(
        "is_causal=is_causal and attention_mask is None" in line for line in lines), checked=not causal)
    if causal:  # the causal variant: nothing to assert about bidirectionality
        return result
    stats = run_checks()
    ok = passes(stats)
    result.update(first=stats, bidirectional=ok, forced=None)
    if not ok:
        force_eager_attention(model)
        stats = run_checks()
        ok = passes(stats)
        result.update(after_force=stats, bidirectional=ok, forced="eager")
    if not ok:
        raise RuntimeError(f"attention pre-flight failed: {result}")
    return result


def make_batches(lengths, order="length", budget=BATCH_TOKENS, max_batch=MAX_BATCH, seed=0):
    """Index batches with at most ``budget`` padded tokens. ``length``: longest first; ``shuffled``: random order
    (different padding partners), same budget rule."""
    import numpy as np

    idx = list(range(len(lengths)))
    if order == "length":
        idx.sort(key=lambda i: (-lengths[i], i))
    elif order == "shuffled":
        idx = [int(i) for i in np.random.default_rng(seed).permutation(len(lengths))]
    else:
        raise ValueError(order)
    batches, current, longest = [], [], 0
    for i in idx:
        new_longest = max(longest, lengths[i])
        if current and (new_longest * (len(current) + 1) > budget or len(current) >= max_batch):
            batches.append(current)
            current, new_longest = [], lengths[i]
        current.append(i)
        longest = new_longest
    if current:
        batches.append(current)
    return batches


def encode(model, texts, batches):
    import time

    import numpy as np
    import torch

    out = np.zeros((len(texts), EMBED_DIM), dtype=np.float32)
    clock = time.time()
    with torch.no_grad():
        for batch in batches:
            emb = model.encode([texts[i] for i in batch], batch_size=len(batch), convert_to_tensor=True,
                               normalize_embeddings=False, show_progress_bar=False)
            out[batch] = emb.float().cpu().numpy()
    torch.cuda.synchronize()
    return out, time.time() - clock


def save_result(name, matrix, meta):
    import numpy as np

    folder = Path(IO) / "out" / name
    folder.mkdir(parents=True, exist_ok=True)
    buffer = io.BytesIO()
    np.save(buffer, matrix, allow_pickle=False)
    data = buffer.getvalue()
    (folder / "embeddings.npy").write_bytes(data)
    meta["embeddings_sha256"] = hashlib.sha256(data).hexdigest()
    norms = np.linalg.norm(matrix.astype(np.float64), axis=1)
    meta["norms"] = dict(min=float(norms.min()), max=float(norms.max()), mean=float(norms.mean()))
    meta["finite"] = bool(np.isfinite(matrix).all())
    (folder / "meta.json").write_text(json.dumps(meta, indent=1))
    io_vol.commit()
    return json.loads(json.dumps(meta))  # plain JSON types: the local client has no torch to unpickle with


# ------------------------------------------------------------------------------------------------- functions

@app.function(volumes={HF: hf_vol}, cpu=2.0, memory=4096, timeout=3 * 3600)
def download():
    """Pinned snapshot into the e08-hf volume (CPU only), every file checked against the Hub metadata."""
    import time

    from huggingface_hub import HfApi, snapshot_download

    clock = time.time()
    target = Path(MODEL_DIR)
    manifest_path = target / "_e08_download_manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text()).get("verified"):
        return json.loads(manifest_path.read_text())
    snapshot_download(MODEL_ID, revision=REVISION, local_dir=str(target), cache_dir=f"{HF}/.hub-cache",
                      max_workers=8)
    info = HfApi().model_info(MODEL_ID, revision=REVISION, files_metadata=True)
    files, problems = {}, []
    for sibling in info.siblings:
        path = target / sibling.rfilename
        if not path.is_file() or path.is_symlink():
            problems.append(f"missing or symlink: {sibling.rfilename}")
            continue
        lfs = getattr(sibling, "lfs", None)
        if lfs:
            h = hashlib.sha256()
            with open(path, "rb") as stream:
                for chunk in iter(lambda: stream.read(1 << 24), b""):
                    h.update(chunk)
            ok = h.hexdigest() == (lfs["sha256"] if isinstance(lfs, dict) else lfs.sha256)
            files[sibling.rfilename] = dict(bytes=path.stat().st_size, sha256=h.hexdigest(), lfs=True, ok=ok)
        else:
            data = path.read_bytes()
            ok = git_blob_sha1(data) == sibling.blob_id
            files[sibling.rfilename] = dict(bytes=len(data), sha256=hashlib.sha256(data).hexdigest(),
                                            git_blob=sibling.blob_id, lfs=False, ok=ok)
        if not ok:
            problems.append(f"hash mismatch: {sibling.rfilename}")
    manifest = dict(model=MODEL_ID, revision=REVISION, resolved_sha=info.sha, files=files, problems=problems,
                    verified=not problems and info.sha == REVISION, seconds=time.time() - clock,
                    total_bytes=sum(f["bytes"] for f in files.values()))
    manifest_path.write_text(json.dumps(manifest, indent=1))
    hf_vol.commit()
    if problems:
        raise RuntimeError(f"download verification failed: {problems[:5]}")
    return manifest


@app.function(gpu=GPU, cpu=4.0, memory=49152, timeout=3 * 3600,
              volumes={HF: hf_vol.with_mount_options(read_only=True), IO: io_vol})
def embed(job):
    """Embed a text file (full list or the smoke subset) with one setting; result to /io/out/<name>/.

    job: texts (file name under /io/texts/), texts_json_sha256, name, dtype ("bf16"|"fp32"), causal (bool),
    order ("length"|"shuffled"), checks (bool: EOS, manual pooling path, max length)."""
    import time

    import numpy as np

    started = time.time()
    header, entries, json_sha = read_text_file(Path(IO) / "texts" / job["texts"], job.get("texts_json_sha256"))
    texts = [e["text"] for e in entries]
    model, info = load_model(job.get("dtype", "bf16"), job.get("causal", False))
    preflight = attention_preflight(model, texts, job.get("causal", False)) if job.get("preflight", True) else None
    lengths, last_ids = token_lengths(model, texts)
    if max(lengths) > model.max_seq_length:
        raise RuntimeError(f"a text has {max(lengths)} tokens > max_seq_length {model.max_seq_length}: truncation")
    batches = make_batches(lengths, job.get("order", "length"))
    matrix, seconds = encode(model, texts, batches)
    meta = dict(job=job, texts_file=job["texts"], texts_json_sha256=json_sha, texts_digest=header["digest"],
                subset="all" if not header.get("subset_of") else job.get("subset_name", "subset"),
                subset_of=header.get("subset_of"), indices=[e["i"] for e in entries], n=len(texts),
                model=MODEL_ID, revision=REVISION, prompt=None, truncation=False, model_info=info,
                batch_policy=dict(order=job.get("order", "length"), budget_tokens=BATCH_TOKENS, max_batch=MAX_BATCH,
                                  n_batches=len(batches)),
                tokens=int(sum(lengths)), max_tokens=int(max(lengths)), token_counts=lengths,
                token_counts_of="the stripped texts (sentence-transformers strips outer whitespace)",
                texts_with_outer_whitespace=sum(t != st_text(t) for t in texts),
                pad_free_batches=sum(len({lengths[i] for i in b}) == 1 for b in batches),
                all_end_with_eos=all(t == EOS_ID for t in last_ids), embed_seconds=seconds,
                texts_per_second=len(texts) / seconds, tokens_per_second=sum(lengths) / seconds,
                attention_preflight=preflight, environment=environment())
    if job.get("checks"):
        meta["checks"] = path_checks(model, texts, matrix)
    meta["total_seconds"] = time.time() - started
    return save_result(job["name"], matrix, meta)


def path_checks(model, texts, matrix):
    """The model card's manual transformers path (AutoModel -> last_token_pool -> normalize) on three texts in one
    batch, on the stripped texts (what sentence-transformers embeds) and on the raw texts, against the
    sentence-transformers output of the same batch; and the pooled token is the EOS token."""
    import numpy as np

    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    pick = [order[0], order[len(order) // 2], order[-1]]

    def cos(a, b):
        return ((a * b).sum(axis=1) / np.linalg.norm(a, axis=1) / np.linalg.norm(b, axis=1)).tolist()

    st, _ = encode(model, [texts[i] for i in pick], [[0, 1, 2]])
    manual_stripped, _ = encode_manual(model, [st_text(texts[i]) for i in pick], [[0, 1, 2]])
    manual_raw, _ = encode_manual(model, [texts[i] for i in pick], [[0, 1, 2]])
    return dict(indices=pick, padding_side=model.tokenizer.padding_side,
                outer_whitespace=[texts[i] != st_text(texts[i]) for i in pick],
                cos_manual_stripped_vs_st=cos(manual_stripped, st), cos_manual_raw_vs_st=cos(manual_raw, st),
                cos_same_batch_vs_main=cos(st, matrix[pick]),
                eos_id=EOS_ID, eos_token=model.tokenizer.convert_ids_to_tokens(EOS_ID))


@app.function(gpu=GPU, cpu=4.0, memory=49152, timeout=3 * 3600,
              volumes={HF: hf_vol.with_mount_options(read_only=True), IO: io_vol})
def sensitivity(job):
    """500 texts (the 50 longest prompts + 450 random texts, seed 0) under five settings: bf16 length-sorted
    batches (the primary setting), bf16 shuffled batches, bf16 causal attention, fp32, and (Degisiklik 1, audit
    S1-emb) the model card's manual path on the raw, unstripped texts. Reports cosine similarity to the primary
    setting, nearest-neighbour agreement and k-means (k = 16) agreement; runs the attention pre-flight first."""
    import functools
    import gc
    import time

    import numpy as np
    import torch
    from sklearn.cluster import KMeans
    from sklearn.metrics import adjusted_rand_score

    started = time.time()
    header, entries, json_sha = read_text_file(Path(IO) / "texts" / job["texts"], job.get("texts_json_sha256"))
    prompts = [e for e in entries if e["kind"] == "prompt"]
    longest = sorted(prompts, key=lambda e: (-len(e["text"]), e["i"]))[:50]
    chosen = {e["i"] for e in longest}
    rest = [e for e in entries if e["i"] not in chosen]
    for k in np.random.default_rng(0).choice(len(rest), size=SENSITIVITY_N - len(chosen), replace=False):
        chosen.add(rest[int(k)]["i"])
    subset = [entries[i] for i in sorted(chosen)]
    texts = [e["text"] for e in subset]
    variants, infos = {}, {}
    model, info = load_model("bf16")
    preflight = attention_preflight(model, texts)
    lengths, _ = token_lengths(model, texts)
    raw_lengths = [len(x) for x in model.tokenizer(texts, add_special_tokens=True, truncation=False)["input_ids"]]
    variants["bf16_raw_manual"], seconds = encode_manual(model, texts, make_batches(raw_lengths, "length"))
    infos["bf16_raw_manual"] = dict(seconds=seconds, order="length (raw lengths)", causal=False,
                                    path="model card manual path on the raw (unstripped) texts")
    for name, order, causal in (("bf16_length", "length", False), ("bf16_shuffled", "shuffled", False),
                                ("bf16_causal", "length", True)):
        if causal:  # the last bf16 setting: the model stays causal afterwards
            model[0].auto_model.forward = functools.partial(model[0].auto_model.forward, is_causal=True)
        variants[name], seconds = encode(model, texts, make_batches(lengths, order))
        infos[name] = dict(seconds=seconds, order=order, causal=causal)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    model, info32 = load_model("fp32")
    variants["fp32_length"], seconds = encode(model, texts, make_batches(lengths, "length"))
    infos["fp32_length"] = dict(seconds=seconds, load_seconds=info32["load_seconds"])

    def unit(x):
        return x / np.linalg.norm(x, axis=1, keepdims=True)

    ref = unit(variants["bf16_length"].astype(np.float64))
    ref_nn = np.argsort(-(ref @ ref.T) + 2 * np.eye(len(ref)), axis=1)[:, 0]
    ref_km = KMeans(n_clusters=16, random_state=0, n_init=10).fit(ref)
    stats = {}
    for name, matrix in variants.items():
        x = unit(matrix.astype(np.float64))
        cos = (x * ref).sum(axis=1)
        nn = np.argsort(-(x @ x.T) + 2 * np.eye(len(x)), axis=1)[:, 0]
        km = KMeans(n_clusters=16, random_state=0, n_init=10).fit(x)
        stats[name] = dict(cos_min=float(cos.min()), cos_p01=float(np.percentile(cos, 1)), cos_mean=float(cos.mean()),
                           nearest_neighbour_agreement=float(np.mean(nn == ref_nn)),
                           kmeans16_ari=float(adjusted_rand_score(ref_km.labels_, km.labels_)),
                           assign_to_primary_centroids_agreement=float(np.mean(ref_km.predict(x) == ref_km.labels_)))
    order_names = ["bf16_length", "bf16_shuffled", "bf16_causal", "fp32_length", "bf16_raw_manual"]
    matrix = np.concatenate([variants[k] for k in order_names], axis=0)
    meta = dict(job=job, texts_json_sha256=json_sha, texts_digest=header["digest"], subset="sensitivity500",
                indices=[e["i"] for e in subset], variants=order_names, attention_preflight=preflight,
                texts_with_outer_whitespace=sum(t != st_text(t) for t in texts),
                layout="rows = variants stacked in this order, 500 rows each", runs=infos, stats=stats,
                tokens=int(sum(lengths)), model=MODEL_ID, revision=REVISION, model_info=info,
                environment=environment(), total_seconds=time.time() - started)
    return save_result(job["name"], matrix, meta)


# ------------------------------------------------------------------------------------------------- local side

def _text_file(which):
    manifest = json.loads((EXPERIMENT / "results" / "texts_manifest.json").read_text(encoding="utf-8"))
    info = manifest["full" if which == "full" else "smoke50"]
    return EXPERIMENT / "inputs" / info["file"], info


@app.local_entrypoint()
def upload(which: str = "smoke50"):
    path, info = _text_file(which)
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != info["file_sha256"]:
        raise SystemExit(f"{path} differs from results/texts_manifest.json")
    with io_vol.batch_upload(force=True) as batch:
        batch.put_file(io.BytesIO(data), f"/texts/{path.name}")
    print(json.dumps(dict(uploaded=path.name, bytes=len(data), json_sha256=info["json_sha256"])))


@app.local_entrypoint()
def smoke(name: str = "smoke50"):
    path, info = _text_file("smoke50")
    manifest = download.remote()
    print(json.dumps(dict(download_verified=manifest["verified"], total_bytes=manifest["total_bytes"],
                          download_seconds=manifest.get("seconds"))))
    meta = embed.remote(dict(texts=path.name, texts_json_sha256=info["json_sha256"], name=name, dtype="bf16",
                             causal=False, order="length", checks=True, subset_name="smoke50"))
    keys = ("n", "tokens", "max_tokens", "all_end_with_eos", "embed_seconds", "texts_per_second", "tokens_per_second",
            "total_seconds", "norms", "finite", "checks", "model_info", "embeddings_sha256")
    print(json.dumps({k: meta.get(k) for k in keys}, indent=1))


@app.local_entrypoint()
def fetch(name: str = "primary"):
    target = EXPERIMENT / ".cache" / "embeddings" / name
    target.mkdir(parents=True, exist_ok=True)
    for file in ("meta.json", "embeddings.npy"):
        tmp = target / f".{file}.tmp"
        with open(tmp, "wb") as stream:
            io_vol.read_file_into_fileobj(f"/out/{name}/{file}", stream)
        tmp.replace(target / file)
    meta = json.loads((target / "meta.json").read_text())
    digest = hashlib.sha256((target / "embeddings.npy").read_bytes()).hexdigest()
    print(json.dumps(dict(fetched=str(target), sha256_ok=digest == meta["embeddings_sha256"], n=meta.get("n"))))
