"""Check the published Mini Intelligence package against the saved E06 ARC-Challenge probabilities.

The released checkpoint is split "arcc", arm B. The package is imported from a git clone given by
--package (it is not installed), and it runs on the 1,172 ARC-Challenge prompts in five ways:

  a  CUDA, the batch layout of extract.py (distinct head+tail inputs of all 12,653 records,
     sorted by length, batches of 8; only batches holding an ARC input are run), twice
  d  CUDA, the package's own predict_batch over the ARC prompts alone (batch size 8)
  b  CUDA, predict one prompt at a time (batch size 1)
  e  CUDA, each prompt as 8 identical rows (batch size 8 without padding), first row kept
  c  CPU float32, predict one prompt at a time; all prompts, or the first --cpu-count in key order

Each mode is compared with artifacts/e06_probabilities.npz and scored with the recorded binary
outcomes of the 20 candidates. No prompt text is written. Run from this folder:

    python -X utf8 release_check.py --package <clone of github.com/yahya308/Mini-Intelligence>
"""
import argparse
import gc
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from safetensors.torch import load_file

from data import E05, EXPERIMENT, FRESH_DATASET, KEY, arc_frame, candidate_models, load_prompts
from extract import BATCH_SIZE
from provenance import loaded_sources, start_record

sys.path.insert(0, str(E05))
from input_design import TOKEN_BUDGET, query_views

RESULTS = EXPERIMENT / "results"
ARTIFACTS = EXPERIMENT / "artifacts"
PROBS = ARTIFACTS / "e06_probabilities.npz"
ROUTES = ARTIFACTS / "e06_routes.csv.gz"
CHECKPOINT = ARTIFACTS / "checkpoints/arcc_B.pt"
FEATURE_INFO = RESULTS / "features_info.json"
TRAIN_INFO = RESULTS / "training_info.json"
OUT_JSON = RESULTS / "release_check.json"
OUT_MD = RESULTS / "release_check.md"
OUT_NPZ = ARTIFACTS / "release_check_probabilities.npz"

EXPECTED_ADAPTER_SHA256 = "6273d4787e7c3c96ef9f7ae4a736300efe44e7677bede8322f5cf42b389e5e1b"
TOKEN_GROUP = 128  # extract.py tokenizes the record population in groups of 128
REFERENCE_TOLERANCE = 2e-4  # the bound used by the package's tools/verify_release.py
DELTA_LEVELS = (0.001, 0.01, 0.025)
MODES = {
    "a": "CUDA, extract.py batch layout (batch 8, full-population neighbours)",
    "a_repeat": "CUDA, extract.py batch layout, second run in the same process",
    "d": "CUDA, package predict_batch over the ARC prompts only (batch 8)",
    "b": "CUDA, package predict, one prompt at a time (batch 1)",
    "e": "CUDA, package predict_batch on 8 identical copies of each prompt (batch 8, no padding)",
    "c": "CPU float32, package predict, one prompt at a time, prompts in key order",
}
PAIRS = [("a_repeat", "a"), ("b", "a"), ("d", "a"), ("d", "b"), ("e", "b"), ("e", "a"), ("c", "a"), ("c", "b")]
# Sentences of the v1.0.0 README (an earlier ad-hoc check on a 269-prompt ARC subset).
README_CLAIMS = {
    "batch_size": "Batch 1 versus batch 8 changed the raw choice on 4 of 269 ARC-Challenge prompts.",
    "cpu": "CPU float32 agreed with the GPU reference on 47 of 48 prompts checked.",
    "probability_change": "Batch size and precision can change the probabilities by up to about 0.05",
    "arc_accuracy": "ARC-Challenge: raw 93.69%, gated 93.52%",
}


def sha256_file(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def package_state(root):
    """Git identity and file hashes of the package clone, read before it is imported."""

    def git(*args):
        return subprocess.check_output(["git", "-C", str(root), *args], text=True, encoding="utf-8").strip()

    weights = root / "mini_intelligence/weights"
    status = git("status", "--porcelain", "--untracked-files=all")
    return {
        "path": str(root),
        "commit": git("rev-parse", "HEAD"),
        "describe_tags": git("describe", "--tags"),
        "remote_origin": git("config", "--get", "remote.origin.url"),
        "dirty": bool(status),
        "status": status.splitlines(),
        "adapter_sha256": sha256_file(weights / "adapter.safetensors"),
        "router_config_sha256": sha256_file(weights / "router_config.json"),
        "source_sha256": {p.relative_to(root).as_posix(): sha256_file(p)
                          for p in sorted((root / "mini_intelligence").glob("*.py"))},
    }


def import_package(root):
    sys.path.insert(0, str(root))
    import mini_intelligence

    location = Path(mini_intelligence.__file__).resolve()
    if not location.is_relative_to(root):
        raise RuntimeError(f"mini_intelligence was imported from {location}, not from {root}")
    return mini_intelligence


def load_population(models):
    """extract.py record order (all 12,653 prompts) and the ARC-Challenge outcome matrix."""
    frame = load_prompts()
    arc = arc_frame(models, outcomes=True)
    arc_rows = np.flatnonzero(frame.dataset_id.eq(FRESH_DATASET).to_numpy())
    same_keys = np.array_equal(frame.iloc[arc_rows][KEY].to_numpy(), arc[KEY].to_numpy())
    if not same_keys or not np.array_equal(frame.prompt.iloc[arc_rows].to_numpy(), arc.prompt.to_numpy()):
        raise ValueError("ARC-Challenge rows of load_prompts and arc_frame differ")
    keys_sha256 = hashlib.sha256(frame[KEY].to_csv(index=False, lineterminator="\n").encode()).hexdigest()
    return frame, arc, arc_rows, keys_sha256


def routing_choices(probabilities, default, margin):
    """Same rule as train.routing_choices and the package's gated policy."""
    raw = probabilities.argmax(axis=1)
    gains = probabilities[np.arange(len(raw)), raw] - probabilities[:, default]
    fallback = gains < margin
    return raw, np.where(fallback, default, raw), fallback


def load_reference(arc, models, default, margin):
    training = json.loads(TRAIN_INFO.read_text(encoding="utf-8"))
    if sha256_file(PROBS) != training["outputs_sha256"][PROBS.name]:
        raise ValueError("e06_probabilities.npz differs from the training manifest")
    if sha256_file(ROUTES) != training["outputs_sha256"][ROUTES.name]:
        raise ValueError("e06_routes.csv.gz differs from the training manifest")
    with np.load(PROBS, allow_pickle=False) as arrays:
        if arrays["model_names"].tolist() != models:
            raise ValueError("Candidate order of the saved probabilities differs")
        choose = arrays["split_id"] == FRESH_DATASET
        keys = np.column_stack([arrays[name][choose].astype(object) for name in KEY])
        probabilities = arrays["B"][choose]
    if not np.array_equal(keys, arc[KEY].to_numpy()):
        raise ValueError("Saved arcc probabilities are not in ARC key order")
    routes = pd.read_csv(ROUTES, dtype={"split_id": str}).query("split_id == @FRESH_DATASET")
    if not np.array_equal(routes[KEY].to_numpy(), arc[KEY].to_numpy()):
        raise ValueError("Saved arcc routes are not in ARC key order")
    raw, gated, fallback = routing_choices(probabilities, default, margin)
    names = np.asarray(models)
    if not (np.array_equal(names[raw], routes.B_raw_model) and np.array_equal(names[gated], routes.B_gate_model)
            and np.array_equal(fallback, routes.B_fallback.astype(bool))):
        raise ValueError("Saved arcc/B routes disagree with the saved probabilities")
    arm = training["per_split"][FRESH_DATASET]["arms"]["B"]
    return probabilities, training, arm


def release_identity(router, package, models, arm):
    """The bundled tensors and settings against the thesis checkpoint the release was exported from."""
    cfg = router.config
    payload = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    state = payload["state_dict"]
    released = load_file(str(Path(package["path"]) / "mini_intelligence/weights/adapter.safetensors"))
    checkpoint_sha = sha256_file(CHECKPOINT)
    checks = {
        "adapter_sha256_matches_published_value": package["adapter_sha256"] == EXPECTED_ADAPTER_SHA256 == cfg["adapter_sha256"],
        "training_checkpoint_sha256_matches": checkpoint_sha == cfg["training_checkpoint_sha256"] == arm["checkpoint_sha256"],
        "released_tensors_equal_checkpoint": set(released) == set(state) - {"final_norm.weight"}
        and all(torch.equal(tensor, state[name]) for name, tensor in released.items()),
        "checkpoint_final_norm_equals_base_encoder": torch.equal(
            state["final_norm.weight"], router.encoder.final_norm.weight.detach().cpu()),
        "candidate_order_matches": cfg["models"] == payload["models"] == models == list(router.models),
        "fallback_rule_matches": models[cfg["fallback_model_index"]] == "Qwen3-8B"
        and cfg["fallback_model_index"] == payload["best_model_index"]
        and cfg["fallback_margin"] == payload["threshold"] == float(arm["threshold"]),
        "selected_epoch_matches": cfg["selected_epoch"] == payload["epoch"] == arm["best_epoch"],
        "split_and_arm_match": cfg["held_out_dataset"] == payload["split_id"] == FRESH_DATASET
        and cfg["training_arm"] == payload["arm"] == "B",
        "base_model_matches": cfg["base_revision"] == payload["laya_model_revision"]
        and cfg["base_sha256"] == payload["encoder_weights_sha256"],
    }
    return checks, checkpoint_sha, sum(t.numel() for t in released.values())


def experiment_layout(tokenizer, prompts):
    """extract.py: head+tail views, first record of each distinct view, stable length sort, batches."""
    position, views, first_text, row_view = {}, [], [], []
    digest = hashlib.sha256()
    truncated = 0
    for start in range(0, len(prompts), TOKEN_GROUP):
        group = prompts[start:start + TOKEN_GROUP]
        encoded = tokenizer([s.replace(tokenizer.mask_token, " ") for s in group], add_special_tokens=False)["input_ids"]
        for text, ids in zip(group, encoded):
            truncated += len(ids) > TOKEN_BUDGET
            view = query_views(ids)[1]
            digest.update(np.asarray([len(view), *view], dtype="<i4").tobytes())
            if view not in position:
                position[view] = len(views)
                views.append(view)
                first_text.append(text)
            row_view.append(position[view])
    # extract.py sorts (CLS, *view, SEP); adding two tokens to every length keeps the same stable order.
    order = sorted(range(len(views)), key=lambda i: len(views[i]))
    batches = [order[start:start + BATCH_SIZE] for start in range(0, len(order), BATCH_SIZE)]
    return {"views": views, "first_text": first_text, "row_view": np.asarray(row_view), "batches": batches,
            "ids_sha256": digest.hexdigest(), "truncated": truncated}


def run_experiment_layout(router, layout, arc_rows):
    wanted = set(layout["row_view"][arc_rows].tolist())
    tok = router.tokenizer
    outputs, batches = {}, 0
    for batch in layout["batches"]:
        if wanted.isdisjoint(batch):
            continue
        texts = [layout["first_text"][i] for i in batch]
        # The package tokenizes again and sorts each call by length (stable); the rows must stay the same.
        again = tok([t.replace(tok.mask_token, " ") for t in texts], add_special_tokens=False)["input_ids"]
        if [query_views(ids)[1] for ids in again] != [layout["views"][i] for i in batch]:
            raise RuntimeError("Package input differs from the experiment input")
        for i, decision in zip(batch, router.predict_batch(texts, batch_size=BATCH_SIZE, policy="gated")):
            outputs[i] = decision
        batches += 1
    return [outputs[layout["row_view"][row]] for row in arc_rows], batches


def to_arrays(decisions, models, default, margin):
    """Probabilities and choices; the package's own choices must follow the saved rule."""
    index = {name: i for i, name in enumerate(models)}
    probabilities = np.array([[d["probabilities"][m] for m in models] for d in decisions], dtype=np.float32)
    raw, gated, fallback = routing_choices(probabilities, default, margin)
    package = (np.array([index[d["top_model"]] for d in decisions]),
               np.array([index[d["selected_model"]] for d in decisions]),
               np.array([d["used_fallback"] for d in decisions]))
    if not (np.array_equal(package[0], raw) and np.array_equal(package[1], gated)
            and np.array_equal(package[2], fallback)):
        raise RuntimeError("Package choices disagree with its probabilities and the saved rule")
    return probabilities, raw, gated, fallback


def accuracy(outcomes, raw, gated, fallback):
    rows = np.arange(len(raw))
    raw_hits, gated_hits = outcomes[rows, raw], outcomes[rows, gated]
    return {"queries": len(raw), "raw_correct": int(raw_hits.sum()), "raw_accuracy": float(raw_hits.mean()),
            "gated_correct": int(gated_hits.sum()), "gated_accuracy": float(gated_hits.mean()),
            "fallback_triggered": int(fallback.sum())}


def compare(run, base, record_index):
    """|Δp| and choice agreement of run against base on the first len(run) ARC prompts."""
    n = len(run[0])
    delta = np.abs(run[0].astype(np.float64) - base[0][:n].astype(np.float64))
    per_prompt = delta.max(axis=1)
    raw_diff = np.flatnonzero(run[1] != base[1][:n])
    gated_diff = np.flatnonzero(run[2] != base[2][:n])
    return {"queries": n, "max_abs_delta": float(delta.max()), "mean_abs_delta": float(delta.mean()),
            "identical": bool(np.array_equal(run[0], base[0][:n])),
            "prompts_with_max_abs_delta_over": {str(level): int((per_prompt > level).sum()) for level in DELTA_LEVELS},
            "raw_choices_matched": int(n - len(raw_diff)), "gated_choices_matched": int(n - len(gated_diff)),
            "raw_mismatch_record_index": record_index[raw_diff].tolist(),
            "gated_mismatch_record_index": record_index[gated_diff].tolist()}


def environment():
    import laya
    import transformers

    cuda = torch.cuda.is_available()
    return {"versions": {name: metadata.version(name) for name in
                         ("numpy", "pandas", "torch", "transformers", "laya", "safetensors", "huggingface_hub")},
            "laya_module_version": laya.__version__, "transformers_module_version": transformers.__version__,
            "torch_file": torch.__file__, "torch_cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name() if cuda else None,
            "gpu_capability": list(torch.cuda.get_device_capability()) if cuda else None,
            "cpu_threads": torch.get_num_threads(), "float32_matmul_precision": torch.get_float32_matmul_precision(),
            "cuda_matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
            "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG")}


def pct(value):
    return f"{value:.2%}"


def report(out):
    pkg, ref, modes, pairs = out["package"], out["reference"], out["modes"], out["pairs"]
    checks = {**out["population_checks"], **out["release_checks"]}
    lines = [
        "# E06 — Yayımlanan Mini Intelligence v1.0.0 paketinin doğrulanması", "",
        f"Paket `{pkg['remote_origin']}` deposunun temiz bir klonundan, kurulmadan (`PYTHONPATH` ile) yüklendi: "
        f"`{pkg['describe_tags']}`, commit `{pkg['commit']}`, değişiklik {'var' if pkg['dirty'] else 'yok'}. "
        f"`adapter.safetensors` SHA-256 `{pkg['adapter_sha256']}`, `router_config.json` SHA-256 "
        f"`{pkg['router_config_sha256']}`. Paket yükleme sırasında Laya sürümünü ve iki sağlama toplamını kendisi de denetler.",
        "",
        "Referans, deneyin kaydettiği `artifacts/e06_probabilities.npz` dosyasındaki `arcc` bölmesi, B kolu "
        f"olasılıklarıdır ({ref['queries']} ARC-Challenge sorgusu, 20 aday). Doğruluk, 20 adayın kayıtlı ikili "
        "sonuçlarıyla hesaplandı. Prompt metni hiçbir çıktıya yazılmadı.", "",
        "## Kimlik kontrolleri", "",
        "| Kontrol | Sonuç |", "|---|---|",
        *[f"| `{name}` | {'geçti' if ok else 'KALDI'} |" for name, ok in checks.items()], "",
        "## Kayıtlı deney olasılıklarıyla karşılaştırma", "",
        "a: CUDA, `extract.py` batch düzeni (12.653 kaydın farklı baş+son girdileri uzunluğa göre sıralı, "
        "8'lik batch; yalnızca ARC girdisi içeren batch'ler). d: CUDA, paketin `predict_batch` fonksiyonu yalnızca "
        "ARC promptlarıyla (batch 8). b: CUDA, `predict` ile tek tek (batch 1). e: CUDA, her prompt 8 özdeş "
        "satırlık tek bir batch'te (batch 8, dolgu yok). "
        f"c: CPU float32, `predict` ile tek tek, anahtar sırasındaki ilk {modes['c']['queries']} prompt.", "",
        "| Mod | Sorgu | maks. \\|Δp\\| | ort. \\|Δp\\| | Ham seçim aynı | Eşikli seçim aynı | Ham doğruluk | "
        "Eşikli doğruluk | Referans ham / eşikli (aynı sorgular) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in ("a", "d", "b", "e", "c"):
        mode, vs = modes[name], modes[name]["vs_reference"]
        same = ref if mode["queries"] == ref["queries"] else ref["first_prompts"]
        lines.append(f"| {name} | {mode['queries']} | {vs['max_abs_delta']:.2g} | {vs['mean_abs_delta']:.2g} | "
                     f"{vs['raw_choices_matched']}/{vs['queries']} | {vs['gated_choices_matched']}/{vs['queries']} | "
                     f"{pct(mode['raw_accuracy'])} | {pct(mode['gated_accuracy'])} | "
                     f"{pct(same['raw_accuracy'])} / {pct(same['gated_accuracy'])} |")
    a, repeat = modes["a"], pairs["a_repeat-a"]
    lines += [
        "", f"Referans (kayıtlı olasılıklar): ham {pct(ref['raw_accuracy'])}, eşikli {pct(ref['gated_accuracy'])}, "
        f"eşik {ref['fallback_triggered']} sorguda tetiklendi; en iyi tek model Qwen3-8B {pct(ref['best_single_accuracy'])}. "
        f"Mod a, {a['batches_run']} batch çalıştırdı; {REFERENCE_TOLERANCE:g} toleransıyla referansı "
        f"{'yeniden üretti' if a['reproduces_reference'] else 'yeniden ÜRETEMEDİ'}. Aynı süreçteki ikinci çalıştırma "
        + ("(a_repeat) bit düzeyinde aynı çıktı verdi." if repeat["identical"]
           else f"(a_repeat) ile fark: maks. \\|Δp\\| {repeat['max_abs_delta']:.2g}."),
        "", "## Modlar arası karşılaştırma", "",
        "| Kıyas | Sorgu | maks. \\|Δp\\| | ort. \\|Δp\\| | maks. \\|Δp\\| > 0.01 olan prompt | Ham seçim aynı | Eşikli seçim aynı |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, vs in pairs.items():
        if name == "a_repeat-a":
            continue
        lines.append(f"| {name} | {vs['queries']} | {vs['max_abs_delta']:.2g} | {vs['mean_abs_delta']:.2g} | "
                     f"{vs['prompts_with_max_abs_delta_over']['0.01']} | {vs['raw_choices_matched']}/{vs['queries']} | "
                     f"{vs['gated_choices_matched']}/{vs['queries']} |")
    b_a, e_b, c_ref = pairs["b-a"], pairs["e-b"], modes["c"]["vs_reference"]
    largest = max(modes[name]["vs_reference"]["max_abs_delta"] for name in ("b", "c", "d", "e"))
    lines += [
        "", "## README'deki sınırlılık cümleleriyle karşılaştırma", "",
        "README'deki sayılar, 269 ARC promptluk bir alt kümede elle yapılmış önceki bir kontrolden gelir. "
        "Bu betik tüm ARC kümesini kullanır.", "",
        "| README ifadesi | Bu betik |", "|---|---|",
        f"| “{README_CLAIMS['batch_size']}” | b ile a arasında {b_a['queries'] - b_a['raw_choices_matched']}/{b_a['queries']} "
        f"ham, {b_a['queries'] - b_a['gated_choices_matched']}/{b_a['queries']} eşikli seçim değişti. Dolgusuz batch 8 (e) "
        f"ile batch 1 (b) arasında {e_b['queries'] - e_b['raw_choices_matched']} ham seçim farklı, maks. \\|Δp\\| "
        f"{e_b['max_abs_delta']:.2g} |",
        f"| “{README_CLAIMS['cpu']}” | c ile referans: ham seçim {c_ref['raw_choices_matched']}/{c_ref['queries']}, "
        f"eşikli seçim {c_ref['gated_choices_matched']}/{c_ref['queries']} aynı |",
        f"| “{README_CLAIMS['probability_change']}” | b, c, d ve e modlarında referansa göre en büyük "
        f"\\|Δp\\| {largest:.2g} |",
        f"| “{README_CLAIMS['arc_accuracy']}” | a: ham {pct(a['raw_accuracy'])}, eşikli {pct(a['gated_accuracy'])} |",
        "", "Süreler, ortam sürümleri ve uyuşmayan sorguların `record_index` listeleri `release_check.json` dosyasındadır; "
        "sorgu başına olasılıklar `artifacts/release_check_probabilities.npz` dosyasındadır.",
    ]
    return "\n".join(lines) + "\n"


def main():
    info = start_record("release_check.py")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--package", required=True, type=Path, help="git clone of the Mini Intelligence release")
    parser.add_argument("--cpu-count", type=int, help="first ARC prompts (key order) for the CPU mode; default all")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("The release check needs CUDA")
    root = args.package.resolve()
    package = package_state(root)
    mini_intelligence = import_package(root)
    package.update(module_file=str(Path(mini_intelligence.__file__).resolve()), version=mini_intelligence.__version__)
    timings = {}

    models = candidate_models()
    clock = perf_counter()
    frame, arc, arc_rows, keys_sha256 = load_population(models)
    record_index = arc.record_index.to_numpy()
    outcomes = arc[models].to_numpy(dtype=np.float64)
    timings["load_population"] = perf_counter() - clock
    print(f"Loaded {len(frame)} records, {len(arc_rows)} ARC-Challenge prompts", flush=True)

    clock = perf_counter()
    router = mini_intelligence.MiniIntelligence("cuda", local_files_only=True)
    timings["load_router_cuda"] = perf_counter() - clock
    default, margin = router.config["fallback_model_index"], router.config["fallback_margin"]
    reference, training, arm = load_reference(arc, models, default, margin)
    ref = (reference, *routing_choices(reference, default, margin)[:2])
    release_checks, checkpoint_sha, released_parameters = release_identity(router, package, models, arm)
    print(f"Release checks: {release_checks}", flush=True)

    features = json.loads(FEATURE_INFO.read_text(encoding="utf-8"))
    layout = experiment_layout(router.tokenizer, frame.prompt.tolist())
    population_checks = {
        "record_keys_match_extraction": keys_sha256 == features["keys_sha256"],
        "headtail_token_ids_match_extraction": layout["ids_sha256"] == features["headtail_ids_sha256"],
        "distinct_inputs_match_extraction": len(layout["views"]) == features["unique_inputs"],
        "truncated_queries_match_extraction": layout["truncated"] == features["truncated_queries"],
        "extraction_batch_size_matches": BATCH_SIZE == features["batch_size"],
    }
    print(f"Population checks: {population_checks}", flush=True)

    runs, extra = {}, {}
    for name in ("a", "a_repeat"):
        clock = perf_counter()
        decisions, extra["batches_run"] = run_experiment_layout(router, layout, arc_rows)
        runs[name] = to_arrays(decisions, models, default, margin)
        timings[f"mode_{name}"] = perf_counter() - clock
        print(f"Mode {name}: {extra['batches_run']} batches in {timings[f'mode_{name}']:.1f}s", flush=True)
    prompts = arc.prompt.tolist()
    clock = perf_counter()
    runs["d"] = to_arrays(router.predict_batch(prompts, batch_size=BATCH_SIZE, policy="gated"), models, default, margin)
    timings["mode_d"] = perf_counter() - clock
    print(f"Mode d in {timings['mode_d']:.1f}s", flush=True)
    clock = perf_counter()
    runs["b"] = to_arrays([router.predict(p, policy="gated") for p in prompts], models, default, margin)
    timings["mode_b"] = perf_counter() - clock
    print(f"Mode b in {timings['mode_b']:.1f}s", flush=True)
    clock = perf_counter()
    runs["e"] = to_arrays([router.predict_batch([p] * BATCH_SIZE, batch_size=BATCH_SIZE, policy="gated")[0]
                           for p in prompts], models, default, margin)
    timings["mode_e"] = perf_counter() - clock
    print(f"Mode e in {timings['mode_e']:.1f}s", flush=True)
    peak_cuda = torch.cuda.max_memory_allocated()
    del router
    gc.collect()
    torch.cuda.empty_cache()

    clock = perf_counter()
    cpu_router = mini_intelligence.MiniIntelligence("cpu", local_files_only=True)
    timings["load_router_cpu"] = perf_counter() - clock
    if cpu_router.bf16:
        raise RuntimeError("CPU mode must run in float32")
    cpu_count = len(prompts) if args.cpu_count is None else args.cpu_count
    clock = perf_counter()
    runs["c"] = to_arrays([cpu_router.predict(p, policy="gated") for p in prompts[:cpu_count]],
                          models, default, margin)
    timings["mode_c"] = perf_counter() - clock
    print(f"Mode c ({cpu_count} prompts) in {timings['mode_c']:.1f}s", flush=True)
    del cpu_router
    gc.collect()

    reference_accuracy = accuracy(outcomes, ref[1], ref[2], routing_choices(reference, default, margin)[2])
    first = slice(0, cpu_count)
    modes = {}
    for name, run in runs.items():
        n = len(run[0])
        modes[name] = {"description": MODES[name], **accuracy(outcomes[:n], run[1], run[2], run[3]),
                       "vs_reference": compare(run[:3], ref, record_index)}
    modes["a"]["batches_run"] = extra["batches_run"]
    vs = modes["a"]["vs_reference"]
    modes["a"]["reproduces_reference"] = (vs["max_abs_delta"] <= REFERENCE_TOLERANCE
                                          and vs["raw_choices_matched"] == vs["gated_choices_matched"] == vs["queries"])
    pairs = {f"{x}-{y}": compare(runs[x][:3], runs[y][:3], record_index) for x, y in PAIRS}
    rows = np.arange(len(outcomes))
    out = {
        **info,
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "package": package,
        "environment": environment(),
        "inputs_sha256": {path.relative_to(EXPERIMENT).as_posix(): sha256_file(path)
                          for path in (PROBS, ROUTES, CHECKPOINT, FEATURE_INFO, TRAIN_INFO)},
        "population_checks": population_checks,
        "release_checks": release_checks,
        "released_parameters": released_parameters,
        "training_checkpoint_sha256": checkpoint_sha,
        "settings": {"fallback_model": models[default], "fallback_margin": margin, "batch_size": BATCH_SIZE,
                     "cpu_count": cpu_count, "reference_tolerance": REFERENCE_TOLERANCE,
                     "delta_levels": list(DELTA_LEVELS)},
        "reference": {"source": f"{PROBS.relative_to(EXPERIMENT).as_posix()} split_id={FRESH_DATASET} arm B",
                      **reference_accuracy,
                      "best_single_accuracy": float(outcomes[rows, models.index("Qwen3-8B")].mean()),
                      "first_prompts": accuracy(outcomes[first], ref[1][first], ref[2][first],
                                                routing_choices(reference[first], default, margin)[2])},
        "modes": modes,
        "pairs": pairs,
        "readme_claims": README_CLAIMS,
        "cuda_peak_allocated_bytes": peak_cuda,
        "timings_seconds": {name: round(value, 2) for name, value in timings.items()},
        "loaded_source_sha256": loaded_sources(),
    }
    arrays = {name: arc[name].to_numpy(dtype=str if name != "record_index" else np.int64) for name in KEY}
    arrays.update(model_names=np.asarray(models), **{f"probabilities_{name}": runs[name][0] for name in runs})
    with TemporaryDirectory(dir=EXPERIMENT, prefix=".release-check-") as staging:
        stage = Path(staging)
        np.savez_compressed(stage / OUT_NPZ.name, **arrays)
        (stage / OUT_JSON.name).write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        (stage / OUT_MD.name).write_text(report(out), encoding="utf-8")
        for target in (OUT_NPZ, OUT_JSON, OUT_MD):
            os.replace(stage / target.name, target)
    print(report(out), flush=True)


if __name__ == "__main__":
    main()
