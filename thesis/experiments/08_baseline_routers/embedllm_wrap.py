"""EmbedLLM (``baselines/EmbedLLM/algorithm/mf.py``, ``TextMF``) through the benchmark's own code.

``mf.py`` is a script: it seeds torch/numpy/random with 42 at import, reads the adaptor's CSV files and the question
embedding tensor, builds ``TextMF``, turns the test loader into a router loader (``create_router_dataloader``) and
calls ``train`` (Adam, weight decay 1e-5, cross-entropy, unshuffled batches, Gaussian input noise ``alpha``), which
evaluates the router on the training rows and on the "test" loader after every epoch and keeps the epoch with the
highest Dataset-Avg (``mf.py`` 497-525: selection on the test set). This module runs exactly those steps in-process:
``wandb`` is an in-memory stub, the global ``args.train_data_path`` that ``train`` reads is provided, and the seeds
are reset to the import-time state before each run (a fresh process).

Instrumentation (no change to what is computed): ``mf.evaluator_router`` is wrapped so that each evaluation on the
"test" loader also records, via a forward hook on ``TextMF``, the model it picked for every prompt (argmax of the
same logit difference). Note: the official evaluator calls ``net(models, prompts)`` without ``test_mode`` (``mf.py``
162), so the training noise ``alpha`` is also added at evaluation; the recorded selections are those noisy ones.

* Replication arm (prompt level): the adaptor's ``_write_data_csv`` writes train/test CSVs from ``BaselineRecord``
  objects; ``generate_question_embeddings`` builds the question tensor through the cache-only generator (the
  adaptor's ``create_generator`` is pointed at it). Settings: batch 32,768 (paper), 512 epochs, lr 1e-4, alpha
  0.05, ``--model-num 20``; embedding dim 1,024 (code default, primary) and 3,584 (secondary). Reported: the code's
  test peak and the last epoch, plus (descriptive) the noise-free routing of both states.
* Fair arm (record level): one row per record and candidate, ``prompt_id`` = position of the record in the run's
  universe; the validation rows replace the test loader, so the code's own selection runs on validation; the
  selected state (``*_best.pth``) routes the test rows once, noise-free (``test_mode=True``, the model's inference
  mode, ``mf.py`` 57-60).
"""

import contextlib
import csv
import random
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

import bench_bridge  # noqa: F401
from bench_bridge import (CachedEmbeddingGenerator, adaptor_instance, baseline_records, install_wandb_stub,
                          load_file_module, prompt_groups)
from e08_common import BENCH, array_sha256, file_sha256

MF_PATH = BENCH / "baselines" / "EmbedLLM" / "algorithm" / "mf.py"
PAPER = dict(batch_size=32768, num_epochs=512, learning_rate=1e-4, alpha=0.05, model_num=20)
DIMS = (1024, 3584)  # primary (code default), secondary (matches the paper's "~12M trainable parameters")
FAIR_GRID = dict(dim=(1024, 3584), lr=(1e-4, 1e-3))
CODE_SEED = 42  # mf.py seeds torch/numpy/random with 42 at import


def load_mf(on_log=None):
    stub = install_wandb_stub(on_log)
    mf = load_file_module("e08_embedllm_mf", MF_PATH)
    mf.wandb = stub
    return mf, stub


class EvalTracker:
    """Wraps ``mf.evaluator_router`` for one training run; mirrors the code's best tracking (strict >, start 0.0)."""

    def __init__(self, mf, net, eval_loader, num_epochs):
        import torch

        self.torch, self.mf, self.eval_loader, self.num_epochs = torch, mf, eval_loader, num_epochs
        self.original = mf.evaluator_router
        # The exact fast evaluator (embedllm_fast) reports its picks itself; the official one needs the hook.
        self.fast = bool(getattr(self.original, "e08_fast", False))
        self.handle = None if self.fast else net.register_forward_hook(self._hook)
        self.buffer = None
        self.calls = 0
        self.best, self.best_epoch, self.best_sel, self.last_sel, self.post_final = 0.0, None, None, None, None
        self.history = []
        mf.evaluator_router = self.evaluate

    def _hook(self, module, inputs, output):
        if self.buffer is None or module.training:
            return
        prompts = inputs[1]
        self.buffer.append((prompts[0].detach(), self.torch.argmax(output[:, 1] - output[:, 0]).detach()))

    def evaluate(self, net, test_iter, devices, *args, **kwargs):
        tracked = test_iter is self.eval_loader
        self.buffer = [] if tracked else None
        try:
            out = self.original(net, test_iter, devices, *args, **kwargs)
        finally:
            buffer, self.buffer = self.buffer, None
        if tracked:
            self.calls += 1
            if self.fast:
                ids, chosen = self.original.last_selection
                prompt_ids, picks = np.asarray(ids, dtype=np.int64), np.asarray(chosen, dtype=np.int64)
            else:
                prompt_ids = self.torch.stack([p for p, _ in buffer]).cpu().numpy().astype(np.int64)
                picks = self.torch.stack([m for _, m in buffer]).cpu().numpy().astype(np.int64)
            sel = dict(prompt_ids=prompt_ids, picks=picks)
            dataset_avg, sample_avg = float(out[0]), float(out[1])
            if self.calls <= self.num_epochs:
                self.history.append((self.calls, dataset_avg, sample_avg))
                if dataset_avg > self.best:
                    self.best, self.best_epoch, self.best_sel = dataset_avg, self.calls, sel
                if self.calls == self.num_epochs:
                    self.last_sel = sel
            else:
                self.post_final = dict(dataset_avg=dataset_avg, sample_avg=sample_avg, sel=sel)
        return out

    def close(self):
        self.mf.evaluator_router = self.original
        if self.handle is not None:
            self.handle.remove()


def seed_like_import():
    import torch

    torch.manual_seed(CODE_SEED)
    np.random.seed(CODE_SEED)
    random.seed(CODE_SEED)


def run_mf(train_csv, eval_csv, question_embeddings, dim, lr, workdir, device, num_epochs=PAPER["num_epochs"],
           batch_size=PAPER["batch_size"], alpha=PAPER["alpha"], model_num=PAPER["model_num"], log_path=None,
           fast=True):
    """mf.py's ``__main__`` steps with ``eval_csv`` as the "test" data. Returns (model, tracker, info).

    ``fast`` (default; Değişiklik 1, S1): the exact fast evaluator and training loader of ``embedllm_fast`` are
    installed before the tracker and removed afterwards; ``fast=False`` runs the official ones."""
    import torch

    from embedllm_fast import FastTrainLoader, make_fast_evaluator

    history = []
    mf, stub = load_mf(lambda payload, step: history.append(
        {k: float(v) for k, v in payload.items() if k in ("train/loss", "performance/dataset_avg_accuracy",
                                                          "performance/sample_avg_accuracy", "best_accuracy")}))
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    qe_path = workdir / "question_embeddings.pth"
    torch.save(question_embeddings, qe_path)
    mf.args = SimpleNamespace(train_data_path=str(train_csv))
    seed_like_import()
    train_data = pd.read_csv(train_csv)
    test_data = pd.read_csv(eval_csv)
    qe = torch.load(qe_path)
    num_prompts = qe.shape[0]
    num_models = len(test_data["model_id"].unique())
    model_names = list(np.unique(list(test_data["model_name"])))
    train_loader, test_loader = mf.load_and_process_data(train_data, test_data, batch_size=batch_size)
    if fast:
        train_loader = FastTrainLoader(train_loader)
    model = mf.TextMF(question_embeddings=qe, model_embedding_dim=dim, alpha=alpha, num_models=num_models,
                      num_prompts=num_prompts).to(device)
    log = open(log_path, "a", encoding="utf-8") if log_path else open(workdir / "train.log", "a", encoding="utf-8")
    try:
        with contextlib.redirect_stdout(log):
            test_loader, _, acc_dict, category_names, model_names_dict = mf.create_router_dataloader(test_loader,
                                                                                                    str(eval_csv))
            if not model_names_dict and model_names:
                model_names_dict = {i: name for i, name in enumerate(model_names)}
            official_evaluator = mf.evaluator_router
            if fast:
                mf.evaluator_router = make_fast_evaluator(mf)
            try:
                tracker = EvalTracker(mf, model, test_loader, num_epochs)
                save_path = workdir / "saved_model.pth"
                try:
                    mf.train(model, train_loader, test_loader, num_epochs=num_epochs, lr=lr, device=device,
                             eval_mode="router", acc_dict=acc_dict, model_num=model_num, save_path=str(save_path),
                             category_names=category_names, model_names=model_names_dict, ood_keywords=[])
                finally:
                    tracker.close()
            finally:
                mf.evaluator_router = official_evaluator
    finally:
        log.close()
    summary = dict(stub.run.summary)
    if summary.get("best/epoch") != tracker.best_epoch or abs(summary.get("best/dataset_avg_accuracy", -1) -
                                                              tracker.best) > 0:
        raise RuntimeError(f"Tracker disagrees with mf.py's own best: {summary.get('best/epoch')} vs "
                           f"{tracker.best_epoch}")
    info = dict(model_names=model_names_dict, num_prompts=int(num_prompts), num_models=int(num_models),
                best_path=str(save_path).replace(".pth", "_best.pth"), final_path=str(save_path),
                code_best=dict(epoch=summary.get("best/epoch"), dataset_avg=summary.get("best/dataset_avg_accuracy"),
                               sample_avg=summary.get("best/sample_avg_accuracy")),
                code_final_test=dict(dataset_avg=summary.get("test_dataset_avg_accuracy"),
                                     sample_avg=summary.get("test_sample_avg_accuracy")),
                history=history, trainable_parameters=int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
                evaluator="embedllm_fast (exact)" if fast else "mf.py official")
    return model, tracker, info


def noise_free_picks(model, prompt_ids, n_models, device):
    """``TextMF`` inference without input noise (``test_mode=True``), one prompt at a time as the evaluator does."""
    import torch

    model.eval()
    models = torch.arange(n_models, device=device)
    out = []
    with torch.no_grad():
        for pid in np.asarray(prompt_ids):
            prompts = torch.full((n_models,), int(pid), dtype=torch.long, device=device)
            logits = model(models, prompts, test_mode=True)
            out.append(torch.argmax(logits[:, 1] - logits[:, 0]))
    return torch.stack(out).cpu().numpy().astype(np.int64) if out else np.zeros(0, dtype=np.int64)


def load_state(model, path, device):
    import torch

    model.load_state_dict(torch.load(path, map_location=device))
    return model


# ------------------------------------------------------------------------------------------------- replication

def write_replication_inputs(frame, models, all_rows, train_rows, test_rows, vectors_by_text, workdir):
    """The adaptor's files for one split: question_order_ours.csv, train_ours.csv, test_ours.csv (``_write_data_csv``)
    and question_embeddings.pth (``generate_question_embeddings`` with the cache-only generator)."""
    import baselines.adaptors.embedllm_adaptor as adaptor_module
    from baselines.adaptors.common import get_unique_models

    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    all_records = baseline_records(frame, models, all_rows)
    all_models = get_unique_models(all_records)
    all_prompts = sorted({r.prompt for r in all_records})
    model_to_id = {model: idx for idx, model in enumerate(all_models)}
    prompt_to_id = {prompt: idx for idx, prompt in enumerate(all_prompts)}
    adaptor = adaptor_instance(adaptor_module.EmbedLLMAdaptor)
    files = {name: workdir / name for name in ("question_order_ours.csv", "train_ours.csv", "test_ours.csv",
                                                "question_embeddings.pth")}
    with open(files["question_order_ours.csv"], "w", newline="", encoding="utf-8") as f:  # embedllm_adaptor.py 107-112
        writer = csv.writer(f)
        writer.writerow(["prompt_id", "prompt"])
        for prompt_id, prompt in enumerate(all_prompts):
            writer.writerow([prompt_id, prompt])
    log = io_sink()
    with contextlib.redirect_stdout(log):
        adaptor._write_data_csv(files["train_ours.csv"], baseline_records(frame, models, train_rows), prompt_to_id,
                                model_to_id)
        adaptor._write_data_csv(files["test_ours.csv"], baseline_records(frame, models, test_rows), prompt_to_id,
                                model_to_id)
    generator = CachedEmbeddingGenerator(vectors_by_text)
    original = adaptor_module.create_generator
    adaptor_module.create_generator = lambda model_config, cache_config=None: generator
    config_path = workdir / "embedding_config_cache_only.yaml"
    config_path.write_text("embedding_model:\n  api_model_name: gte_Qwen2-7B-instruct\n  generator_type: embedding\n"
                           "  base_url: cache://e08-no-network\n  api_key: cache-only\n", encoding="utf-8")
    try:
        question_embeddings = adaptor.generate_question_embeddings(str(files["question_order_ours.csv"]),
                                                                   embedding_config_path=str(config_path),
                                                                   output_path=str(files["question_embeddings.pth"]))
    finally:
        adaptor_module.create_generator = original
    if generator.hits != len(all_prompts) or tuple(question_embeddings.shape) != (len(all_prompts),
                                                                                    question_embeddings.shape[1]):
        raise RuntimeError(f"Question embeddings: {generator.hits} cache hits for {len(all_prompts)} prompts "
                           "(a CSV round trip may have altered a prompt)")
    return dict(files=files, all_prompts=all_prompts, prompt_to_id=prompt_to_id, model_to_id=model_to_id,
                question_embeddings=question_embeddings,
                sha256={name: file_sha256(p) for name, p in files.items()})


class io_sink:
    def write(self, text):
        return len(text)

    def flush(self):
        pass


def prompt_choices_to_records(frame, models, test_rows, prompt_ids, picks, all_prompts, model_names):
    """Map per-prompt picks back to every test record carrying that prompt (the adaptor merges by prompt text)."""
    name_of = {int(k): v for k, v in model_names.items()}
    if [name_of[i] for i in range(len(models))] != sorted(models) or list(models) != sorted(models):
        raise ValueError("EmbedLLM model ids do not follow the candidate order")
    pick_by_prompt = {all_prompts[int(pid)]: int(m) for pid, m in zip(prompt_ids, picks)}
    position = {int(r): k for k, r in enumerate(np.asarray(test_rows))}
    choices = np.full(len(test_rows), -1, dtype=np.int64)
    for (_, prompt), rows in prompt_groups(frame, test_rows).items():
        for row in rows:
            choices[position[row]] = pick_by_prompt[prompt]
    if (choices < 0).any():
        raise ValueError("Some test records have no EmbedLLM choice")
    return choices


def prompt_level_metrics(frame, models, test_rows, prompt_ids, picks, all_prompts):
    """The code's own unit: one value per prompt, label of the merged prompt (last record wins), category = dataset."""
    labels = frame[list(models)].to_numpy(dtype=float)
    last_row = {}
    for (dataset, prompt), rows in prompt_groups(frame, test_rows).items():
        last_row[prompt] = (dataset, rows[-1])
    values, datasets = [], []
    for pid, m in zip(prompt_ids, picks):
        dataset, row = last_row[all_prompts[int(pid)]]
        values.append(labels[row, int(m)])
        datasets.append(dataset)
    values, datasets = np.asarray(values), np.asarray(datasets)
    per_dataset = {d: float(values[datasets == d].mean()) for d in np.unique(datasets)}
    return dict(sample_avg=float(values.mean()), dataset_avg=float(np.mean(list(per_dataset.values()))),
                per_dataset=per_dataset, n_prompts=int(len(values)))


# ------------------------------------------------------------------------------------------------- fair arm

def write_fair_csv(path, frame, models, rows, universe_position):
    """Record-level CSV in the adaptor's column layout (prompt column left empty: mf.py never reads it). Row order
    as the adaptor: by prompt text, then record order, then candidate order."""
    labels = frame[list(models)].to_numpy(dtype=float)
    rows = sorted(np.asarray(rows).tolist(), key=lambda r: (frame.prompt.iat[r], r))
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["prompt_id", "model_id", "category_id", "label", "model_name", "category", "prompt"])
        for r in rows:
            for m, model in enumerate(models):
                dataset = frame.dataset_id.iat[r]
                writer.writerow([universe_position[r], m, dataset, float(labels[r, m]), model, dataset, ""])
    return file_sha256(path)


def fair_universe(part):
    universe = np.unique(np.concatenate([part["fit"], part["valid"], part["test"]]))
    return universe, {int(r): k for k, r in enumerate(universe)}


def fair_train(frame, models, part, record_embeddings, dim, lr, workdir, device, num_epochs=PAPER["num_epochs"],
               batch_size=PAPER["batch_size"]):
    """Train on the fit rows; the code's own selection runs on the validation rows (they replace the test loader).
    Only fit and validation rows are written to the CSV files; test rows are never read here."""
    import torch

    universe, position = fair_universe(part)
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    fit_csv, valid_csv = workdir / "fit.csv", workdir / "valid.csv"
    sha = dict(fit_csv=write_fair_csv(fit_csv, frame, models, part["fit"], position),
               valid_csv=write_fair_csv(valid_csv, frame, models, part["valid"], position))
    qe = torch.from_numpy(np.ascontiguousarray(record_embeddings[universe], dtype=np.float32))
    sha["question_embeddings"] = array_sha256(qe.numpy())
    model, tracker, info = run_mf(fit_csv, valid_csv, qe, dim, lr, workdir, device, num_epochs=num_epochs,
                                  batch_size=batch_size)
    return model, dict(best_epoch=tracker.best_epoch, best_valid_dataset_avg_noisy=tracker.best,
                       history=tracker.history, info=info, sha256=sha, universe_size=int(len(universe)),
                       best_path=info["best_path"])


def rebuild_model(record_embeddings, part, dim, device, alpha=PAPER["alpha"], n_models=PAPER["model_num"]):
    """An untrained TextMF with the run's question table (to load a saved state)."""
    import torch

    mf, _ = load_mf()
    universe, _ = fair_universe(part)
    qe = torch.from_numpy(np.ascontiguousarray(record_embeddings[universe], dtype=np.float32))
    return mf.TextMF(question_embeddings=qe, model_embedding_dim=dim, alpha=alpha, num_models=n_models,
                     num_prompts=qe.shape[0]).to(device)


def fair_test(model, part, best_path, n_models, device, rows_key="test"):
    """The selected state routes ``part[rows_key]`` once, noise-free."""
    _, position = fair_universe(part)
    load_state(model, best_path, device)
    ids = np.asarray([position[int(r)] for r in part[rows_key]])
    return noise_free_picks(model, ids, n_models, device)
