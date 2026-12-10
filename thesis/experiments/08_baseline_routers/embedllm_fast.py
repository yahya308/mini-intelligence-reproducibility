"""Exact, faster stand-ins for two slow parts of EmbedLLM's ``mf.py`` (Değişiklik 1, S1; prototype by the independent
auditor). Both compute bit-for-bit what the originals compute and consume the random number generators identically;
``test_e08_embedllm_fast.py`` checks this against the official path on CUDA after every evaluator call.

* ``make_fast_evaluator(mf)`` replaces ``mf.evaluator_router`` (mf.py 139-263). Per prompt it runs the same forward as
  ``TextMF.forward`` with ``test_mode=False`` (embedding lookups, ``q += randn_like(q) * alpha``, the two linear
  layers) through the same functional calls the modules make, with the same [20]-row shapes, so the kernels, the
  logits and the CUDA RNG draws (one ``randn_like([20, 3584])`` per prompt) are the original ones. Differences:
  the router loader's tensors are moved to the GPU once (instead of four host-to-device copies per prompt); no host
  synchronisation inside the loop; the per-prompt bookkeeping runs afterwards on CPU lists in the original order;
  ``iter(test_iter)`` is called once, which draws the one CPU RNG value (DataLoader ``_base_seed``) the original
  ``for`` loop draws. The accounting after the loop is mf.py 185-263 verbatim. The picks of the last call are kept in
  ``evaluator.last_selection`` (so EvalTracker needs no forward hook).
* ``FastTrainLoader`` replaces the unshuffled training DataLoader (SequentialSampler, per-sample ``__getitem__`` and
  default collate of 0-d tensors, ≈ 2 s/epoch of Python for 160k rows): it yields the same consecutive slices and
  first creates and drops an iterator of the original loader (the same CPU RNG draw).

Not used (not bit-exact): batching the per-prompt linear layers into one GEMM (cuBLAS picks other kernels; max |Δ|
≈ 1e-7 in the logits).
"""

import time

import torch
import torch.nn.functional as F


def _router_tensors(loader, device):
    cached = getattr(loader, "_e08_fast", None)
    if cached is not None and cached[0] == str(device):
        return cached[1]
    prompts, models, labels, categories = loader.dataset.tensors
    k = loader.batch_size
    n = len(prompts) // k
    if n * k != len(prompts):
        raise ValueError("router loader length is not a multiple of its batch size")
    gpu = (prompts.view(n, k).to(device), models.view(n, k).to(device))
    cpu = (prompts.view(n, k)[:, 0].tolist(), labels.view(n, k).tolist(), categories.view(n, k)[:, 0].tolist())
    loader._e08_fast = (str(device), (gpu, cpu))
    return gpu, cpu


def noisy_logits(net, models, prompts):
    """``TextMF.forward(models, prompts, test_mode=False)`` through the modules' own functional calls."""
    p = F.embedding(models, net.P.weight, net.P.padding_idx, net.P.max_norm, net.P.norm_type,
                    net.P.scale_grad_by_freq, net.P.sparse)
    q = F.embedding(prompts, net.Q.weight, net.Q.padding_idx, net.Q.max_norm, net.Q.norm_type,
                    net.Q.scale_grad_by_freq, net.Q.sparse)
    q += torch.randn_like(q) * net.alpha
    q = F.linear(q, net.text_proj.weight, net.text_proj.bias)
    return F.linear(p * q, net.classifier.weight, net.classifier.bias)


def make_fast_evaluator(mf):
    print_minor_header = mf.print_minor_header

    def evaluator_router(net, test_iter, devices, acc_dict, model_num=112, category_names=None, model_names=None,
                         ood_keywords=None):
        start_time = time.time()
        net.eval()
        category_successes = {}
        category_counts = {}
        model_counts = [0] * model_num
        correctness_result = {}
        (P, M), (prompt_ids, labels, cats) = _router_tensors(test_iter, devices[0])
        iter(test_iter)  # the original `for ... in test_iter` draws one CPU RNG value here
        with torch.no_grad():
            picks = []
            for k in range(P.shape[0]):
                logits = noisy_logits(net, M[k], P[k])
                logit_diff = logits[:, 1] - logits[:, 0]
                picks.append(torch.argmax(logit_diff))
            picks = torch.stack(picks).cpu().tolist() if picks else []
        evaluator_router.last_selection = (list(prompt_ids), list(picks))
        for prompt_id, category, row, selected_model in zip(prompt_ids, cats, labels, picks):
            model_counts[selected_model] += 1
            is_successful = int(row[selected_model] == 1)
            if category not in category_successes:
                category_successes[category] = 0
                category_counts[category] = 0
            category_counts[category] += 1
            if is_successful:
                category_successes[category] += 1
            correctness_result[prompt_id] = is_successful
        # ---- from here on: mf.py 185-263 verbatim ----
        category_accuracies = {}
        category_metrics = {}
        print_minor_header("Dataset Accuracies")
        for category in sorted(category_counts.keys()):
            acc = float(category_successes[category] / category_counts[category])
            category_accuracies[category] = acc
            if category_names and category in category_names:
                category_name = category_names[category]
            else:
                category_name = f"Category {category}"
            print(f"{category_name:20} {acc:.4f} ({category_successes[category]}/{category_counts[category]})")
            category_metrics[f"category/{category_name}"] = acc
        total_successes = sum(category_successes.values())
        total_prompts = sum(category_counts.values())
        sample_level_accuracy = float(total_successes / total_prompts)
        dataset_level_accuracy = sum(category_accuracies.values()) / len(category_accuracies) if category_accuracies else 0
        print_minor_header("Summary Metrics")
        print(f"  Dataset-Level Average Accuracy: {dataset_level_accuracy:.4f} (unweighted)")
        print(f"  Sample-Level Average Accuracy:  {sample_level_accuracy:.4f} (weighted)")
        print(f"  Total Samples: {total_prompts} | Correct: {total_successes}")
        print_minor_header("Model Routing Distribution")
        total_prompts = sum(model_counts)
        model_percentages = {}
        sorted_models = sorted([(model_id, count) for model_id, count in enumerate(model_counts) if count > 0],
                               key=lambda x: x[1], reverse=True)
        for model_id, count in sorted_models[:10]:
            percentage = (count / total_prompts) * 100
            model_name = model_names.get(model_id, f"Model {model_id}") if model_names else f"Model {model_id}"
            model_percentages[f"routing/model_{model_id}"] = percentage
            print(f"{model_name}: {count} prompts ({percentage:.2f}%)")
        summary_metrics = {
            "performance/dataset_avg_accuracy": dataset_level_accuracy,
            "performance/sample_avg_accuracy": sample_level_accuracy,
        }
        routing_metrics = {
            "routing/total_models_used": len([c for c in model_counts if c > 0]),
            "routing/top_model_percentage": model_percentages.get(f"routing/model_{sorted_models[0][0]}", 0)
            if sorted_models else 0,
        }
        all_metrics = {**summary_metrics, **category_metrics, **model_percentages, **routing_metrics}
        net.train()
        end_time = time.time()
        print(f"Time used to route {total_prompts} questions: {end_time - start_time:.2f}s")
        return dataset_level_accuracy, sample_level_accuracy, correctness_result, model_counts, category_accuracies, all_metrics

    evaluator_router.__name__ = "evaluator_router"
    evaluator_router.e08_fast = True
    evaluator_router.last_selection = None
    return evaluator_router


class FastTrainLoader:
    """Stands in for mf.py's unshuffled training DataLoader: the same consecutive slices; each iteration first creates
    (and drops) an iterator of the original DataLoader, which draws the same CPU RNG value as the original loop."""

    def __init__(self, loader):
        self.loader = loader
        self.dataset = loader.dataset
        self.batch_size = loader.batch_size
        ds = loader.dataset
        self._tensors = (ds.models, ds.prompts, ds.labels)

    def __len__(self):
        return len(self.loader)

    def __iter__(self):
        iter(self.loader)
        n = len(self._tensors[0])
        for start in range(0, n, self.batch_size):
            yield tuple(t[start:start + self.batch_size] for t in self._tensors)
