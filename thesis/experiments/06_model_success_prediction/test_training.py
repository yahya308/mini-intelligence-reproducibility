"""Synthetic E06 checks: exact LoRA update, grouped validation, and conservative fallback."""

import copy
import json
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

import train
from model import ALPHA, RANK, LastProjectionRouter, SuccessHead


class TrainingTests(unittest.TestCase):
    def test_adapter_matches_actual_weight_update_and_gradients(self):
        torch.manual_seed(17)
        hidden, width = 12, 19
        adapter = LastProjectionRouter(SuccessHead(hidden, 4), nn.LayerNorm(hidden), width, hidden).eval()
        residual = torch.randn(7, hidden)
        activation = torch.randn(7, width)
        base = torch.randn(hidden, width)
        before_norm = residual + activation @ base.T
        frozen = adapter.head(adapter.final_norm(before_norm))
        torch.testing.assert_close(adapter(before_norm, activation), frozen, rtol=0, atol=0)
        with torch.no_grad():
            adapter.adapter_up.weight.normal_(std=0.1)
        explicit = copy.deepcopy(adapter)
        effective = base + (ALPHA / RANK) * explicit.adapter_up.weight @ explicit.adapter_down.weight
        expected = explicit.head(explicit.final_norm(residual + activation @ effective.T))
        actual = adapter(before_norm, activation)
        torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)
        expected.square().sum().backward()
        actual.square().sum().backward()
        for left, right in [(adapter.adapter_up, explicit.adapter_up), (adapter.adapter_down, explicit.adapter_down)]:
            torch.testing.assert_close(left.weight.grad, right.weight.grad, rtol=1e-4, atol=2e-6)
        self.assertFalse(any(p.requires_grad for p in adapter.final_norm.parameters()))

    def test_validation_groups_are_disjoint_from_fit_and_outer_test(self):
        prompts = np.array([str(i // 2) for i in range(74)])
        outer_train = np.arange(60)
        fit, val = train.inner_partition(outer_train, prompts, 42)
        self.assertEqual(set(fit) | set(val), set(outer_train))
        self.assertFalse(set(prompts[fit]) & set(prompts[val]))
        self.assertFalse(set(prompts[val]) & set(prompts[60:]))
        self.assertEqual(len(val), 2 * round(30 * train.VALIDATION_SHARE))
        np.testing.assert_array_equal(val, train.inner_partition(outer_train, prompts, 42)[1])

    def test_threshold_selection_uses_realized_success_and_ties_conservatively(self):
        p = np.array([[.50, .55], [.40, .80], [.60, .45]])
        y = np.array([[1, 0], [0, 1], [1, 0]])
        threshold, totals = train.select_threshold(p, y, best=0)
        self.assertEqual(threshold, .2)
        self.assertEqual(max(totals), 3)
        raw, applied, fallback = train.routing_choices(p, 0, threshold)
        np.testing.assert_array_equal(raw, [1, 1, 0])
        np.testing.assert_array_equal(applied, [0, 1, 0])
        np.testing.assert_array_equal(fallback, [True, False, True])
        threshold, _ = train.select_threshold(p, np.ones_like(y), best=0)
        self.assertTrue(np.isinf(threshold))

    def test_training_restores_best_validation_checkpoint_and_updates_adapter(self):
        torch.manual_seed(12)
        torch.set_num_threads(1)
        n, hidden, intermediate = 96, 12, 20
        pre_norm, activated = torch.randn(n, hidden), torch.randn(n, intermediate)
        norm = nn.LayerNorm(hidden).requires_grad_(False)
        fit, val = np.arange(70), np.arange(70, 86)
        y = np.random.default_rng(4).integers(2, size=(n, 4)).astype(np.float32)
        with patch.object(train, "EPOCHS", 2):
            for arm, parts in [("A", (norm(pre_norm),)), ("B", (pre_norm, activated))]:
                model, p, info = train.fit_arm(arm, parts, norm, fit, val, y[fit], y[val], 42)
                self.assertEqual(p.shape, (len(val), 4))
                self.assertEqual(info["best_epoch"], 1 + np.argmin([row["val_bce"] for row in info["history"]]))
                bce = -(y[val] * np.log(p) + (1 - y[val]) * np.log1p(-p)).mean()
                self.assertAlmostEqual(float(bce), info["min_val_bce"], places=5)
                if arm == "B":
                    self.assertGreater(float(model.adapter_up.weight.detach().abs().sum()), 0.)

    @unittest.skipUnless((train.EXPERIMENT / ".cache/checkpoints/arcc_B.pt").exists() and train.FEATURES.exists()
                         and (train.EXPERIMENT / "artifacts/e06_probabilities.npz").exists(),
                         "Full integration check needs local trained checkpoints, features and probabilities")
    @torch.no_grad()
    def test_reload_all_checkpoints_on_cpu(self):
        from encoder import REVISION, load_final_mlp

        torch.set_num_threads(4)
        exp = train.EXPERIMENT
        manifest = json.loads((exp / "results/training_info.json").read_text(encoding="utf-8"))
        final = load_final_mlp("cpu").eval()
        with np.load(train.FEATURES) as features, np.load(exp / "artifacts/e06_probabilities.npz") as predictions:
            query_keys = ["dataset_id", "split", "record_index"]
            positions = {key: i for i, key in enumerate(zip(*(features[k] for k in query_keys)))}
            keys = list(zip(*(predictions[k] for k in query_keys)))
            groups = predictions["split_id"]
            pooled, residual = features["pooled"], features["residual"]
            for label, split in manifest["per_split"].items():
                rows = np.flatnonzero(groups == label)
                sample = rows[np.linspace(0, len(rows) - 1, 32, dtype=int)]
                src = [positions[keys[i]] for i in sample]
                pre_norm, intermediate = final.forward_parts(torch.from_numpy(residual[src]))
                for arm, record in split["arms"].items():
                    path = exp / record["checkpoint"]
                    self.assertEqual(train.file_hash(path), record["checkpoint_sha256"])
                    saved = torch.load(path, map_location="cpu", weights_only=True)
                    self.assertEqual(saved["laya_model_revision"], REVISION)
                    self.assertEqual(saved["laya_package"]["protocol_commit"], train.LAYA_PACKAGE_COMMIT)
                    head = SuccessHead(pooled.shape[1], len(manifest["models"]))
                    model = head if arm == "A" else LastProjectionRouter(head, final.final_norm, intermediate.shape[1], pooled.shape[1])
                    model.load_state_dict(saved["state_dict"], strict=True)
                    model.eval()
                    logits = model(torch.from_numpy(pooled[src])) if arm == "A" else model(pre_norm, intermediate)
                    actual = logits.sigmoid().numpy()
                    expected = predictions[arm][sample]
                    np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5)
                    np.testing.assert_array_equal(actual.argmax(axis=1), expected.argmax(axis=1))


if __name__ == "__main__":
    unittest.main()
