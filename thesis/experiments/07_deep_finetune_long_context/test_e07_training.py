"""CPU checks: length bucketing (protocol test 4), early stopping and best-state restore (test 6), the learning-rate
schedule, the loss scaling of gradient accumulation and both deep variants' optimizer groups on a toy encoder."""

import math
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch
from torch import nn

import pipeline  # noqa: F401  (puts E06 on sys.path)
import deep_train
from bucketing import (CHUNK, LOGICAL_BATCH, MICRO_TOKEN_CAP, eval_batches, logical_batches, micro_batches,
                       padded_tokens, steps_per_epoch)
from deep_model import (ClsOnlyFP32MLP, DeepRouter, build_router, count_parameters, encoder_trainable,
                        lora_parameters, prepare_encoder, trainable_state)
from deep_train import DeepSettings, EarlyStopping, RunData, lr_factor, optimizer_groups, planned_steps, train_deep


class ToyMLP(nn.Module):
    def __init__(self, hidden, inner):
        super().__init__()
        self.Wi = nn.Linear(hidden, 2 * inner, bias=False)
        self.Wo = nn.Linear(inner, hidden, bias=False)
        self.act = nn.GELU()
        self.drop = nn.Identity()

    def forward(self, x):
        a, gate = self.Wi(x).chunk(2, dim=-1)
        return self.Wo(self.drop(self.act(a) * gate))


class ToyAttention(nn.Module):
    """Masked mean mixing through Wqkv/Wo (stands in for attention; same parameter names as ModernBERT)."""

    def __init__(self, hidden):
        super().__init__()
        self.Wqkv = nn.Linear(hidden, 3 * hidden, bias=False)
        self.Wo = nn.Linear(hidden, hidden, bias=False)

    def forward(self, x, mask):
        q, k, v = self.Wqkv(x).chunk(3, dim=-1)
        scores = (q @ k.transpose(1, 2)) / math.sqrt(x.shape[-1])
        scores = scores.masked_fill(~mask[:, None, :].bool(), -1e9)
        return self.Wo(scores.softmax(-1) @ v)


class ToyLayer(nn.Module):
    gradient_checkpointing = False

    def __init__(self, hidden, inner):
        super().__init__()
        self.attn_norm = nn.LayerNorm(hidden, bias=False)
        self.attn = ToyAttention(hidden)
        self.mlp_norm = nn.LayerNorm(hidden, bias=False)
        self.mlp = ToyMLP(hidden, inner)

    def forward(self, h, mask):
        h = h + self.attn(self.attn_norm(h), mask)
        return h + self.mlp(self.mlp_norm(h))


class ToyEncoder(nn.Module):
    def __init__(self, vocab=50, hidden=16, inner=24, layers=2):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=hidden)
        self.embeddings = nn.Embedding(vocab, hidden)
        self.layers = nn.ModuleList([ToyLayer(hidden, inner) for _ in range(layers)])
        self.final_norm = nn.LayerNorm(hidden, bias=False)

    def forward(self, input_ids, attention_mask):
        h = self.embeddings(input_ids)
        for layer in self.layers:
            h = layer(h, attention_mask)
        return SimpleNamespace(last_hidden_state=self.final_norm(h))


def toy_data(n=120, seed=0, max_len=30):
    rng = np.random.default_rng(seed)
    lengths = rng.integers(3, max_len, size=n)
    inputs = [rng.integers(1, 50, size=L).astype(np.int64) for L in lengths]
    labels = rng.integers(0, 2, size=(n, 20)).astype(np.float32)
    return inputs, lengths, labels


def toy_router(variant, seed=0):
    torch.manual_seed(seed)
    encoder = prepare_encoder(ToyEncoder(), variant)
    return build_router(encoder, 20, variant, None, 42 + seed, "cpu")


class BucketingTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1)
        self.lengths = np.concatenate([rng.integers(5, 425, size=3000), rng.integers(2049, 2603, size=40)])
        self.fit = np.sort(rng.choice(len(self.lengths), 2500, replace=False))

    def test_every_fit_query_once_per_epoch_and_batch_sizes(self):
        rng = np.random.default_rng(42)
        for _ in range(3):
            batches = logical_batches(self.fit, self.lengths, rng)
            flat = np.concatenate(batches)
            self.assertEqual(sorted(flat.tolist()), self.fit.tolist())
            self.assertTrue(all(len(b) <= LOGICAL_BATCH for b in batches))
            self.assertEqual(len(batches), steps_per_epoch(len(self.fit)))
            self.assertEqual(sum(len(b) < LOGICAL_BATCH for b in batches), 1)  # only the last chunk's remainder

    def test_batches_come_from_one_chunk_and_are_length_sorted(self):
        rng = np.random.default_rng(42)
        permutation = np.random.default_rng(42).permutation(len(self.fit))
        chunk_of = {row: k // CHUNK for k, row in enumerate(self.fit[permutation])}
        for batch in logical_batches(self.fit, self.lengths, rng):
            self.assertEqual(len({chunk_of[r] for r in batch}), 1)
            self.assertTrue(np.all(np.diff(self.lengths[batch]) >= 0))

    def test_micro_batches_respect_the_token_cap(self):
        rng = np.random.default_rng(42)
        for batch in logical_batches(self.fit, self.lengths, rng):
            micro = micro_batches(batch, self.lengths)
            self.assertEqual(sorted(np.concatenate(micro).tolist()), sorted(batch.tolist()))
            for m in micro:
                if len(m) > 1:
                    self.assertLessEqual(padded_tokens(m, self.lengths), MICRO_TOKEN_CAP)
                else:
                    self.assertTrue(padded_tokens(m, self.lengths) <= MICRO_TOKEN_CAP or len(m) == 1)
        long_rows = np.flatnonzero(self.lengths > MICRO_TOKEN_CAP)
        micro = micro_batches(np.concatenate([long_rows[:3], self.fit[:5]]), self.lengths)
        self.assertTrue(all(len(m) == 1 for m in micro if self.lengths[m].max() > MICRO_TOKEN_CAP))

    def test_deterministic_for_a_seed(self):
        a = logical_batches(self.fit, self.lengths, np.random.default_rng(999))
        b = logical_batches(self.fit, self.lengths, np.random.default_rng(999))
        c = logical_batches(self.fit, self.lengths, np.random.default_rng(1000))
        self.assertTrue(all(np.array_equal(x, y) for x, y in zip(a, b)) and len(a) == len(b))
        self.assertFalse(all(np.array_equal(x, y) for x, y in zip(a, c)))
        self.assertEqual([m.tolist() for m in micro_batches(a[0], self.lengths)],
                         [m.tolist() for m in micro_batches(b[0], self.lengths)])

    def test_eval_batches_sorted_by_length(self):
        rows = self.fit[:37]
        batches = eval_batches(rows, self.lengths, 8)
        positions = np.concatenate(batches)
        self.assertEqual(sorted(positions.tolist()), list(range(37)))
        self.assertTrue(np.all(np.diff(self.lengths[rows[positions]]) >= 0))
        self.assertEqual([len(b) for b in batches], [8, 8, 8, 8, 5])


class ScheduleAndStoppingTests(unittest.TestCase):
    def test_linear_warmup_then_decay_to_zero(self):
        total, warmup = planned_steps(6825, DeepSettings("lora", 2e-4))
        self.assertEqual(total, 5 * 427)
        self.assertEqual(warmup, math.ceil(0.06 * total))
        factors = [lr_factor(s, warmup, total) for s in range(total + 1)]
        self.assertAlmostEqual(factors[0], 1 / warmup)
        self.assertEqual(factors[warmup - 1], 1.0)
        self.assertEqual(factors[warmup], 1.0)
        self.assertEqual(factors[total], 0.0)
        self.assertTrue(all(b <= a for a, b in zip(factors[warmup:], factors[warmup + 1:])))

    def test_early_stopping_patience_two_and_earliest_tie(self):
        stopper = EarlyStopping(2)
        sequence = [0.50, 0.40, 0.40, 0.45]
        improved = [stopper.update(e, v) for e, v in enumerate(sequence, start=1)]
        self.assertEqual(improved, [True, True, False, False])
        self.assertEqual((stopper.best_epoch, stopper.best), (2, 0.40))
        self.assertTrue(stopper.stop)
        stopper = EarlyStopping(2)
        for e, v in enumerate([0.5, 0.6, 0.45, 0.46], start=1):
            stopper.update(e, v)
        self.assertFalse(stopper.stop)
        self.assertEqual(stopper.best_epoch, 3)
        with self.assertRaises(ValueError):
            EarlyStopping(2).update(1, float("nan"))

    def test_training_stops_after_two_bad_epochs_and_restores_the_best_state(self):
        inputs, lengths, labels = toy_data()
        router = toy_router("lora")
        data = RunData(inputs, lengths, labels, 0, "cpu")
        fit, valid = np.arange(90), np.arange(90, 120)
        scripted = iter([0.50, 0.40, 0.40, 0.45, 0.30])
        snapshots = []
        real_state = deep_train.trainable_state

        def record_state(r):
            state = real_state(r)
            snapshots.append(state)
            return state

        real_bce = deep_train.bce_mean
        calls = []

        def fake_bce(logits, y):
            calls.append(1)
            return next(scripted) if len(calls) <= 4 else real_bce(logits, y)

        settings = DeepSettings("lora", 1e-3, amp=None, max_epochs=5, logical_batch=16, micro_token_cap=64)
        with mock.patch.object(deep_train, "bce_mean", fake_bce), \
                mock.patch.object(deep_train, "trainable_state", record_state):
            record, best_logits = train_deep(router, data, fit, valid, settings, batch_seed=42, log=lambda *_: None)
        self.assertEqual(record["epochs_run"], 4)
        self.assertTrue(record["stopped_early"])
        self.assertEqual(record["best_epoch"], 2)
        self.assertEqual(record["min_val_bce"], 0.40)
        self.assertEqual(len(snapshots), 2)  # epochs 1 and 2 improved
        restored = trainable_state(router)
        for name, value in snapshots[-1]["encoder"].items():
            torch.testing.assert_close(restored["encoder"][name], value, rtol=0, atol=0)
        for name, value in snapshots[-1]["head"].items():
            torch.testing.assert_close(restored["head"][name], value, rtol=0, atol=0)
        self.assertEqual(record["restore_check_max_abs_logit_diff"], 0.0)


class VariantTests(unittest.TestCase):
    def test_lora_variant_trains_only_adapters_and_head(self):
        router = toy_router("lora")
        counts = count_parameters(router)
        self.assertEqual(counts["encoder"], sum(p.numel() for _, p in lora_parameters(router.encoder)))
        groups = optimizer_groups(router, DeepSettings("lora", 2e-4))
        self.assertEqual([g["name"] for g in groups], ["head", "lora"])
        self.assertEqual([g["weight_decay"] for g in groups], [0.01, 0.01])
        self.assertEqual(groups[1]["lr"], 2e-4)
        self.assertIsInstance(router.encoder.layers[-1].mlp, ClsOnlyFP32MLP)
        self.assertTrue(all(float(m.lora_B.weight.detach().abs().sum()) == 0 for _, m in
                            __import__("deep_model").lora_modules(router.encoder)))

    def test_full_variant_trains_everything_without_decay_on_norms(self):
        router = toy_router("full")
        names = [n for n, _ in encoder_trainable(router.encoder, "full")]
        self.assertIn("embeddings.weight", names)
        self.assertIn("layers.1.mlp.Wi.weight", names)  # canonical name through the CLS-only wrapper
        groups = optimizer_groups(router, DeepSettings("full", 2e-5))
        self.assertEqual([g["name"] for g in groups], ["head", "encoder_decay", "encoder_no_decay"])
        no_decay = {id(p) for p in groups[2]["params"]}
        norms = [m.weight for m in router.encoder.modules() if isinstance(m, nn.LayerNorm)]
        self.assertEqual(no_decay, {id(p) for p in norms})
        self.assertEqual(groups[2]["weight_decay"], 0.0)
        self.assertEqual(sum(p.numel() for g in groups for p in g["params"]),
                         sum(p.numel() for p in router.parameters() if p.requires_grad))

    def test_both_variants_run_end_to_end_on_cpu(self):
        inputs, lengths, labels = toy_data(60)
        for variant in ("lora", "full"):
            router = toy_router(variant)
            data = RunData(inputs, lengths, labels, 0, "cpu")
            settings = DeepSettings(variant, 1e-3, amp=None, max_epochs=2, micro_token_cap=64)
            record, logits = train_deep(router, data, np.arange(40), np.arange(40, 60), settings, 42, log=lambda *_: None)
            self.assertEqual(logits.shape, (20, 20))
            self.assertEqual(record["history"][0]["skipped_steps"], 0)

    def test_accumulation_loss_scaling_matches_one_batch(self):
        """sum-BCE / (rows in logical batch x 20), summed over micro-batches == mean BCE of the batch (toy, fp32)."""
        inputs, lengths, labels = toy_data(12, max_len=20)
        router = toy_router("lora")
        router.eval()
        with torch.no_grad():
            for _, p in lora_parameters(router.encoder):
                p.normal_(std=0.1)
        data = RunData(inputs, lengths, labels, 0, "cpu")
        rows = np.arange(12)

        def grads(groups):
            router.zero_grad(set_to_none=True)
            for g in groups:
                ids, mask = data.batch(g)
                logits = router.head(router.encoder(input_ids=ids, attention_mask=mask).last_hidden_state[:, 0])
                loss = torch.nn.functional.binary_cross_entropy_with_logits(
                    logits, data.targets(g), reduction="sum") / (len(rows) * 20)
                loss.backward()
            return torch.cat([p.grad.flatten() for p in router.parameters() if p.requires_grad])

        one = grads([rows])
        acc = grads(micro_batches(rows, lengths, 40))
        torch.testing.assert_close(acc, one, rtol=1e-5, atol=1e-7)

    def test_padding_does_not_leak_into_cls(self):
        router = toy_router("lora")
        router.eval()
        inputs, lengths, labels = toy_data(4)
        data = RunData(inputs, lengths, labels, 0, "cpu")
        with torch.no_grad():
            alone = router(*data.batch(np.array([0])))
            padded = router(*data.batch(np.array([0, int(np.argmax(lengths))])))[:1]
        torch.testing.assert_close(alone, padded, rtol=1e-5, atol=1e-6)



class GuardTests(unittest.TestCase):
    """Audit S4, S7/S8: fp32 full checkpoints reload exactly; nonfinite losses and GradScaler skips abort."""

    def test_full_checkpoint_is_fp32_and_reloads_exactly(self):
        import tempfile
        from pathlib import Path

        from deep_model import load_trainable_state
        from deep_train import load_full_checkpoint, save_full_checkpoint

        router = toy_router("full")
        with torch.no_grad():
            for param in router.parameters():
                param.add_(torch.randn_like(param) * 0.01)
        before = trainable_state(router)
        inputs, lengths, labels = toy_data(10)
        data = RunData(inputs, lengths, labels, 0, "cpu")
        router.eval()
        with torch.no_grad():
            logits = router(*data.batch(np.arange(10)))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "full.safetensors"
            save_full_checkpoint(path, router, dict(note="test"))
            state = load_full_checkpoint(path)
        self.assertTrue(all(v.dtype == torch.float32 for v in state["encoder"].values()))
        for name, value in before["encoder"].items():
            self.assertTrue(torch.equal(state["encoder"][name], value), name)
        fresh = toy_router("full", seed=1)
        load_trainable_state(fresh, state)
        fresh.eval()
        with torch.no_grad():
            torch.testing.assert_close(fresh(*data.batch(np.arange(10))), logits, rtol=0, atol=0)

    def nan_router(self, variant="lora"):
        router = toy_router(variant)
        original = router.head.forward
        router.head.forward = lambda x: original(x) * float("nan")
        return router

    def test_nonfinite_loss_raises_in_any_precision(self):
        inputs, lengths, labels = toy_data(40)
        for amp in (None, "fp16"):
            data = RunData(inputs, lengths, labels, 0, "cpu")
            settings = DeepSettings("lora", 1e-3, amp=amp, max_epochs=1, micro_token_cap=64)
            with self.assertRaises(FloatingPointError):
                train_deep(self.nan_router(), data, np.arange(30), np.arange(30, 40), settings, 42,
                           log=lambda *_: None)

    def test_gradscaler_skips_abort_training(self):
        inputs, lengths, labels = toy_data(40)
        router = toy_router("lora")
        router.amp = None  # forward in fp32 on CPU; the fp16 setting still turns the GradScaler on
        weight = router.head.layers[-1].weight
        weight.register_hook(lambda grad: grad * float("inf"))  # every step overflows
        data = RunData(inputs, lengths, labels, 0, "cpu")
        settings = DeepSettings("lora", 1e-3, amp="fp16", max_epochs=1, micro_token_cap=64)
        with self.assertRaisesRegex(FloatingPointError, "GradScaler skipped"):
            train_deep(router, data, np.arange(30), np.arange(30, 40), settings, 42, log=lambda *_: None)


if __name__ == "__main__":
    unittest.main()
