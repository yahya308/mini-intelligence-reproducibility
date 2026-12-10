"""GPU checks on the real Laya encoder (fp32): LoRA with B = 0 is the frozen encoder, checkpoint round trip, dynamic
gradient checkpointing and gradient accumulation over packed micro-batches (protocol tests 1-3)."""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import tempfile  # noqa: E402
import unittest  # noqa: E402
from pathlib import Path  # noqa: E402
from unittest import mock  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import pipeline  # noqa: E402,F401  (puts E06 on sys.path)
from bucketing import micro_batches  # noqa: E402
from deep_model import (DeepRouter, LoRALinear, build_router, enable_dynamic_checkpointing, lora_parameters,  # noqa: E402
                        load_trainable_state, prepare_encoder, reset_lora, set_checkpointing)
from deep_train import RunData, checkpoint_payload  # noqa: E402


def real_prompts():
    """Short real prompts (ARC-Challenge, at most 235 tokens) from the bench files or an E07 export file."""
    source = os.environ.get("E07_INPUTS", "bench")
    try:
        if source == "bench":
            from data import arc_frame, candidate_models  # E06

            return arc_frame(candidate_models()[:1], outcomes=False).prompt.tolist()
        from datasource import read_export

        frame = read_export(source)[0]
        return frame.prompt[frame.dataset_id == "arcc"].tolist()
    except Exception as error:  # noqa: BLE001
        raise unittest.SkipTest(f"no real prompts available: {error}")


def gpu_available():
    if not torch.cuda.is_available():
        return False
    try:
        from encoder import checkpoint_path  # E06

        return (checkpoint_path() / "model.safetensors").exists()
    except Exception:  # noqa: BLE001
        return False


@unittest.skipUnless(gpu_available(), "needs CUDA and the pinned Laya checkpoint")
class RealEncoderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from deep_model import load_base_encoder
        from views import load_tokenizer, tokenize

        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        cls.encoder, _ = load_base_encoder("cuda")
        tokenizer = load_tokenizer()
        prompts = real_prompts()
        contents = tokenize(prompts[:64], tokenizer)
        order = np.argsort([len(c) for c in contents])
        picked = [contents[i] for i in order[[0, 5, 20, 40, 55, 63]]]  # varied lengths
        cls.inputs = [np.asarray((tokenizer.cls_token_id, *c, tokenizer.sep_token_id), dtype=np.int64) for c in picked]
        cls.lengths = np.asarray([len(x) for x in cls.inputs])
        cls.pad = tokenizer.pad_token_id
        rng = np.random.default_rng(3)
        cls.labels = rng.integers(0, 2, size=(len(cls.inputs), 20)).astype(np.float32)
        cls.data = RunData(cls.inputs, cls.lengths, cls.labels, cls.pad, "cuda")
        rows = np.arange(len(cls.inputs))
        ids, mask = cls.data.batch(rows)
        with torch.no_grad():  # references from the untouched encoder, fp32, before any wrapper
            cls.stock_cls = cls.encoder(input_ids=ids, attention_mask=mask).last_hidden_state[:, 0].float().clone()
            cls.e06_cls = cls.e06_replay(ids, mask)
        prepare_encoder(cls.encoder, "lora")
        enable_dynamic_checkpointing(cls.encoder)

    @classmethod
    def e06_replay(cls, ids, mask):
        """E06's frozen feature path in fp32: residual before the last MLP at CLS -> fp32 MLP + final_norm."""
        from encoder import load_final_mlp  # E06

        captured = []
        last = cls.encoder.layers[-1]
        handle = last.mlp_norm.register_forward_pre_hook(lambda m, a: captured.append(a[0][:, 0].float()))
        try:
            cls.encoder(input_ids=ids, attention_mask=mask)
        finally:
            handle.remove()
        return load_final_mlp("cuda")(captured[0])

    def router(self, amp=None, seed=42):
        router = build_router(self.encoder, 20, "lora", amp, seed, "cuda")
        router.amp = amp
        return router

    def all_rows(self):
        return np.arange(len(self.inputs))

    def test_1a_zero_B_is_exactly_the_frozen_encoder(self):
        router = self.router()
        ids, mask = self.data.batch(self.all_rows())
        for train_mode in (False, True):
            router.train(train_mode)
            torch.manual_seed(0)
            with torch.no_grad():
                adapted = router.cls(ids, mask)
                with mock.patch.object(LoRALinear, "forward", lambda module, x: module.base(x)):
                    frozen = router.cls(ids, mask)
            torch.testing.assert_close(adapted, frozen, rtol=0, atol=0)
        # The CLS-only fp32 last MLP is the same function as the stock encoder and E06's replay.
        torch.testing.assert_close(adapted, self.stock_cls, rtol=0, atol=2e-5)
        torch.testing.assert_close(adapted, self.e06_cls, rtol=0, atol=2e-5)

    def test_1b_checkpoint_round_trip_gives_identical_predictions(self):
        router = self.router()
        with torch.no_grad():
            for _, param in lora_parameters(self.encoder):
                param.normal_(std=0.02)
            for param in router.head.parameters():
                param.add_(0.01)
        router.eval()
        ids, mask = self.data.batch(self.all_rows())
        with torch.no_grad():
            before = router(ids, mask)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ckpt.pt"
            pipeline.torch_save(path, checkpoint_payload(router, dict(note="test")))
            fresh = self.router(seed=7)  # different A init, B zero, different head
            with torch.no_grad():
                self.assertFalse(torch.equal(fresh(ids, mask), before))
            payload = torch.load(path, map_location="cpu", weights_only=True)
            load_trainable_state(fresh, payload["state"])
        fresh.eval()
        with torch.no_grad():
            after = fresh(ids, mask)
        torch.testing.assert_close(after, before, rtol=0, atol=0)

    def test_1c_restoring_pretrained_weights_is_exact(self):
        """Full fine-tuning restarts every run from the checkpoint file; that must equal what laya.load built."""
        from deep_model import restore_pretrained

        before = {n: p.detach().to("cpu", copy=True) for n, p in self.encoder.named_parameters() if ".lora_" not in n}
        with torch.no_grad():
            for name, param in self.encoder.named_parameters():
                if ".lora_" not in name:
                    param.add_(1.0)
        restored = restore_pretrained(self.encoder)
        self.assertEqual(restored, len(before))
        for name, param in self.encoder.named_parameters():
            if ".lora_" not in name:
                self.assertTrue(torch.equal(param.detach().cpu(), before[name]), name)

    def loss_and_grads(self, router, rows_list, n_logical, checkpoint, seed=11):
        router.zero_grad(set_to_none=True)
        torch.manual_seed(seed)
        total = 0.0
        for rows in rows_list:
            set_checkpointing(self.encoder, checkpoint)
            ids, mask = self.data.batch(rows)
            loss = F.binary_cross_entropy_with_logits(router(ids, mask), self.data.targets(rows), reduction="sum")
            loss = loss / (n_logical * 20)
            loss.backward()
            total += float(loss.detach())
        set_checkpointing(self.encoder, False)
        grads = {name: p.grad.detach().clone() for name, p in router.named_parameters() if p.requires_grad}
        return total, grads

    def nonzero_B(self, router):
        with torch.no_grad():
            generator = torch.Generator(device="cpu").manual_seed(5)
            for name, param in lora_parameters(self.encoder):
                if name.endswith("lora_B.weight"):
                    param.copy_(torch.randn(param.shape, generator=generator) * 0.01)

    def test_2_dynamic_checkpointing_gives_the_same_loss_and_gradients(self):
        router = self.router()
        self.nonzero_B(router)
        router.train()  # LoRA dropout and head dropout active: the checkpoint must replay the same masks
        rows = [self.all_rows()[:4]]
        loss_off, grads_off = self.loss_and_grads(router, rows, 4, checkpoint=False)
        loss_on, grads_on = self.loss_and_grads(router, rows, 4, checkpoint=True)
        self.assertEqual(loss_off, loss_on)
        self.assertEqual(set(grads_off), set(grads_on))
        for name in grads_off:
            torch.testing.assert_close(grads_on[name], grads_off[name], rtol=1e-6, atol=1e-9, msg=name)
        self.assertGreater(sum(float(g.abs().sum()) for n, g in grads_on.items() if "lora_A" in n), 0)

    def test_3_accumulated_micro_batches_equal_the_single_batch_gradient(self):
        router = self.router()
        self.nonzero_B(router)
        router.eval()  # no dropout, so one batch and several micro-batches see the same function
        rows = self.all_rows()
        cap = 2 * int(self.lengths.max())
        micro = micro_batches(rows, self.lengths, cap)
        self.assertGreater(len(micro), 1)
        loss_one, grads_one = self.loss_and_grads(router, [rows], len(rows), checkpoint=False)
        loss_acc, grads_acc = self.loss_and_grads(router, micro, len(rows), checkpoint=False)
        self.assertAlmostEqual(loss_one, loss_acc, delta=1e-5 * abs(loss_one))
        flat_one = torch.cat([g.flatten() for g in grads_one.values()])
        flat_acc = torch.cat([grads_acc[n].flatten() for n in grads_one])
        relative = float((flat_one - flat_acc).norm() / flat_one.norm())
        self.assertLess(relative, 1e-4, f"relative gradient difference {relative}")
        for name in grads_one:
            torch.testing.assert_close(grads_acc[name], grads_one[name], rtol=1e-3, atol=1e-6, msg=name)


if __name__ == "__main__":
    unittest.main()
