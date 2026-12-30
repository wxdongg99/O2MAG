"""Numerical checks for the released O2MAG equations and conventions.

Also run this suite with the archived ff4d678 tree first on PYTHONPATH.
No model, external image or GPU is used.
"""

from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

from triag import diffuser_utils
from triag.mca_p2p import McaControlReplace
from triag.prompt_optimize import StableDiffusion
from triag.ptp_utils import expand_mask_tensor


class Protocol(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(98)
        self.mr = torch.tensor([[1.0, 0.0], [1.0, 0.0]])
        self.mt = torch.tensor([[0.0, 1.0], [1.0, 0.0]])
        with redirect_stdout(StringIO()):
            self.editor = McaControlReplace(
                [],
                None,
                [0, 1, 2, 3],
                0.1,
                (0.4, 0.8),
                torch.tensor([[1.0, 100.0, 1.0]]),
                start_step=4,
                end_step=50,
                start_layer=9,
                end_layer=16,
                mask_s=self.mr,
                mask_t=self.mt,
            )

    def test_early_then_decoder_grafting(self):
        # Six entries = two CFG halves, each ordered normal, reference, target.
        # Calculate the closed form directly from selected rows, independent of the editor.
        q, k, v = torch.randn(3, 6, 4, 5, dtype=torch.float32)
        scale = 5**-0.5
        sim = (q @ k.transpose(1, 2)) * scale
        standard = sim.softmax(-1) @ v
        fg = self.mr.flatten().bool()
        target = self.mt.flatten().bool()
        for step, layer in [(0, 0), (4, 9), (5, 8), (5, 9), (20, 15), (49, 15)]:
            with self.subTest(step=step, layer=layer):
                self.editor.cur_step = step
                self.editor.cur_att_layer = layer * 2
                actual = self.editor.forward(q, k, v, sim, sim.softmax(-1), False, "up", 1, scale=scale)
                expected = standard.clone()
                if step < 5 or layer >= 9:
                    for base in (0, 3):
                        tq = base + 2
                        inside = q[base + 1] if step < 5 else q[tq]
                        outside = q[base] if step < 5 else q[tq]
                        logits = inside @ k[base + 1, fg].T * scale
                        # log(gamma) is constant over the unmasked binary keys, cancelling in softmax.
                        a = (logits / (1 if step < 5 else 0.7)).softmax(-1) @ v[base + 1, fg]
                        b = (outside @ k[base, ~target].T * scale).softmax(-1) @ v[base, ~target]
                        expected[tq] = torch.where(target[:, None], a, b)
                torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)

    def test_cross_window_twenty_steps_and_only_masked_positive_target(self):
        q = torch.zeros(6, 4, 3)
        k = torch.zeros(6, 3, 3)
        v = torch.eye(3).expand(6, -1, -1)
        edited = []
        for step in range(50):
            self.editor.cur_step = step
            uniform = torch.full((6, 4, 3), 1 / 3)
            y = self.editor.forward(q, k, v, None, uniform.clone(), True, "up", 1)
            if not torch.allclose(y, uniform):
                edited.append(step)
                uniform[-1, self.mt.flatten().bool()] = torch.tensor([1, 100, 1]) / 102.0
            torch.testing.assert_close(y, uniform)
        self.assertEqual(edited, list(range(20, 40)))

    def test_prompt_loss_draws_noise_and_trains_positive_only(self):
        x = torch.rand(1, 3, 512, 512)
        positive = torch.tensor([[[2.0]]], requires_grad=True)
        neg = torch.tensor([[[0.5]]])
        frozen = torch.tensor(1.5)
        z = torch.zeros(1, 4, 64, 64)
        eps = torch.full_like(z, 0.3)
        observed = {}

        def noise(z, epsilon, t):
            observed["t"] = t
            return z + epsilon

        def unet(latents, t, encoder_hidden_states):
            observed["input"] = latents
            observed["text"] = encoder_hidden_states
            return SimpleNamespace(
                sample=frozen * encoder_hidden_states[..., None] * torch.ones_like(latents)
            )

        model = SimpleNamespace(
            device="cpu",
            dtype=torch.float32,
            min_step=1,
            max_step=1000,
            scheduler=SimpleNamespace(add_noise=noise),
            alphas=torch.ones(1000),
            embeddings={"pos": positive, "neg": neg},
            encode_imgs=lambda x: z,
            unet=unet,
        )
        with patch.object(torch, "randn_like", return_value=eps):
            loss = StableDiffusion.train_step(model, x)
        pred = 1.5 * (0.5 + 7.5 * (2.0 - 0.5))
        torch.testing.assert_close(loss, F.mse_loss(torch.full_like(eps, pred), eps))
        loss.backward()
        self.assertTrue(1 <= observed["t"].item() < 1000)
        self.assertTrue(torch.equal(observed["input"], eps.repeat(2, 1, 1, 1)))
        self.assertEqual(observed["text"].flatten().tolist(), [2.0, 0.5])
        self.assertAlmostEqual(float(positive.grad), 2 * (pred - 0.3) * 7.5 * 1.5, places=3)
        self.assertIsNone(neg.grad)

    def test_two_trajectories_cfg_and_local_blend(self):
        calls = []

        class Stub:
            in_channels = 1

            def __call__(self, x, t, encoder_hidden_states):
                calls.append((x.clone(), encoder_hidden_states.clone()))
                return SimpleNamespace(
                    sample=torch.cat([torch.ones_like(x[:3]), 3 * torch.ones_like(x[:3])])
                )

        def encode(texts, **kw):
            return SimpleNamespace(
                input_ids=torch.tensor([{"def": 2, "normal": 1, "neg": -1}[v] for v in texts])[:, None]
            )

        pipe = SimpleNamespace(
            device="cpu",
            unet=Stub(),
            tokenizer=encode,
            text_encoder=lambda x: (x.float()[:, :, None],),
            scheduler=SimpleNamespace(set_timesteps=lambda n: None, timesteps=[900, 800]),
            step=lambda pred, t, x: (x + pred, None),
            latent_pair_mask=lambda *a, **kw: self.mt,
            latent2image=lambda x, **kw: x,
        )

        def path(a):
            return [torch.full((1, 1, 2, 2), float(a + i)) for i in range(3)]

        ref, normal = path(100), path(10)
        with redirect_stdout(StringIO()), patch.object(diffuser_utils, "tqdm", lambda x, **kw: x):
            out = diffuser_utils.McaPipeline_Replace.__call__(
                pipe,
                ["def", "normal", "def"],
                height=16,
                width=16,
                latents=normal[-1].expand(3, -1, -1, -1),
                num_inference_steps=2,
                guidance_scale=7.5,
                neg_prompt="neg",
                ref_intermediate_latents=[ref, normal],
                opt_embeddings=torch.tensor([[[8.0]]]),
                lbl=diffuser_utils.LocalBlend(self.mt),
            )
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0][0][:, 0, 0, 0].tolist(), [12.0, 102.0, 12.0] * 2)
        self.assertEqual(calls[0][1].flatten().tolist(), [-1.0, -1.0, -1.0, 2.0, 1.0, 8.0])
        self.assertEqual(calls[1][0][0, 0, 0, 0].item(), 11.0)
        torch.testing.assert_close(calls[1][0][2, 0], 12 + 16 * self.mt)
        torch.testing.assert_close(out[2, 0], 11 + 33 * self.mt)

    def test_notebook_target_dilation(self):
        mask = torch.zeros(23, 23)
        mask[11, 11] = 1
        expanded = expand_mask_tensor(mask, radius=3, iters=1)
        self.assertEqual(int(expanded.sum()), 49)
        self.assertEqual(int(mask.sum()), 1)
