"""CPU-only checks. No external weights, photos, download or accelerator required."""

import contextlib
import copy
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from repro import ago, checks, data, generate
from repro.common import atomic, dump, lease, sha
from triag.mca_p2p import McaControlReplace


class SplitAndFiles(unittest.TestCase):
    def test_floor_membership(self):
        pool, holdout = data.partition([Path(f"{i:03d}.png") for i in reversed(range(11))])
        self.assertEqual(len(pool), 3)
        self.assertEqual(holdout[0].name, "003.png")
        self.assertFalse(set(pool) & set(holdout))
        with self.assertRaises(ValueError):
            data.partition(pool + pool)

    def test_plan_fails_closed(self):
        plan = dict(
            count=1,
            roster={"p": {"d": {"support": ["000.png"], "test": ["001.png"]}}},
            tasks=[
                dict(
                    product="p",
                    defect="d",
                    index=0,
                    key="p/d/000",
                    ref="000",
                    normal_sha="N",
                    bank_id=22,
                )
            ],
        )
        checks.check_tasks(plan)
        for patch_row in (dict(key="p/d/001"), dict(ref="001")):
            changed = copy.deepcopy(plan)
            changed["tasks"][0].update(patch_row)
            with self.assertRaises(ValueError):
                checks.check_tasks(changed)
        plan["tasks"] *= 2
        with self.assertRaises(ValueError):
            checks.check_tasks(plan)

    def test_mask_intersection_and_filter(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for d in ["a", "b"]:
                (root / d).mkdir()
                for i in range(4):
                    mask = np.zeros([256, 256], np.uint8)
                    if i != 0 and (i != 1 or d == "b"):
                        mask[50:100, 40:100] = 255
                    Image.fromarray(mask).save(root / d / f"{i}.jpg")
            self.assertEqual(data.choose_ids(root, ["a", "b"], 2), [2, 3])
            with self.assertRaises(ValueError):
                data.choose_ids(root, ["a", "b"], 3)

    def test_atomic_write_and_lock(self):
        with TemporaryDirectory() as tmp:
            dest = Path(tmp) / "a.png"
            with lease(dest.with_suffix(".lock")) as first, lease(dest.with_suffix(".lock")) as other:
                self.assertTrue(first and not other)
            with self.assertRaises(RuntimeError), atomic(dest) as write:
                write.write_bytes(b"not a PNG")
                raise RuntimeError
            self.assertFalse(dest.exists())

    def test_changed_text_or_image_invalidates_cache(self):
        with TemporaryDirectory() as tmp:
            run = Path(tmp)
            f = ago.bank_path(run, "p", "d", "000")
            f.parent.mkdir(parents=True)
            f.write_bytes(b"embedding")
            cfg = {"instruction": "foo", "steps": 2}
            dump(f.with_suffix(".json"), dict(config=cfg, loss=[1.0, 0.4], sha=sha(f)))
            self.assertTrue(ago.cached(f, cfg))
            with self.assertRaises(ValueError):
                ago.cached(f, dict(cfg, instruction="bar"))
            im, mask, receipt = generate.artifacts(
                run, dict(product="p", defect="d", index=0, ref="000", key="p/d/000")
            )
            for path in [im, mask]:
                path.parent.mkdir(parents=True)
                path.write_bytes(b"sample")
            dump(receipt, dict(spec=cfg, image=sha(im), mask=sha(mask)))
            self.assertTrue(generate.verified(im, mask, receipt, cfg))
            im.write_bytes(b"corrupt")
            with self.assertRaises(ValueError):
                generate.verified(im, mask, receipt, cfg)


class Attention(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(88)
        self.mask = torch.zeros(32, 32)
        self.mask[:16] = 1.0
        with contextlib.redirect_stdout(StringIO()):
            self.editor = McaControlReplace(
                [],
                None,
                [0, 1, 2, 3],
                0.1,
                (0.4, 0.8),
                torch.tensor([[1.0, 100.0, 1.0]]),
                start_layer=9,
                mask_s=self.mask.T,
                mask_t=self.mask,
            )

    def test_compound_dae_words(self):
        class Tokenizer:
            def encode(self, text):
                self.words = ["start", *text.split(), "end"]
                return list(range(len(self.words)))

            def decode(self, token):
                return self.words[token[0]]

        text = ago.prompts("bottle", "broken_large")[2]
        t = Tokenizer()
        self.assertEqual((generate.equalizer(text, "broken_large", t) > 1).sum(), 2)
        self.assertFalse((generate.equalizer(text, "broken_large", t, literal=True) > 1).any())

    def test_deferred_self_attention(self):
        # Early replacement, ordinary pre-decoder, gated decoder and final block.
        q, k, v = torch.randn(3, 12, 16, 8)
        sim = q @ k.transpose(1, 2) * 0.33
        for step, block in ((0, 1), (4, 9), (5, 3), (5, 9), (32, 15), (49, 15)):
            with self.subTest(step=step, block=block):
                self.editor.cur_step = step
                self.editor.cur_att_layer = 2 * block

                def apply(logits, prob):
                    return self.editor.forward(q, k, v, logits, prob, False, "up", 2, scale=0.33)

                full = apply(sim, sim.softmax(-1))
                self.assertEqual(tuple(full.shape), (6, 16, 16))
                self.assertTrue(torch.isfinite(full).all())
                torch.testing.assert_close(apply(None, None), full, rtol=0, atol=0)

    def test_dae_is_spatial_timed_and_target_only(self):
        q = torch.zeros(12, 16, 3)
        k = torch.zeros(12, 3, 3)
        v = torch.eye(3).expand(12, -1, -1)
        base = torch.full((12, 16, 3), 1 / 3)
        for step in (19, 20, 39, 40):
            self.editor.cur_step = step
            output = self.editor.forward(q, k, v, None, base.clone(), True, "up", 2, scale=1.0)
            expected = torch.full_like(output, 1 / 3)
            if 20 <= step < 40:
                expected[-1, :8] = torch.tensor([1.0, 100.0, 1.0] * 2) / 102.0
            torch.testing.assert_close(output, expected)

    def test_editor_hook_is_removed_on_failure(self):
        module = type("Attention", (torch.nn.Module,), {})()
        pipe = SimpleNamespace(unet=torch.nn.Sequential(module))

        def install(*args, **kwargs):
            module.forward = lambda x: x

        with patch.object(generate, "regiter_attention_editor_diffusers", side_effect=install):
            with self.assertRaises(ValueError), generate.editor_scope(pipe, self.editor):
                self.fail("Should reject an invalid attention count")
        self.assertNotIn("forward", module.__dict__)


if __name__ == "__main__":
    unittest.main()
