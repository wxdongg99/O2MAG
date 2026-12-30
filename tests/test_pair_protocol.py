"""CPU-only checks for the 500-per-label mask substitution protocol."""

import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from repro.author import COMMIT
from repro.common import dump, ident, sha
from repro import pair_audit as audit
from repro import pair_eval as evaluate
from repro import pair_inputs as inputs
from repro import pair_render as render
from repro.pair_quality import exhaustive_kid
from repro.pair_masks import crop
from repro.pair_gallery import projection
from edit_anomaly_moregpu_fewshot import load_mask_binary
from triag.diffuser_utils import LocalBlend


def sample(pos):
    mask = np.zeros((256, 256), np.uint8)
    mask[pos] = 255
    buf = io.BytesIO()
    Image.fromarray(mask).save(buf, format="PNG")
    return buf.getvalue()


class PairedMasks(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.root = Path(tmp.name)
        self.addCleanup(tmp.cleanup)

    def test_latent_grid_matches_pinned_local_blend(self):
        for i in range(8):
            mask = self.root / "m.png"
            mask.write_bytes(sample((i, i)))
            source = load_mask_binary(str(mask), "cpu")
            latent = torch.ones(1, 4, 64, 64)
            projection = LocalBlend(source)(latent, torch.zeros_like(latent))
            normal = inputs.decode(mask.read_bytes())
            self.assertEqual(inputs.classify_mask(normal), "pass" if projection.sum() > 0 else "latent")
            np.testing.assert_array_equal(projection[0, 0].numpy(), normal[::4, ::4])

    def test_viewer_shows_the_real_grid_instead_of_a_dilated_mask(self):
        m = np.zeros((256, 256), dtype=bool)
        m[0, 0] = m[3, 3] = m[7, 7] = True
        grid, fraction = projection(m)
        self.assertEqual(grid.shape, (64, 64))
        self.assertEqual(int(grid.sum()), 1)
        self.assertTrue(grid[0, 0])
        self.assertEqual(fraction, 2 / 3)
        self.assertEqual(int(m.sum()), 3)

    def test_no_geometry_change_even_for_one_pixel(self):
        first = sample((4, 8))
        replacement = sample((8, 12))
        lost = sample((3, 7))
        candidates = [
            (0, lost, {}),
            (1, first, {}),
            (2, first, {}),
            (None, replacement, {"source": "refill"}),
        ]
        selected, rejected = inputs.choose(iter(candidates), 2, set())
        self.assertEqual(rejected, dict(latent=1, duplicate=1))
        self.assertEqual(selected[1][0], first)
        self.assertEqual(selected[0][0], replacement)
        self.assertTrue(selected[0][1]["refill"])
        self.assertEqual(selected[0][1]["area64"], 1)
        self.assertEqual(selected[0][1]["source"], "refill")
        with self.assertRaisesRegex(ValueError, "Only 1/2"):
            inputs.choose(iter(candidates[:3]), 2, set())

    def test_mask_generation_seed_and_editing_seed_have_different_roles(self):
        mask = dict(source="anomalydiffusion-refill", seed=11401)
        target = dict(inputs.plan_fields(mask), seed=inputs.seed_for("grid", "metal_contamination", 13))
        self.assertEqual(target["mask_seed"], 11401)
        self.assertEqual(mask["seed"], 11401)
        self.assertNotEqual(target["seed"], 11401)

    def test_different_full_resolution_shapes_can_collide_in_latent_space(self):
        x = sample((4, 8))
        y = sample((slice(4, 6), slice(8, 10)))
        selected, rejected = inputs.choose([(0, x, {}), (1, y, {})], 2, set())
        self.assertFalse(rejected)
        self.assertNotEqual(selected[0][1]["pixels"], selected[1][1]["pixels"])
        np.testing.assert_array_equal(inputs.decode(x)[::4, ::4], inputs.decode(y)[::4, ::4])

    def test_crop_is_isotropic_and_keeps_hairline(self):
        a = inputs.decode(sample((15, slice(7, 235))))
        self.assertEqual(crop(a).sum(), 256)
        self.assertTrue(crop(a).any(0).all())

    def test_one_ago_key_can_match_both_arms_but_never_the_holdout(self):
        p, d = "grid", "bent"
        folder = self.root / "plans" / p / d

        def put(a, **updates):
            rows = []
            for i in range(2):
                t = dict(
                    id=i, area64=1, base=str(i), pixels=str(i), seed=inputs.seed_for(p, d, i), ref="000"
                )
                if i == 0:
                    t.update(updates)
                rows.append(t)
            doc = dict(
                product=p, defect=d, method=a, rows=rows, support=["000.png"], holdout=["001.png"]
            )
            dump(folder / (a + ".json"), dict(doc, fingerprint=ident(doc)))

        with patch.object(render, "COUNT", 2):
            for a in inputs.ARMS:
                put(a)
            self.assertEqual(set(render.lock_inputs(self.root, p, d)), set(inputs.ARMS))
            for changes in (
                dict(ref="001"),
                dict(base="other"),
                dict(seed=42),
                dict(pixels="1"),
                dict(area64=0),
            ):
                put("qwen", **changes)
                with self.assertRaises(ValueError):
                    render.lock_inputs(self.root, p, d)

    def test_receipt_does_not_justify_changed_images_or_incomplete_attention(self):
        args = self.root, "grid", "broken", 7, "qwen"
        image, receipt = render.outputs(*args)
        image.parent.mkdir(parents=True)
        image.write_bytes(b"expected PNG bytes")
        t = dict(area64=3)
        valid = dict(
            key=list(args[1:]),
            input=ident(t),
            image=sha(image),
            original=COMMIT,
            steps=50,
            attention_steps=50,
            attention_layers=32,
            literal=True,
            ago=True,
            guidance=7.5,
            area64=3,
            vector="A",
        )
        self.assertFalse(render.valid_draw(*args, t))
        for key, bad in (
            ("image", "different"),
            ("input", "different"),
            ("vector", "B"),
            ("attention_steps", 49),
            ("literal", False),
            ("ago", False),
            ("area64", 4),
            ("guidance", 5),
        ):
            with self.subTest(key=key):
                dump(receipt, dict(valid, **{key: bad}))
                with self.assertRaises(ValueError):
                    render.valid_draw(*args, t, "A")
        dump(receipt, valid)
        self.assertTrue(render.valid_draw(*args, t, "A"))
        image.write_bytes(b"edited")
        with self.assertRaises(ValueError):
            render.valid_draw(*args, t, "A")

    def test_manifest_cannot_be_resealed(self):
        path = self.root / "inventory.json"
        audit.once(path, dict(x=2, fingerprint=ident(dict(x=2))))
        self.assertEqual(audit.checked(path), {"x": 2})
        with self.assertRaises(ValueError):
            audit.once(path, dict(x=3))
        dump(path, dict(x=3, fingerprint=ident(dict(x=2))))
        with self.assertRaises(ValueError):
            audit.checked(path)


class NativeSelection(unittest.TestCase):
    def test_rounded_training_accuracies_recover_correct_counts_and_first_best(self):
        log = "\n".join(
            f"Epoch: {i} Accuracy: {n / 43:.4f}" for i, n in enumerate([22, 23, 23] + [20] * 27)
        )
        rows, i = evaluate.history("classification", log, 43)
        self.assertEqual(i, 1)
        self.assertEqual(rows[i], dict(accuracy=23 / 43, total=43, correct=23))
        self.assertEqual(rows[-1]["correct"], 20)
        with self.assertRaises(ValueError):
            evaluate.history("classification", log.replace("Epoch: 3 ", "Epoch: 2 "), 43)

    def test_detector_uses_four_part_sum_and_not_ap_image(self):
        log = "\n".join(
            f"Epoch: {i}\nAUC Image: 0.8\nAP Image: {0.3 if i == 131 else 1.0000000000000002}\n"
            f"AUC Pixel: 0.9\nAP Pixel: {0.85 if i == 131 else 0.78}\nPRO Pixel:0.81"
            for i in range(200)
        )
        rows, i = evaluate.history("localization", log, 63)
        self.assertEqual(i, 131)
        self.assertEqual(rows[-1]["ap_p"], 0.78)
        with self.assertRaises(ValueError):
            evaluate.history("localization", log.replace("PRO Pixel:0.81", "PRO Pixel:nan", 1), 63)

    def test_heldout_membership(self):
        kit = dict(
            product="grid",
            roster={"bent": {"support": ["000.png"], "test": ["001.png"]}},
            real={"grid/test/good/000.png": "x", "grid/train/good/001.png": "y"},
        )
        self.assertEqual(evaluate.expected_ids(kit, "classification"), ["grid/test/bent/001.png"])
        self.assertEqual(
            evaluate.expected_ids(kit, "localization"),
            ["grid/test/bent/001.png", "grid/test/good/000.png"],
        )

    def test_full_kid_is_average_over_equal_subsets(self):
        from itertools import combinations

        x = np.array([[1, 2], [0, 3], [3, 4]], float)
        y = np.array([[0, 1], [3, 3], [4, 0], [0, 2]], float)

        def k(a, b):
            return (1 + np.dot(a, b) / 2) ** 3

        values = [
            k(a, b) + k(c, d) - (k(a, c) + k(a, d) + k(b, c) + k(b, d)) / 2
            for a, b in combinations(x, 2)
            for c, d in combinations(y, 2)
        ]
        self.assertAlmostEqual(exhaustive_kid(x, y), np.mean(values) * 1000)


if __name__ == "__main__":
    unittest.main()
