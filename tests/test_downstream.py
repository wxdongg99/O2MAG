import contextlib
from io import StringIO
from pathlib import Path
import random
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
from PIL import Image

from repro import downstream, metrics, quality
from repro.common import dump, sha
from repro.generate import artifacts


class ScoreTests(unittest.TestCase):
    def test_exact_tied_predictions_and_soft_boundaries(self):
        labels = np.array([1, 1, 0])
        masks = np.zeros((3, 16, 16), np.float32)
        masks[0, 2:5, 3:6] = 1
        masks[0, 3:4, 10:13] = 1
        masks[1, 3:6, 5:9] = 1
        masks[1, 3:6, 4] = 0.9
        rng = np.random.default_rng(44)
        pred = rng.integers(0, 11, size=masks.shape).astype(np.float32) / 10.0
        scorer = metrics.Localization(labels, masks)
        scored = scorer.score(np.array([0.8, 0.6, 0.6]), pred)
        scorer.crosscheck(pred, scored)
        # Brute force the release's strict threshold and epsilon conventions.
        values = []
        g = masks.astype(np.uint8).astype(bool)
        for t in np.arange(0.0, 1.001, 0.01):
            guess = pred.astype(float) > t
            hits = (g & guess).sum()
            p = hits / (guess.sum() + 1e-8)
            r = hits / (g.sum() + 1e-8)
            values.append(2 * p * r / (p + r + 1e-8))
        self.assertAlmostEqual(scored["f1_p"], max(values), places=12)
        self.assertAlmostEqual(scored["auroc_i"], 0.75)

    def test_selection_and_macro(self):
        scores = metrics.classify(np.array([0, 0, 1]), np.array([[2, 1], [1, 0], [2, 1]]))
        self.assertEqual(scores["confusion"], [[2, 0], [1, 0]])
        self.assertEqual(scores["macro_recall"], 0.5)
        self.assertEqual(metrics.selection(scores), 2 / 3)
        self.assertEqual(metrics.selection(dict(auroc_i=1, ap_i=0, ap_p=2, pro_p=3, auroc_p=4)), 10.0)

    def test_cluster_balancing(self):
        pts = np.array([0.0, 6.0, 1.0, 2.0, 5.0])
        result = quality.cluster_scores(abs(pts[:, None] - pts[None, :]), 2)
        self.assertEqual(result["clusters"], [2, 1])
        self.assertEqual(result["within_pairs"], 1)
        self.assertEqual(result["ic_lpips"], 1.0)
        self.assertIsNone(quality.cluster_scores(np.eye(2), 1)["ic_lpips"])

    def test_checkpoint_integrity(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            spec = {"epochs": 1}
            files = {}
            for name in ("final.pt", "peak.npz", "final.npz"):
                (out / name).write_bytes(b"payload")
                files[name] = sha(out / name)
            dump(out / "done.json", dict(spec=spec, files=files, history=[{}]))
            downstream.validated(out, spec)
            (out / "final.npz").write_bytes(b"altered")
            with self.assertRaises(ValueError):
                downstream.validated(out, spec)


class DatasetTests(unittest.TestCase):
    def test_alignment_after_random_joint_augmentation(self):
        orig = np.zeros((128, 128), np.uint8)
        orig[21:64, 62:110] = 255
        mask = Image.fromarray(orig)
        rgb = mask.resize((256, 256), Image.Resampling.NEAREST).convert("RGB")
        transform = downstream.Aligned(downstream.source.RandomAugmentation(1.0))
        random.seed(44)
        for _ in range(10):
            im, target = transform(rgb, mask)
            self.assertTrue(np.array_equal(np.asarray(im)[:, :, 0], np.asarray(target)))
            self.assertTrue(np.asarray(target).any())

    def test_png_training_and_strict_real_test_split(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = SimpleNamespace(mvtec=root / "data", run=root / "pilot")
            plan = dict(roster={"p": {}}, real={}, tasks=[])

            def sample(path, size=(32, 32), kind="RGB"):
                path.parent.mkdir(parents=True, exist_ok=True)
                Image.new(kind, size, 255).save(path)

            for d in ("z", "a"):
                plan["roster"]["p"][d] = dict(support=["000.png"], test=["001.png", "002.png"])
                for i in range(3):
                    sample(args.mvtec / "p" / "test" / d / f"{i:03d}.png")
                    sample(args.mvtec / "p" / "ground_truth" / d / f"{i:03d}_mask.png", kind="L")
                row = dict(product="p", defect=d, index=0, key=f"p/{d}/000", ref="000")
                plan["tasks"].append(row)
                im, mask, _ = artifacts(args.run, row)
                sample(im)
                sample(mask, (16, 16), "L")
            sample(args.mvtec / "p/train/good/000.png")
            sample(args.mvtec / "p/test/good/000.png")
            plan["real"]["p/test/good/000.png"] = "fixture"
            with contextlib.redirect_stdout(StringIO()):
                train, test, keys = downstream.datasets(args, "p", "classification", plan)
                loc, other, ids = downstream.datasets(args, "p", "localization", plan)
            self.assertEqual((len(train), len(test), len(loc), len(other)), (10, 4, 500, 5))
            self.assertEqual([int(train[i][1]) for i in range(4)], [0, 1, 0, 1])
            self.assertEqual(test.anomaly_names, ["a", "z"])
            self.assertEqual(set(ids) - set(keys), {"p/test/good/000.png"})
            self.assertFalse(any(k.endswith("000.png") for k in keys))
            self.assertEqual(len(loc.extra_img_paths[0]), 1)
            self.assertTrue(all(loc[i]["mask"].shape == (1, 256, 256) for i in range(30)))


if __name__ == "__main__":
    unittest.main()
