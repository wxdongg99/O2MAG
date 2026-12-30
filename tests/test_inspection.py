"""Ensure the two evaluation datasets are joined by ID even when their orders differ."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from matplotlib import colormaps
import numpy as np
from PIL import Image
import torch

from repro.common import dump
from repro.inspection import export_holdout, export_votes


class Review(unittest.TestCase):
    def test_keyed_predictions_and_fixed_probability_color(self):
        with TemporaryDirectory() as tmp:
            run = Path(tmp)
            ids = ["p/test/a/002.png", "p/test/good/000.png", "p/test/z/003.png"]
            for seed, value in ((1, 0.1), (7, 0.4)):
                folder = run / "evaluation" / "p"
                cls = folder / "classification" / str(seed)
                loc = folder / "localization" / str(seed)
                dump(cls / "done.json", dict(test_ids=[ids[2], ids[0]], labels=["a", "z"]))
                dump(loc / "done.json", dict(test_ids=ids))
                np.savez(cls / "final.npz", logits=np.asarray([[0.0, 1.0], [1.0, 0.0]]))
                np.savez(loc / "final.npz", maps=np.full((3, 8, 8), value))
            holdout = SimpleNamespace(
                images=torch.zeros(3, 3, 8, 8), scorer=SimpleNamespace(binary=np.zeros((3, 8, 8), bool))
            )
            out = export_holdout(run, "p", [1, 7], ids, holdout)
            self.assertEqual(out["good"][0]["pred"], [])
            self.assertEqual(out["a"][0]["pred"], ["a", "a"])
            self.assertEqual(out["z"][0]["pred"], ["z", "z"])
            with Image.open(run / "report" / out["a"][0]["folder"] / "mean.png") as image:
                self.assertEqual(image.getpixel((0, 0)), colormaps["inferno"](0.25, bytes=True)[:3])
            export_votes(run, dict(seeds=[1, 7], products={"p": {"localization": {"examples": out}}}))
            self.assertNotIn("good", (run / "report/votes.csv").read_text())
            with self.assertRaises(ValueError):
                export_holdout(run, "p", [1, 7], ids[::-1], holdout)
