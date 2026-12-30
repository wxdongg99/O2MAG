import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
from PIL import Image

from repro import diagnostics, metrics, report
from repro.common import dump


class ReportTests(unittest.TestCase):
    def test_mask_diagnostic_separates_reference_and_test(self):
        with TemporaryDirectory() as tmp:
            args = SimpleNamespace(mvtec=Path(tmp) / "data", run=Path(tmp))
            dest = args.mvtec / "p/ground_truth/d"
            dest.mkdir(parents=True)
            source = np.zeros((256, 256), np.uint8)
            source[:4] = 255
            target = source[::-1]
            for a, where in [
                (source, dest / "000_mask.png"),
                (target, dest / "001_mask.png"),
                (target, args.run / "t.png"),
            ]:
                Image.fromarray(a).save(where)
            t = dict(product="p", defect="d", ref="000", target="t.png", ssim=0.9, ceil_would_leak=True)
            plan = dict(tasks=[t], roster={"p": {"d": dict(support=["000.png"], test=["001.png"])}})
            row = diagnostics.mask_stats(args, plan, "p", "d")
            self.assertEqual(row["identical_holdout_masks"], 1)
            self.assertEqual(row["reference_iou"], 0.0)
            self.assertEqual(row["uses"], 1)

    def test_background_control_uses_only_normal_rgb(self):
        from repro.background import normal_inputs

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            normal = root / "normal"
            normal.mkdir()
            a = np.zeros((32, 32, 3), dtype=np.uint8)
            a[:, :, 0] = 255
            Image.fromarray(a).save(normal / "red.png")
            task = dict(normal="normal/red.png")
            outputs = normal_inputs(root, [task, task], root / "control")
            self.assertEqual(outputs[0], outputs[1])
            with Image.open(outputs[0]) as image:
                self.assertEqual(image.size, (512, 512))
                self.assertEqual(image.getpixel((10, 10)), (255, 0, 0))
            self.assertFalse((root / "generated").exists())

    def test_wrong_class_order_cannot_be_replayed(self):
        import torch

        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            torch.save(dict(epoch=30, task="classification", labels=["b", "a"]), folder / "final.pt")
            meta = dict(labels=["a", "b"], spec=dict(epochs=30))
            with self.assertRaisesRegex(ValueError, "Checkpoint"):
                diagnostics.classification_fit(folder, meta, None, None)

    def test_viewport_follows_largest_component(self):
        from repro.gallery import viewport

        mask = np.zeros((64, 64), bool)
        mask[0, 1] = True
        mask[50:62, 50:63] = True
        x, y, width = viewport(mask)
        self.assertGreater(x, 0.6)
        self.assertGreater(y, 0.6)
        self.assertLessEqual(x + width, 1)
        self.assertLessEqual(y + width, 1)
        self.assertGreaterEqual(x + width, 63 / 64)
        self.assertEqual(viewport(np.ones_like(mask)), [0, 0, 1])

    def test_sample_sd_and_single_seed(self):
        traces = [dict(final=dict(x=v)) for v in (0.7, 0.8, 0.9)]
        s = report.aggregate(traces, ["x"], "final")
        self.assertEqual(report.fmt(s["x"]), "80.00 ± 10.00")
        single = report.aggregate(traces[:1], ["x"], "final")
        self.assertIsNone(single["x"]["sd"])

    def test_reject_relabelled_predictions_and_wrong_peak(self):
        y = np.array([0, 1])
        good = np.eye(2)
        bad = 1.0 - good
        first = dict(epoch=1, scores=metrics.classify(y, good))
        last = dict(epoch=2, scores=metrics.classify(y, bad))
        run = dict(history=[first, last], test_selected=first, final=last)
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for name, logits in (("peak", good), ("final", bad)):
                np.savez(folder / (name + ".npz"), labels=y, logits=logits)
            report.replay(folder, run, SimpleNamespace(labels=y))
            with self.assertRaises(ValueError):
                report.replay(folder, run, SimpleNamespace(labels=1 - y))
            with self.assertRaises(ValueError):
                report.replay(folder, dict(run, test_selected=last), SimpleNamespace(labels=y))

    def test_unmatched_control_inputs(self):
        from repro.generate import artifacts

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            row = dict(index=0, key="p/d/000", product="p", defect="d", ref="000", target="t.jpg")
            Image.new("L", (256, 256), 255).save(root / row["target"])
            for i, where in enumerate((root, root / "controls/literal")):
                image, _, receipt = artifacts(where, row)
                image.parent.mkdir(parents=True)
                Image.new("RGB", (512, 512)).save(image)
                dump(receipt, dict(inputs=dict(base=i)))
            with self.assertRaises(ValueError):
                list(diagnostics.control_rows(root, dict(tasks=[row])))
