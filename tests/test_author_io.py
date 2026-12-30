"""Only adapt paths and layouts at the boundary of the upstream programs."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from repro import author
from repro.common import dump
from repro.author_probe import variants
from edit_anomaly_moregpu_fewshot import load_mask_binary


class NativeFiles(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.task = dict(product="bottle", defect="broken_large", index=0, id=208, ref="003")
        self.plan = dict(tasks=[self.task], count=1, roster={"bottle": {"broken_large": {}}})
        self.image = author.target(self.root, self.task)
        self.image.parent.mkdir(parents=True)
        Image.new("RGB", (512, 512), (50, 120, 7)).save(self.image)
        self.mask = author.origin(self.root, self.task)
        self.mask.parent.mkdir(parents=True)
        a = np.zeros((256, 256), np.uint8)
        a[35:39, 50:85] = 255
        Image.fromarray(a).save(self.mask, quality=95)

    def test_no_jpeg_recompression_and_one_kid_entry(self):
        with patch.object(author, "verify", return_value=self.plan):
            author.pack(self.root, self.root)
            with self.assertRaises(ValueError):
                author.pack(self.root, self.root)
        folder = self.root / "views/training/bottle/broken_large"
        for name in ("0.jpg", "000_003_triag.png"):
            self.assertTrue((folder / "image" / name).samefile(self.image))
        self.assertEqual(len(list((self.root / "views/kid/bottle/broken_large").iterdir())), 1)
        torch.testing.assert_close(
            load_mask_binary(folder / "mask/0.jpg", "cpu"), load_mask_binary(self.mask, "cpu")
        )
        (folder / "mask/0.jpg").unlink()
        Image.new("L", (512, 512)).save(folder / "mask/0.jpg")
        with self.assertRaises(ValueError):
            author.verify_views(self.root, self.plan)

    def test_success_exit_without_image_or_vector_is_not_enough(self):
        with self.assertRaises(FileNotFoundError):
            author.check_outputs(self.root, [self.task])
        overlay = self.root / "raw_overlay/bottle/broken_large/208.png"
        overlay.parent.mkdir(parents=True)
        Image.new("RGB", (32, 32)).save(overlay)
        path = self.root / "embed_bank/mvtec/bottle/broken_large/003.pt"
        path.parent.mkdir(parents=True)
        torch.save({"embed": torch.zeros((2, 1, 5))}, path)
        with self.assertRaises(ValueError):
            author.check_outputs(self.root, [self.task])
        torch.save({"embed": torch.rand((1, 77, 768))}, path)
        self.assertEqual(len(author.check_outputs(self.root, [self.task])["images"]), 1)

    def test_pair_command_is_the_author_batch_script(self):
        p = self.root / "inputs/bottle+broken_large.txt"
        p.write_text("bottle+broken_large\n")
        (self.root / "embed_bank/mvtec").mkdir(parents=True)
        self.image.unlink()
        with (
            patch.object(author, "plan_for", return_value=self.plan),
            patch.object(author, "check_inputs"),
            patch.object(author, "execute") as call,
            patch.object(author, "check_outputs"),
        ):
            author.generate(self.root, self.root, self.root, self.root, "bottle+broken_large", "cuda:0")
        argv = call.call_args.args
        self.assertEqual(argv[2], "edit_anomaly_moregpu_fewshot.py")
        self.assertIn("--sourece_image_mask", argv)
        self.assertEqual(argv[argv.index("--devices") + 1], "cuda:0,")
        self.assertEqual(argv[argv.index("--pairs-file") + 1], p)

    def test_diagnostics_do_not_change_native_masks(self):
        original = [11, 0, 0, 0, 0]
        other = [8, 0, 0, 0, 0]
        self.assertEqual(
            variants(self.task, dict(native=original, intersect=other)),
            ["native", "intersect", "expanded"],
        )
        self.assertEqual(original, [11, 0, 0, 0, 0])

    def test_input_manifest_cannot_be_edited_silently(self):
        path = self.root / "inputs/plan.json"
        dump(path, dict(source=author.DIGEST, upstream=author.COMMIT))
        path.with_suffix(".sha256").write_text("stale")
        with self.assertRaises(ValueError):
            author.plan_for(self.root)

    def test_test_strips_follow_the_recorded_directory_order(self):
        from repro.author_view import predictions

        data = self.root / "mvtec"
        test = data / "p/test"
        (test / "good").mkdir(parents=True)
        (test / "d").mkdir()
        (test / "good/000.png").touch()
        for i in range(3):
            (test / "d" / f"{i:03d}.png").touch()
        roster = {"d": {"support": ["000.png"], "test": ["001.png", "002.png"]}}
        with patch(
            "repro.author.os.listdir",
            side_effect=[["good", "d"], ["000.png"], ["002.png", "000.png", "001.png"]],
        ):
            names = author.test_order(data, "p", roster)
        self.assertEqual(names, ["p/test/good/000.png", "p/test/d/001.png", "p/test/d/002.png"])
        out = self.root / "evaluation/localization-p"
        dump(out / "evaluation-order.json", names)
        (out / "result").mkdir()
        (out / "result.csv").touch()
        masks = data / "p/ground_truth/d"
        masks.mkdir(parents=True)
        for i in range(3):
            image = np.zeros((256, 512), np.uint8)
            if i:
                image[64 * i : 64 * i + 50, 280:370] = 255
                Image.fromarray(image[:, 256:]).save(masks / f"{i:03d}_mask.png")
            Image.fromarray(image).convert("RGB").save(out / f"result/p_{i}_mask.jpg")
        plan = dict(roster=dict(p=roster))
        accepted = predictions(self.root, data, plan)
        self.assertEqual(accepted["p/d"][0]["name"], "001.png")
        dump(out / "evaluation-order.json", names[::-1])
        with self.assertRaises(ValueError):
            predictions(self.root, data, plan)
