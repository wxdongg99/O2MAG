"""Test the matched-seed statistics, output checks, loader view, and foreground display."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image

from repro import pair_eval, pair_report
from repro.common import dump, ident, sha
from repro.pair_audit import checked


class PairedScores(unittest.TestCase):
    def test_full_roster_and_multiclass_sensitivity(self):
        from repro.data import pairs
        from repro.pair_gallery import page_template

        data = pairs()
        self.assertEqual((len(data), sum(map(len, data.values()))), (15, 73))
        multi = [p for p in data if len(data[p]) > 1]
        self.assertEqual(set(data) - set(multi), {"toothbrush"})
        rows = [
            dict(product=p, arm=a, seed=s, top1=100.0 if p not in multi else j)
            for p in data
            for a in pair_eval.ARMS
            for j, s in enumerate(pair_eval.SEEDS)
        ]
        score = pair_report.aggregate(rows, "top1", scope=data)
        self.assertAlmostEqual(score["ad"]["mean"], 114 / 15)
        filtered = [r for r in rows if r["product"] in multi]
        self.assertEqual(pair_report.aggregate(filtered, "top1", scope=multi)["ad"]["sd"], 1)
        with self.assertRaises(ValueError):
            pair_report.aggregate(filtered, "top1", scope=data)
        for template in ("pair_gallery.html", "pair_results.html", "pair_overview.html"):
            page = page_template(template)
            self.assertNotIn("/*LABELS*/", page)
            self.assertIn("squeezed_teeth", page)

    def test_one_class_classifier_does_not_require_a_nonempty_off_diagonal(self):
        rows = [
            dict(product="toothbrush", arm=a, seed=s, total=1, correct=1)
            for a in pair_eval.ARMS
            for s in pair_eval.SEEDS
        ]
        perfect = dict(votes=["defective"] * 3)
        samples = [dict(id="toothbrush/test/defective/008.png", ad=perfect, qwen=perfect)]
        cells = pair_report.confusion_rows(samples, rows, ("toothbrush",))
        self.assertEqual((len(cells), sum(r["count"] for r in cells)), (6, 6))

    def test_product_average_is_paired_before_computing_sd(self):
        rows = [
            dict(product=p, seed=s, arm=a, top1=base + j + delta)
            for p, base in (("bottle", 80.0), ("grid", 30.0))
            for a, delta in (("ad", 0.0), ("qwen", 3.0))
            for j, s in enumerate((0, 1, 7))
        ]
        stat = pair_report.aggregate(rows[::-1], "top1")
        self.assertEqual(stat["ad"]["values"], [55, 56, 57])
        self.assertEqual(stat["ad"]["sd"], 1)
        self.assertEqual(stat["delta"], dict(mean=3.0, sd=0.0, values=[3.0, 3.0, 3.0]))
        with self.assertRaises(ValueError):
            pair_report.aggregate(rows[1:], "top1")
        with self.assertRaises(ValueError):
            pair_report.aggregate(rows + [rows[0]], "top1")

    def test_confusion_matrix_separates_seeds_and_ignores_good_samples(self):
        votes = [
            dict(
                id=f"{p}/test/{d}/001.png", ad=dict(votes=[d, d, "one"]), qwen=dict(votes=["two", d, d])
            )
            for p in ("bottle", "grid")
            for d in ("one", "two")
        ]
        votes.append(dict(id="grid/test/good/000.png"))
        rows = [
            dict(product=p, arm=a, seed=seed, total=2, correct=hits)
            for p in ("bottle", "grid")
            for a, c in (("ad", [2, 2, 1]), ("qwen", [1, 2, 2]))
            for seed, hits in zip(pair_eval.SEEDS, c)
        ]
        cells = pair_report.confusion_rows(votes, rows)
        self.assertEqual(len(cells), 48)
        self.assertEqual(sum(item["count"] for item in cells), 24)
        self.assertEqual(sum(item["count"] for item in cells if item["truth"] != item["predicted"]), 4)
        rows[0]["total"] = 3
        with self.assertRaises(ValueError):
            pair_report.confusion_rows(votes, rows)

    def test_seed_set_not_just_seed_count(self):
        with self.assertRaises(ValueError):
            pair_report.comparison({0: 1, 1: 2, 7: 3}, {0: 1, 1: 2, 42: 3})

    def test_overview_has_the_same_verified_scope_as_the_full_viewer(self):
        from repro.data import pairs
        from repro.pair_gallery import write_pages

        with TemporaryDirectory() as path:
            root = Path(path)
            (root / "review").mkdir()
            for scope, n in [(("bottle", "grid"), 4000), (tuple(pairs()), 36500)]:
                with patch("repro.pair_gallery.products", return_value=scope):
                    write_pages(root)
                detail = (root / "review/index.html").read_text()
                overview = (root / "review/overview.html").read_text()
                self.assertIn(str(n), detail)
                self.assertIn('href="overview.html"', detail)
                self.assertNotIn("/*PRODUCTS*/", overview)
                self.assertEqual('"toothbrush": [' in overview, n == 36500)

    def test_anchor_gallery_requires_both_unchanged_branches(self):
        from repro.pair_gallery import replay_metrics

        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            rows = []
            for arm in pair_eval.ARMS:
                src = base / "replay/tile/rough/0000" / (arm + ".png")
                dst = base / "generated/tile/rough/0000" / (arm + ".png")
                for file in (src, dst):
                    file.parent.mkdir(parents=True, exist_ok=True)
                    file.write_bytes(file.as_posix().encode())
                rows.append(
                    dict(
                        product="tile",
                        defect="rough",
                        index=0,
                        method=arm,
                        native_sha=sha(src),
                        pixel_sha=sha(dst),
                        inside=0.2,
                        mae=0.04,
                        p99=1,
                        max_abs=3,
                    )
                )
            report = base / "qa/replay-tile-0000.json"
            dump(report, rows[:1])
            with self.assertRaises(ValueError):
                replay_metrics(base, "tile")
            dump(report, rows)
            self.assertEqual(replay_metrics(base, "tile")["rough"]["ad"]["mae"], 0.04)
            src.write_bytes(b"altered")
            with self.assertRaises(ValueError):
                replay_metrics(base, "tile")

    def test_diagnostic_checker_requires_binding_to_run(self):
        with TemporaryDirectory() as folder:
            base = Path(folder)
            f = base / "quality/bottle/ad/broken_large.json"
            data = dict(
                config=dict(
                    product="bottle",
                    defect="broken_large",
                    arm="ad",
                    inputs="different",
                    vgg_tf32=False,
                    seed=2025,
                )
            )
            dump(f, dict(data, fingerprint=ident(data)))
            with self.assertRaises(ValueError):
                pair_report.quality(base, "bottle", "broken_large", "ad", {}, {})

    def test_rounded_classifier_output_tied_to_reloaded_votes(self):
        with TemporaryDirectory() as folder:
            base = Path(folder)
            job = dict(
                task="classification",
                ids=["grid/test/glue/007.png", "grid/test/thread/009.png"],
                labels=["glue", "thread"],
            )
            (base / "train.log").write_text(
                "".join(f"Epoch: {n} Accuracy: {1.0 if n == 3 else 0.5:.4f}\n" for n in range(30))
            )
            (base / "test.log").write_text("Accuracy: 1.0000\n")
            pred = base / "selected.npz"
            np.savez(pred, truth=[0, 1], logits=np.eye(2))
            s = pair_eval.verify_predictions(base, job)
            self.assertEqual((s["best_epoch"], s["final"]["accuracy"]), (4, 0.5))
            np.savez(pred, truth=[0, 1], logits=np.eye(2)[::-1])
            with self.assertRaises(ValueError):
                pair_eval.verify_predictions(base, job)


class LoaderFiles(unittest.TestCase):
    def test_classifier_count_excludes_normal_detector_cases(self):
        with TemporaryDirectory() as name:
            root = Path(name)
            cls = root / "cls"
            cls.mkdir()
            loc = root / "loc"
            loc.mkdir()
            cls_ids = ["grid/test/bent/004.png", "grid/test/glue/003.png"]
            loc_ids = cls_ids + ["grid/test/good/002.png"]
            np.savez(cls / "selected.npz", truth=[0, 1], logits=np.eye(2))
            gt = np.zeros((3, 4, 4), dtype=np.float32)
            gt[:2, :2, 1] = 1.0
            np.savez(loc / "selected.npz", scores=[1.0, 1.0, 0.0], masks=gt, maps=gt)
            kit = dict(roster={"bent": dict(test=["004.png"]), "glue": dict(test=["003.png"])})
            cs = dict(
                best_epoch=1,
                selected=dict(correct=2, total=2),
                final=dict(accuracy=0.5),
                curve=[dict(accuracy=0.5)] * 30,
            )
            ls = dict(best_epoch=3, selected=dict(ap_p=0.7), final=dict(ap_p=0.5, pro_p=0.6))
            runs = dict(
                classification=(cls, dict(job=dict(labels=["bent", "glue"], ids=cls_ids), results=cs)),
                localization=(loc, dict(job=dict(ids=loc_ids), results=ls)),
            )

            def collect():
                assays = {s: {"ad": dict(votes=[], scores=[], maps=[])} for s in loc_ids}
                return pair_report.diagnostics(root, kit, "grid", "ad", 0, runs, [], assays)

            row = collect()
            self.assertEqual((row["correct"], row["total"], row["top1"]), (2, 2, 100.0))
            cs["selected"]["total"] = 3
            with self.assertRaises(ValueError):
                collect()

    def test_detector_and_classifier_share_one_lossless_image(self):
        with TemporaryDirectory() as folder, patch.object(pair_eval, "COUNT", 1):
            root = Path(folder)
            p, d = "grid", "bent"
            inputs = dict(product=p, roster={d: {}}, real={})
            before = root / "checks/grid-inputs.json"
            dump(before, dict(inputs, fingerprint=ident(inputs)))
            groups = {}
            for a in pair_eval.ARMS:
                image, stamp = pair_eval.outputs(root, p, d, 0, a)
                image.parent.mkdir(parents=True, exist_ok=True)
                Image.new("RGB", (512, 512), "red").save(image)
                binary = root / "binary" / a / p / d / "000.png"
                binary.parent.mkdir(parents=True)
                Image.new("L", (512, 512), 1).save(binary)
                dump(stamp, dict(id=a))
                groups[a] = {
                    d: [
                        dict(
                            id=0,
                            ref="002",
                            image=sha(image),
                            mask=sha(binary),
                            receipt=ident(dict(id=a)),
                        )
                    ]
                }
            done = dict(inputs=sha(before), arms=groups, product=p, count=1, original=pair_eval.COMMIT)
            dump(root / "checks/grid-generated.json", dict(done, fingerprint=ident(done)))
            pair_eval.pack(root, p, root / "kit")
            self.assertEqual(checked(root / "kit/kit.json")["arms"], groups)
            for a in pair_eval.ARMS:
                f, alias, mask = pair_eval.file_in_kit(root / "kit" / a / p, d, groups[a][d][0])
                self.assertTrue(f.samefile(alias))
                for file in (f, alias, mask):
                    with Image.open(file) as im:
                        self.assertEqual(im.format, "PNG")
                self.assertEqual(mask.name, "0.jpg")

    def test_test_view_preserves_full_probability_range(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            photo = "grid/test/good/000.png"
            (root / photo).parent.mkdir(parents=True)
            Image.new("RGB", (256, 256), "orange").save(root / photo)
            gt = np.zeros((256, 256), dtype=np.float32)
            kit = dict(real={photo: sha(root / photo)})
            item = {
                a: dict(maps=[gt + 0.05, gt + 0.1, gt + 0.15], votes=[], scores=[0.05, 0.1, 0.15])
                for a in pair_eval.ARMS
            }
            batch = pair_report.export_test(root, root, kit, {photo: dict(gt=gt, **item)})
            base = root / "review" / batch[0]["folder"]
            self.assertEqual(len(list(base.glob("*.png"))), 10)
            self.assertTrue(
                np.array_equal(cv2.imread(str(base / "ad-avg.png")), cv2.imread(str(base / "ad-1.png")))
            )
            self.assertFalse(batch[0]["ad"]["votes"])


if __name__ == "__main__":
    unittest.main()
