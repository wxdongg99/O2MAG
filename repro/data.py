"""Build a disjoint support/holdout and a deterministic small subset of original generation tasks."""

import hashlib
import math
import random
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from repro.common import ROOT, dump, require, sha, unit_key


def pairs():
    groups = {}
    for line in (ROOT / "anomaly_name/name-mvtec.txt").read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        product, defect = line.strip().split("+")
        groups.setdefault(product, []).append(defect)
    return groups


def partition(files):
    """The released train/test loaders both use floor(N/3)."""
    ordered = sorted(files, key=lambda f: int(f.stem))
    k = len(ordered) // 3
    require(
        k > 0 and len({int(f.stem) for f in ordered}) == len(ordered),
        "Need unique numeric photos and N >= 3",
    )
    return ordered[:k], ordered[k:]


def split(mvtec, products):
    by_product = {}
    groups = pairs()
    for p in products:
        require(p in groups, f"Unsupported product {p}")
        root = mvtec / p
        require(set(groups[p]) == {d.name for d in (root / "ground_truth").iterdir() if d.is_dir()}, p)
        defects = {}
        for label in groups[p]:
            support, test = partition((root / "test" / label).glob("*.png"))
            masks = root / "ground_truth" / label
            require(
                [x.stem for x in support + test] == [f"{i:03d}" for i in range(len(support + test))],
                f"Source indices must be contiguous: {p}/{label}",
            )
            require(
                {x.name for x in masks.glob("*.png")} == {x.stem + "_mask.png" for x in support + test},
                f"Unmatched ground truth: {p}/{label}",
            )
            ceil = math.ceil((len(support) + len(test)) / 3)
            defects[label] = dict(
                support=[f.name for f in support],
                test=[f.name for f in test],
                extra_ceil=[f.name for f in test[: ceil - len(support)]],
            )
        by_product[p] = defects
    return by_product


def audit(mvtec):
    p = split(mvtec, pairs())
    all_groups = [g for rows in p.values() for g in rows.values()]
    return dict(
        products=len(p),
        groups=len(all_groups),
        support=sum(len(g["support"]) for g in all_groups),
        test=sum(len(g["test"]) for g in all_groups),
        at_risk=sum(len(g["extra_ceil"]) for g in all_groups),
        detail=p,
    )


def image_id(path):
    with Image.open(path) as im:
        rgb = im.convert("RGB")
        return hashlib.sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest()


def sources(root, roster):
    hashes = {}
    support = set()
    good_train = set()
    testing = set()
    for p, labels in roster.items():
        for d, part in labels.items():
            for mode, block in (("support", support), ("test", testing)):
                for name in part[mode]:
                    f = root / p / "test" / d / name
                    g = root / p / "ground_truth" / d / (f.stem + "_mask.png")
                    for item in (f, g):
                        hashes[item.relative_to(root).as_posix()] = sha(item)
                    block.add(image_id(f))
        for branch, block in (("train", good_train), ("test", testing)):
            for f in sorted((root / p / branch / "good").glob("*.png")):
                hashes[f.relative_to(root).as_posix()] = sha(f)
                block.add(image_id(f))
    require(
        not support.intersection(testing) and not good_train.intersection(testing),
        "Identical train/test pixels",
    )
    return hashes, testing


def verify_real(mvtec, plan):
    expected = plan["real"]
    for rel, value in expected.items():
        require(sha(mvtec / rel) == value, f"Changed MVTec file {rel}")
    require(split(mvtec, plan["roster"]) == plan["roster"], "Support/test roster changed")
    found = {
        p.relative_to(mvtec).as_posix() for k in plan["roster"] for p in (mvtec / k).glob("*/*/*.png")
    }
    require(set(expected) == found, "Unexpected MVTec membership")


def mask_ok(path):
    if not path.is_file():
        return False
    with Image.open(path) as im:
        for side in (256, 512):
            a = np.array(im.convert("L").resize((side, side), Image.Resampling.NEAREST)) > 127
            if not a.any() or a.all():
                return False
    return True


def choose_ids(mask_root, labels, count):
    ids = sorted(
        set.intersection(
            *[
                {
                    int(f.stem)
                    for f in (mask_root / d).glob("*.jpg")
                    if f.stem.isdecimal() and int(f.stem) < 500
                }
                for d in labels
            ]
        )
    )
    ids = [i for i in ids if all(mask_ok(mask_root / d / f"{i}.jpg") for d in labels)]
    require(1 <= count <= len(ids), f"Need {count} valid common masks in {mask_root}, found {len(ids)}")
    return [ids[j] for j in np.linspace(0, len(ids) - 1, count, dtype=int)]


def backgrounds(mvtec, p, ids, out, seed):
    import img_augment as aug

    random.seed(seed)
    np.random.seed(seed)
    pool = aug.list_images(mvtec / p / "train" / "good")
    require(pool, "No training backgrounds")
    rows = {}
    for i in range(max(ids) + 1):
        original = i < len(pool)
        if original and i not in ids:
            continue
        path = pool[i] if original else random.choice(pool)
        image = aug.imread_color(path)
        require(image is not None, path)
        if not original:
            image = aug.augment_by_policy(image, aug.get_policy(p))
        if i in ids:
            dest = out / "normal" / p
            dest.mkdir(exist_ok=True, parents=True)
            aug.imwrite_png(dest, i, image)
            rows[i] = dict(name=path.name, augmented=not original)
    return rows


def prepare(mvtec, mask_root, run, products, count, seed):
    import cv2
    from triag.mask_select import best_mvtec_mask_for_gen

    cv2.setNumThreads(1)
    require(not run.exists(), f"Refusing to overwrite {run}")
    require(len(products) == len(set(products)) > 0, "Missing or duplicate products")
    roster = split(mvtec, products)
    real, testing = sources(mvtec, roster)
    run.parent.mkdir(parents=True, exist_ok=True)
    tasks = []
    with TemporaryDirectory(dir=run.parent, prefix=".prepare-") as temp:
        tmp = Path(temp)
        stage = tmp / "run"
        for p, labels in roster.items():
            ids = choose_ids(mask_root / p, labels, count)
            blanks = backgrounds(mvtec, p, ids, stage, seed)
            for i in ids:
                require(
                    image_id(stage / "normal" / p / f"{i:03d}.png") not in testing, "Background in test"
                )
            for label, part in labels.items():
                mask_dir = mvtec / p / "ground_truth" / label
                allowed = tmp / "support" / p / label
                allowed.mkdir(parents=True)
                for f in part["support"]:
                    gt = mask_dir / (Path(f).stem + "_mask.png")
                    (allowed / gt.name).symlink_to(gt.resolve())
                print("pair", p, label, len(ids), flush=True)
                for out_id, i in enumerate(ids):
                    target = mask_root / p / label / f"{i}.jpg"
                    # Outside the upstream ceil policy, rank exactly our pre-filtered pool.
                    best, ssim = best_mvtec_mask_for_gen(
                        str(target), str(allowed), size_ratio_min=0.7, class_name="support"
                    )
                    selected = best.removesuffix("_mask.png")
                    require(selected + ".png" in part["support"], "Reference leaked from test")
                    # Retrospective overlap counter only. Never pass this result into generation.
                    literal = None
                    if part["extra_ceil"]:
                        literal, _ = best_mvtec_mask_for_gen(
                            str(target), str(mask_dir), size_ratio_min=0.7
                        )
                    dst = stage / "target" / p / label / f"{out_id}.jpg"
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(target, dst)
                    normal = Path("normal", p, f"{i:03d}.png")
                    tasks.append(
                        dict(
                            key=unit_key(p, label, out_id),
                            product=p,
                            defect=label,
                            index=out_id,
                            bank_id=i,
                            normal=normal.as_posix(),
                            source=blanks[i],
                            normal_sha=sha(stage / normal),
                            target=dst.relative_to(stage).as_posix(),
                            target_sha=sha(dst),
                            ref=selected,
                            ssim=float(ssim),
                            ceil_would_leak=literal is not None
                            and literal.replace("_mask.png", ".png") in part["test"],
                        )
                    )
        dump(
            stage / "plan.json",
            dict(
                protocol="o2mag-fewshot-v1",
                count=count,
                seed=seed,
                roster=roster,
                real=real,
                tasks=tasks,
            ),
        )
        (stage / "plan.sha256").write_text(sha(stage / "plan.json") + "\n")
        stage.rename(run)
    print(
        len(tasks),
        "new input pairs;",
        sum(r["ceil_would_leak"] for r in tasks),
        "overlaps prevented",
        flush=True,
    )
