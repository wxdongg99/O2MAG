"""Audit issue #10 foreground intersection and #11 dilation without changing raw batch inputs."""

import random
import sys

import cv2
import numpy as np
from PIL import Image

from repro.author import origin, plan_for
from repro.common import dump, require, sha


def replay(source, mvtec, plan, fg):
    """Replay the augmentation RNG and verify every selected background before transforming its ROI."""
    sys.path.insert(0, str(source))
    import img_augment as aug

    random.seed(aug.RANDOM_SEED)
    np.random.seed(aug.RANDOM_SEED)
    result = {}
    needed = {(r["product"], r["id"]): r["normal"] for r in plan["tasks"]}
    for p in aug.CATEGORIES:
        pool = aug.list_images(mvtec / p / "train/good")
        policy = aug.get_policy(p)
        for i in range(aug.TARGET_CNT):
            original = i < len(pool)
            if original:
                path = pool[i]
            else:
                path = random.choice(pool)
            if (p, i) not in needed:
                if not original:
                    aug.augment_by_policy(np.zeros((8, 8, 3), np.uint8), policy)
                continue
            obj = fg / p / "train/good" / (path.stem + "_mask.png")
            roi = cv2.imread(str(obj), cv2.IMREAD_GRAYSCALE)
            image = aug.imread_color(path)
            require(roi is not None and image.shape[:2] == roi.shape, obj)
            if not original:
                state = random.getstate()
                image = aug.augment_by_policy(image, policy)
                random.setstate(state)
                roi = aug.augment_by_policy(roi, policy)
            import hashlib

            ok, png = cv2.imencode(".png", image)
            require(
                ok and hashlib.sha256(png.tobytes()).hexdigest() == needed[(p, i)],
                f"Could not reproduce input {p}/{i}",
            )
            result[p, i] = (
                path.name,
                sha(obj),
                cv2.resize(roi, (512, 512), interpolation=cv2.INTER_NEAREST) > 127,
            )
        if len(result) == len(needed):
            break
    require(len(result) == len(needed), "Missing normal foreground masks")
    return result


def run(source, work, mvtec, fg):
    import torch

    plan = plan_for(work)
    cv2.setNumThreads(1)
    projected = replay(source, mvtec, plan, fg)
    from triag.ptp_utils import expand_mask_tensor

    rows = []
    out = work / "mask-audit"
    for row in plan["tasks"]:
        p, d, i = row["product"], row["defect"], row["id"]
        name, roi_sha, roi = projected[p, i]
        with Image.open(origin(work, row)) as im:
            raw = np.asarray(im.convert("L").resize((512, 512), Image.Resampling.NEAREST)) > 127
        # These are separate diagnostics. No undocumented composition of erosion/dilation.
        clipped = raw & roi
        expanded = expand_mask_tensor(torch.from_numpy(raw).float(), radius=3, iters=1).bool().numpy()
        size = {}
        for variant, m in (("native", raw), ("intersect", clipped), ("expanded", expanded)):
            size[variant] = [int(m[:: 512 // r, :: 512 // r].sum()) for r in [512, 64, 32, 16, 8]]
            if variant != "native":
                dest = out / variant / p / d / f"{i}.png"
                dest.parent.mkdir(exist_ok=True, parents=True)
                Image.fromarray(m.astype("uint8") * 255).save(dest)
        rows.append(dict(product=p, defect=d, id=i, normal=name, roi_sha=roi_sha, counts=size))
    dump(out / "stats.json", dict(sides=[512, 64, 32, 16, 8], rows=rows))
    print("Checked", len(rows), "without changing native inputs", flush=True)
