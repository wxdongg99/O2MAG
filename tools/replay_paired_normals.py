"""Replay the original per-product RNG stream and compare against the full augmentation hashes."""

import argparse
import random
import sys
from pathlib import Path

import cv2
import numpy as np
from repro.author import snapshot
from repro.common import read, require, sha, atomic
from repro.pair_inputs import COUNT


def replay(args):
    source = snapshot(args.upstream)
    sys.path.insert(0, str(source))
    import img_augment as aug

    require(Path(aug.__file__).resolve().is_relative_to(source), source)
    random.seed(aug.RANDOM_SEED)
    np.random.seed(aug.RANDOM_SEED)
    cv2.setNumThreads(1)
    ref = read(args.run / "normal.json")
    photos = {s.split("  ./")[1]: s[:64] for s in args.files.read_text().splitlines()}
    require(set(args.products) <= set(aug.CATEGORIES), "Unknown product")
    for p in aug.CATEGORIES:
        choices = sorted(n for n in photos if n.startswith(p + "/train/good/"))
        require(choices, p)
        policy = aug.get_policy(p)
        if p in args.products:
            for rel in photos:
                if rel.startswith(p + "/"):
                    require(sha(args.mvtec / rel) == photos[rel], rel)
            print("MVTec verified", p, flush=True)
        for i in range(aug.TARGET_CNT):
            original = i < len(choices)
            src = choices[i] if original else random.choice(choices)
            rel = f"{p}/{i:03d}.png"
            if p not in args.products or i >= COUNT:
                if not original:
                    aug.augment_by_policy(np.zeros((8, 8, 3), np.uint8), policy)
                continue
            f = args.run / "normal" / rel
            rgb = aug.imread_color(args.mvtec / src)
            if not original:
                rgb = aug.augment_by_policy(rgb, policy)
            if not f.is_file():
                with atomic(f) as tmp:
                    require(cv2.imwrite(str(tmp), rgb), tmp)
                    require(sha(tmp) == ref[rel], f"Changed augmentation: {rel}")
            require(sha(f) == ref[rel], f)
        if p in args.products:
            print("Normal images verified", p, COUNT, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "upstream", "mvtec", "files"):
        ap.add_argument("--" + name, required=True, type=Path)
    ap.add_argument("--products", nargs="+", required=True)
    replay(ap.parse_args())
