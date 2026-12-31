"""Bind paired inputs to their archives and to the author's original augmentation sequence."""

import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import shutil

import numpy as np

from repro.author import snapshot
from repro.common import ident, read, require, sha
from repro.pair_audit import checked, once
from repro.pair_study import products, PILOT
from repro.pair_inputs import (
    ARMS,
    COUNT,
    GENERATORS,
    ad_inputs,
    classify_mask,
    decode,
    prepare_masks,
    plan_fields,
    seed_for,
)
from repro.pair_render import lock_inputs
from repro.data import split, pairs


def normals(work, root, *, all_products=False):
    """After author augment. Keep the original full-resolution PNGs, including their exact names."""
    snapshot(work)
    src = (root if (root / "aug/data_agument").is_dir() else work) / "aug/data_agument"
    archived = work / "normal-sha256.json"
    old = read(archived) if archived.exists() else None
    files = {}
    for p in pairs() if all_products else products(root):
        require(
            sorted(x.name for x in (src / p).glob("*.png")) == [f"{i:03d}.png" for i in range(1000)], p
        )
        for i in range(COUNT):
            rel = f"{p}/{i:03d}.png"
            dest = root / "normal" / rel
            value = sha(src / rel)
            if old is not None:
                require(old[rel] == value, "Original augmentation changed")
            if not dest.exists():
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src / rel, dest)
            require(sha(dest) == value, rel)
            files[rel] = value
    once(root / "normal.json", files)
    print("Verified", len(files), "original normal inputs", flush=True)


def ad_counts(args, p, d):
    stats = Counter()
    seen = set()
    for i, data, meta in ad_inputs(args, p, d):
        if i is None:
            break
        stats["archive"] += 1
        mask = decode(data)
        status = classify_mask(mask)
        content = sha256(np.packbits(mask)).hexdigest()
        if status == "pass" and content in seen:
            stats["duplicate"] += 1
        else:
            stats[status] += 1
        seen.add(content)
    return dict(stats)


def route(args, p, seed, part):
    base = args.qwen / str(seed) if p == "bottle" else args.grid_models / p / str(seed)
    inputs = args.qwen / "bottle" if p == "bottle" else base / "inputs"
    if p not in PILOT and not (base / "lora/routes.json").exists():
        base = args.qwen / p / str(seed)
        inputs = args.qwen / p / "panel"
    doc = read(base / "lora" / "routes.json")
    manifest = read(inputs / "manifest.json")
    n = len({manifest["rows"][j]["pixels"] for v in manifest["groups"].values() for j in v["support"]})
    require(n == sum(len(v["support"]) for v in part.values()), base)
    policy = dict(
        strategy="ema50n",
        decay=0.99,
        scope="shared",
        counts={p: n},
        steps={"shared": max(100, ((50 * n + 50) // 100) * 100)},
    )
    require(doc["policy"] == policy and doc["manifest"] == sha(inputs / "manifest.json"), base)
    require(sha(base / "lora/pytorch_lora_weights.safetensors") == doc["weights"]["shared"], base)
    return doc


def verify(args):
    from copy import copy

    root = args.run
    data = dict(
        ad_zip_sha256=sha(args.ad_archive), normals=sha(root / "normal.json"), routes={}, groups={}
    )
    current = products(root)
    if current != PILOT:
        old = checked(root / "prior/candidate-sources.json")
        require(old["ad_zip_sha256"] == data["ad_zip_sha256"], "AD archive changed")
        for key in ("routes", "groups"):
            data[key].update(old[key])
        current = tuple(p for p in current if p not in PILOT)
        require(args.ad_local and args.ad_public, "The full run requires both historical banks")
    with TemporaryDirectory(dir=root) as folder:
        alternate = copy(args)
        alternate.run = Path(folder)
        for p, roster in split(args.mvtec, current).items():
            data["routes"][p] = {str(seed): route(args, p, seed, roster) for seed in GENERATORS}
            for d in roster:
                plans = lock_inputs(root, p, d)
                info = dict(ad=ad_counts(args, p, d), source={}, refill_seeds={})
                for a in ARMS:
                    fresh = prepare_masks(alternate, p, d, a, roster)
                    require(
                        fresh == read(root / "masks" / a / p / d / "index.json"),
                        "Selection no longer reproducible",
                    )
                    for orig, plan in zip(fresh["rows"], plans[a]["rows"], strict=True):
                        wanted = plan_fields(orig)
                        if "mask_seed" in wanted:
                            # The first locked plans put this value only in masks/.../index.json.
                            # Check the original index against the refill receipt first (above).
                            info["refill_seeds"][str(orig["id"])] = wanted["mask_seed"]
                            if "mask_seed" not in plan:
                                wanted.pop("mask_seed")
                        require(plan["seed"] == seed_for(p, d, orig["id"]), "Wrong editing seed")
                        require(all(plan[k] == v for k, v in wanted.items()), "Input mismatch")
                        require(sha(root / orig["mask"]) == orig["sha"], orig["mask"])
                    info["source"][a] = dict(Counter(row["source"] for row in fresh["rows"]))
                data["groups"][f"{p}/{d}"] = info
                print(p, d, info, flush=True)
    once(root / "checks" / "candidate-sources.json", dict(data, fingerprint=ident(data)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--upstream", type=Path, required=True)
    ap.add_argument("--verify", action="store_true")
    ap.add_argument(
        "--all-products",
        action="store_true",
        help="Prepare full normal inputs before attaching a pilot",
    )
    keys = ("mvtec", "ad-archive", "extra", "grid-models", "grid-trials", "qwen")
    for name in keys:
        ap.add_argument("--" + name, type=Path)
    ap.add_argument("--ad-local", type=Path)
    ap.add_argument("--ad-public", type=Path)
    opt = ap.parse_args()
    if opt.all_products and opt.verify:
        require(products(opt.run) != PILOT, "Attach the pilot before verifying a full run")
    normals(opt.upstream, opt.run, all_products=opt.all_products)
    if opt.verify:
        require(
            all(getattr(opt, k.replace("-", "_")) for k in keys),
            "Supply the same source paths as pair_inputs",
        )
        verify(opt)
