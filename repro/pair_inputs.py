"""Lock a mask-source comparison. The training-only support pool and slot seeds are shared."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import cv2
import numpy as np
from PIL import Image

from repro.author import snapshot
from repro.common import dump, ident, read, require, sha
from repro.data import split

ARMS = ("ad", "qwen")
COUNT = 500
GENERATORS = (73, 101)


def seed_for(p, d, i):
    return int(ident(["o2mag-pair-v1", p, d, i])[:8], 16)


def decode(data):
    with Image.open(BytesIO(data)) as image:
        require(image.size == (256, 256), f"Wrong source geometry {image.size}")
        return np.asarray(image.convert("L")) > 127


def classify_mask(mask):
    if not mask.any() or mask.all():
        return "degenerate"
    # PIL 256 -> 512 nearest, then PyTorch nearest 512 -> 64 (LocalBlend).
    latent = mask[::4, ::4]
    if not latent.any() or latent.all():
        return "latent"
    return "pass"


def refill_rows(folder, p, d, mvtec, prefix=""):
    receipt = read(folder / "results.json")
    if (folder / "training.json").exists():
        require(
            sha(folder / "training.json") == receipt["training"]
            and sha(folder / "embeddings.pt") == receipt["sha"],
            folder,
        )
        doc = read(folder / "training.json")
        require(doc["product"] == p and doc["defect"] == d and doc["steps"] == 30001, folder)
        gt = mvtec / p / "ground_truth" / d
        originals = sorted(gt.glob("*_mask.png"))
        require(doc["support"] == {f.name: sha(f) for f in originals[: len(originals) // 3]}, folder)
    for row in receipt["rows"]:
        image = folder / row["name"]
        require(sha(image) == row["sha"], image)
        yield (
            None,
            image.read_bytes(),
            dict(
                source="anomalydiffusion-refill",
                path=prefix + row["name"],
                seed=receipt["seed"],
                weights=receipt["sha"],
                code=receipt["source"],
            ),
        )


def ad_inputs(args, p, d):
    with ZipFile(args.ad_archive) as bank:
        prefix = f"generated_mask/{p}/{d}/"
        files = [
            f
            for f in bank.namelist()
            if f.startswith(prefix)
            and f.endswith(".jpg")
            and Path(f).stem.isdigit()
            and f.count("/") == 3
        ]
        local = getattr(args, "ad_local", None)
        require(files or local is not None, f"Missing archive group {p}/{d}")
        for name in sorted(files, key=lambda n: int(Path(n).stem)):
            i = int(Path(name).stem)
            yield i, bank.read(name), dict(source="anomalydiffusion-archive", path=name)
    # Retain the old AnomalyDiffusion archive where possible. For products
    # absent from the ZIP, use the local 256px bank in its indexed order.
    if local is not None and (not files or p == "capsule"):
        for f in sorted((local / p / d).glob("*.jpg"), key=lambda f: int(f.stem)):
            yield (
                int(f.stem) if not files else None,
                f.read_bytes(),
                dict(source="anomalydiffusion-local", path=f"{p}/{d}/{f.name}"),
            )
    directory = args.extra / p / d
    if (directory / "results.json").is_file():
        yield from refill_rows(directory, p, d, args.mvtec)
        for sub in sorted(directory.glob("reserve-*")):
            if (sub / "results.json").is_file():
                yield from refill_rows(sub, p, d, args.mvtec, prefix=sub.name + "/")

    # The release also contains real full-resolution annotations. Never
    # consume these. Only accept 256px candidates, checked against real masks.
    release = getattr(args, "ad_public", None)
    if release and (p, d) in PUBLIC_REFILLS:
        for f in sorted((release / p / d).glob("*.jpg"), key=lambda f: int(f.stem)):
            with Image.open(f) as im:
                if im.size != (256, 256):
                    continue
            yield None, f.read_bytes(), dict(source="o2mag-256-reserve", path=f"{p}/{d}/{f.name}")


PUBLIC_REFILLS = {
    ("metal_nut", "color"),
    ("pill", "color"),
    ("pill", "pill_type"),
    ("screw", "thread_side"),
    ("tile", "rough"),
    ("transistor", "misplaced"),
    ("toothbrush", "defective"),
    ("wood", "hole"),
    ("wood", "liquid"),
    ("wood", "scratch"),
    ("zipper", "fabric_border"),
}


def reject_annotations(mvtec, p, d):
    # Exclusion only. No annotation is passed to generation or ranked against
    # candidates. Exclude nearest-neighbour copies in the comparison grid.
    result = set()
    for f in (mvtec / p / "ground_truth" / d).glob("*_mask.png"):
        with Image.open(f) as im:
            mask = np.asarray(im.convert("L").resize((256, 256), Image.Resampling.NEAREST)) > 127
        result.add(sha256(np.packbits(mask)).hexdigest())
    return result


def check_support(meta, p, roster, mvtec):
    require(set(meta["groups"]) == {p + "/" + d for d in roster}, p)
    for label, part in roster.items():
        group = meta["groups"][p + "/" + label]
        support = [meta["rows"][j] for j in group["support"]]
        require([r["image"] for r in support] == part["support"], label)
        for row in support:
            require(row["role"] == "support" and row["sha"] == sha(mvtec / row["file"]), label)


def archived_inputs(args, key, seed, roster):
    product = key.split("/")[0]
    folder = args.grid_models / product / str(seed)
    route = read(folder / "lora/routes.json")
    panel = folder / "inputs/manifest.json"
    check_support(read(panel), product, roster, args.mvtec)
    weight = sha(folder / "lora/pytorch_lora_weights.safetensors")
    require(
        route["manifest"] == sha(panel)
        and route["weights"]["shared"] == weight
        and route["policy"]["strategy"] == "ema50n"
        and route["policy"]["decay"] == 0.99,
        folder,
    )
    candidates = [
        p.parent for p in args.grid_trials.glob(f"ema50-{seed}-*/job.json") if read(p)["group"] == key
    ]
    require(len(candidates) == 1, key)
    job = candidates[0]
    spec = read(job / "job.json")
    require(
        spec["mask_sha"] == weight
        and spec["seed"] == seed
        and spec["prompt"] == read(panel)["groups"][key]["prompt"],
        job,
    )
    choice = read(job / "masks/chosen.json")
    require(len(choice["selected"]) == COUNT // 2, key)
    for j, index in enumerate(
        choice["selected"] + [i for i in range(len(choice["rows"])) if i not in choice["selected"]]
    ):
        row = choice["rows"][index]
        if not row["valid"]:
            continue
        file = job / "masks" / f"{row['part']:03d}" / "mask" / key / f"{row['index']:04d}.png"
        require(row["group"] == key and sha(file) == row["mask_sha"], file)
        yield (
            j,
            file.read_bytes(),
            dict(
                source="t2i-archive",
                weights=weight,
                model_seed=seed,
                noise_seed=row["seed"],
                trial=job.name,
                entry=index,
            ),
        )


def generated_inputs(args, key, seed, roster):
    product = key.split("/")[0]
    base = args.qwen if product in ("grid", "bottle") else args.qwen / product
    if product == "bottle":
        panel = args.qwen / "bottle/manifest.json"
        route = args.qwen / str(seed) / "lora"
    elif (args.grid_models / product / str(seed) / "lora/routes.json").exists():
        panel = args.grid_models / product / str(seed) / "inputs/manifest.json"
        route = args.grid_models / product / str(seed) / "lora"
    else:
        panel = base / "panel/manifest.json"
        route = base / str(seed) / "lora"
    wt = read(route / "routes.json")
    check_support(read(panel), product, roster, args.mvtec)
    weight = sha(route / "pytorch_lora_weights.safetensors")
    require(
        sha(panel) == wt["manifest"]
        and wt["weights"]["shared"] == weight
        and wt["policy"]["strategy"] == "ema50n"
        and wt["policy"]["decay"] == 0.99,
        route,
    )
    for folder in sorted((base / str(seed)).glob("render*")):
        if not (folder / "result.json").exists():
            continue
        result = read(folder / "result.json")
        if key not in result["groups"]:
            continue
        require(
            result["manifest"] == sha(panel)
            and result["weight"] == weight
            and result["steps"] == 40
            and result["cfg"] == 1.0,
            folder,
        )
        for row in result["rows"]:
            if row["group"] != key or not row["valid"]:
                continue
            file = folder / "mask" / key / f"{row['index']:04d}.png"
            require(sha(file) == row["mask_sha"], file)
            yield (
                row["index"],
                file.read_bytes(),
                dict(
                    source="t2i-sampled",
                    model_seed=seed,
                    weights=weight,
                    noise_seed=row["seed"],
                    trial=folder.name,
                    entry=row["index"],
                ),
            )


def choose(candidates, size, seen):
    result = {}
    reserve = []
    rejected = Counter()
    for i, data, provenance in candidates:
        mask = decode(data)
        status = classify_mask(mask)
        pixels = sha256(np.packbits(mask)).hexdigest()
        if status == "pass" and pixels in seen:
            status = "duplicate"
        if status != "pass":
            rejected[status] += 1
            continue
        seen.add(pixels)
        item = (
            data,
            dict(
                provenance,
                sha=sha256(data).hexdigest(),
                pixels=pixels,
                area=int(mask.sum()),
                area64=int(mask[::4, ::4].sum()),
            ),
        )
        if i is not None and i < size and i not in result:
            result[i] = item
        else:
            reserve.append(item)
        if len(result) + len(reserve) == size:
            break
    require(
        len(result) + len(reserve) == size,
        f"Only {len(result) + len(reserve)}/{size} usable; rejected {dict(rejected)}",
    )
    missing = sorted(set(range(size)) - set(result))
    for i, (data, row) in zip(missing, reserve, strict=True):
        result[i] = (data, dict(row, refill=True))
    return result, dict(rejected)


def prepare_masks(args, p, d, arm, roster):
    dest = args.run / "masks" / arm / p / d
    if (dest / "index.json").is_file():
        return read(dest / "index.json")
    seen = reject_annotations(args.mvtec, p, d) if getattr(args, "ad_local", None) else set()
    if arm == "ad":
        selected, rejects = choose(ad_inputs(args, p, d), COUNT, seen)
    else:
        from itertools import chain

        selected = {}
        rejects = {}
        for lane, seed in enumerate(GENERATORS):
            candidates = generated_inputs(args, p + "/" + d, seed, roster)
            if (args.grid_models / p / str(seed) / "lora/routes.json").is_file():
                candidates = chain(archived_inputs(args, p + "/" + d, seed, roster), candidates)
            subset, rejects[str(seed)] = choose(candidates, COUNT // 2, seen)
            selected.update({i * 2 + lane: item for i, item in subset.items()})
    dest.mkdir(parents=True, exist_ok=True)
    rows = []
    for i in range(COUNT):
        data, record = selected[i]
        # No JPEG recompression or geometry edits. The original loader reads by file signature.
        file = dest / (str(i) + (".jpg" if arm == "ad" else ".png"))
        file.write_bytes(data)
        rows.append(dict(kind=arm, id=i, mask=file.relative_to(args.run).as_posix(), **record))
    result = dict(product=p, defect=d, method=arm, rejected=rejects, rows=rows)
    dump(dest / "index.json", result)
    return result


def plan_fields(candidate):
    """Before attaching an editing seed, name the independent AD sampling seed explicitly."""
    row = dict(candidate)
    if "seed" in row:
        require(row["source"] == "anomalydiffusion-refill", "Unexpected mask seed")
        row["mask_seed"] = row.pop("seed")
    return row


def match(params):
    root, inputs, folder, filename, mvtec, good, p, d, normals = params
    from triag.mask_select import best_mvtec_mask_for_gen

    cv2.setNumThreads(1)
    rows = []
    for t in inputs:
        i = t["id"]
        f = root / t["mask"]
        require(sha(f) == t["sha"], f)
        # Original API uses all files with this non-null class_name. folder contains support ONLY.
        name, score = best_mvtec_mask_for_gen(
            str(f), str(folder), size_ratio_min=0.7, class_name="support"
        )
        ref = name[:3]
        require(ref + ".png" in good, "Leaked reference")
        rows.append(
            dict(
                plan_fields(t),
                ref=ref,
                ssim=float(score),
                seed=seed_for(p, d, i),
                base=normals[f"{p}/{i:03}.png"],
                photo=sha(mvtec / p / "test" / d / (ref + ".png")),
                gt=sha(mvtec / p / "ground_truth" / d / name),
            )
        )
    return rows


def lock_plan(args, upstream):
    sys.path.insert(0, str(upstream))
    from triag import mask_select

    require(Path(mask_select.__file__).resolve().is_relative_to(upstream), "Wrong SSIM code")
    root = args.run
    roster = split(args.mvtec, args.products)
    normals = read(root / "normal.json")
    pending = []
    with TemporaryDirectory(dir=root) as temp, ProcessPoolExecutor(max_workers=args.workers) as pool:
        for p, labels in roster.items():
            for i in range(COUNT):
                name = f"{p}/{i:03d}.png"
                require(sha(root / "normal" / name) == normals[name], name)
            for d, part in labels.items():
                folder = Path(temp) / p / d
                folder.mkdir(parents=True)
                for name in part["support"]:
                    gt = args.mvtec / p / "ground_truth" / d / name.replace(".png", "_mask.png")
                    (folder / gt.name).symlink_to(gt.resolve())
                for arm in args.arms:
                    dest = root / "plans" / p / d / (arm + ".json")
                    if dest.exists():
                        continue
                    try:
                        meta = prepare_masks(args, p, d, arm, labels)
                    except (FileNotFoundError, ValueError) as e:
                        print("pending", p, d, arm, str(e), flush=True)
                        pending.append((p, d, arm))
                        continue
                    rows = meta["rows"]
                    jobs = [
                        pool.submit(
                            match,
                            (
                                root,
                                rows[j : j + 20],
                                folder,
                                dest,
                                args.mvtec,
                                part["support"],
                                p,
                                d,
                                normals,
                            ),
                        )
                        for j in range(0, len(rows), 20)
                    ]
                    pending.append((dest, meta, part, jobs))
                    print("matching", p, d, arm, meta["rejected"], flush=True)
        incomplete = False
        for rec in pending:
            if len(rec) == 3:
                incomplete = True
                continue
            dest, meta, part, jobs = rec
            data = dict(
                meta,
                support=part["support"],
                holdout=part["test"],
                rows=[t for job in jobs for t in job.result()],
            )
            require([r["id"] for r in data["rows"]] == list(range(COUNT)), dest)
            dump(dest, dict(data, fingerprint=ident(data)))
            print("locked", dest, flush=True)
    if incomplete:
        raise SystemExit(2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "run",
        "upstream",
        "mvtec",
        "ad-archive",
        "extra",
        "grid-models",
        "grid-trials",
        "qwen",
    ):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--ad-local", type=Path)
    parser.add_argument("--ad-public", type=Path)
    parser.add_argument("--products", nargs="+", default=["bottle", "grid"])
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    lock_plan(args, snapshot(args.upstream))


if __name__ == "__main__":
    main()
