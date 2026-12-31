"""Offline side-by-side review. Only show complete pairs with validated local PNGs."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

from repro.common import atomic, read, require, ident, sha
from repro.diagnostics import binary
from repro.gallery import capture, viewport
from repro.pair_inputs import ARMS, COUNT
from repro.pair_study import products
from repro.data import pairs
from repro.pair_render import lock_inputs, outputs
from repro.pair_audit import checked, inspect_one, write_image


def projection(mask):
    """Nearest 256 -> 512 -> 64, then map each active cell back to its 4x4 footprint."""
    require(mask.shape == (256, 256) and mask.any(), "Invalid mask")
    latent = mask[::4, ::4]
    footprint = latent.repeat(4, 0).repeat(4, 1)
    return latent, float((mask & footprint).sum() / mask.sum())


def pair(root, info, plans, label, i, seal):
    p = info["product"]
    item = dict(i=i, seed=plans["ad"]["rows"][i]["seed"])
    for a in ARMS:
        row = plans[a]["rows"][i]
        image, receipt = outputs(root, p, label, i, a)
        if not receipt.is_file():
            require(seal is None, receipt)
            return
        if seal is None:
            inspect_one(root, info, label, a, row)
        record = read(receipt)
        if seal is not None:
            entry = seal["arms"][a][label][i]
            require(ident(record) == entry["receipt"] and sha(image) == entry["image"], image)
        require(sha(root / row["mask"]) == row["sha"], "Mask changed")
        mask = binary(root / row["mask"])
        grid, coverage = projection(mask)
        require(int(grid.sum()) == row["area64"] and grid.any(), "Wrong latent mask")
        file = root / "review" / "latent" / a / p / label / f"{i:03}.png"
        write_image(file, grid.astype("uint8") * 255)
        item[a] = dict(
            coverage=round(coverage, 6),
            gridBox=viewport(grid),
            ref=row["ref"],
            area=row["area"],
            latent=row["area64"],
            match=round(row["ssim"], 5),
            inside=round(record["diagnostic"]["inside"], 3),
            outside=round(record["diagnostic"]["outside"], 3),
            box=viewport(mask),
            source=row["source"],
            engine=record.get("engine", "native"),
            model=row.get("model_seed"),
            noise=row.get("noise_seed"),
            dae=record["dae_tokens"],
        )
    return item


def write_data(path, name, data):
    value = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace(
        "<", "\\u003c"
    )
    with atomic(path) as f:
        f.write_text(f"window.{name}={value};\n", encoding="utf8")


def page_template(name):
    labels = read(Path(__file__).parents[1] / "configs/mvtec_labels_zh.json")
    require(all(d in labels for group in pairs().values() for d in group), "Missing label translation")
    page = Path(__file__).with_name(name).read_text(encoding="utf8")
    return page.replace("/*LABELS*/{}", json.dumps(labels, ensure_ascii=False))


def publish(root, mvtec, workers):
    dest = root / "review"
    doc = {}
    n = 0
    with ThreadPoolExecutor(workers) as pool:
        for p in products(root):
            if not (root / "checks" / f"{p}-inputs.json").is_file():
                continue
            info = checked(root / "checks" / f"{p}-inputs.json")
            receipt = root / "checks" / f"{p}-generated.json"
            seal = checked(receipt) if receipt.exists() else None
            if seal:
                require(sha(root / "checks" / f"{p}-inputs.json") == seal["inputs"], receipt)
            for d, group in info["labels"].items():
                boxes = {}
                for ref, record in group["bank"].items():
                    source = mvtec / p / "test" / d / (ref + ".png")
                    capture(source, dest / "references" / p / d / source.name, record["photo"])
                    gt = mvtec / p / "ground_truth" / d / (ref + "_mask.png")
                    boxes[ref] = viewport(binary(gt))
                    capture(gt, dest / "references" / p / d / gt.name, record["gt"])
                plans = lock_inputs(root, p, d)
                for a in ARMS:
                    require(ident(plans[a]) == group["arms"][a]["plan"], d)
                items = list(pool.map(lambda i: pair(root, info, plans, d, i, seal), range(COUNT)))
                rows = [x for x in items if x is not None]
                for row in rows:
                    for a in ARMS:
                        row[a]["refBox"] = boxes[row[a]["ref"]]
                n += len(rows)
                doc[f"{p}/{d}"] = rows
                print(p, d, len(rows), flush=True)
    require(n, "There are no paired results yet")
    write_data(dest / "pairs.js", "pairs", doc)
    page = page_template("pair_gallery.html")
    target = COUNT * sum(len(pairs()[p]) for p in products(root))
    page = page.replace("TARGET_PAIRS", str(target))
    if (dest / "results.html").is_file():
        page = page.replace("<!-- report link -->", '<a href="results.html">查看评测结果</a>')
    with atomic(dest / "index.html") as f:
        f.write_text(page, encoding="utf8")
    print(dest / "index.html", n, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--mvtec", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    publish(args.run, args.mvtec, args.workers)
