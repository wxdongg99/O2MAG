"""Post-lock mask diagnostics. These functions have no path back to selection or generation."""

import argparse
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from scipy.stats import wasserstein_distance

from repro.author import snapshot
from repro.author_masks import replay
from repro.common import read, sha, require, ident
from repro.diagnostics import binary, overlaps, table
from repro.pair_audit import checked, once
from repro.pair_inputs import ARMS, COUNT
from repro.pair_study import products
from repro.pair_render import lock_inputs


def crop(m):
    """Fit the nonempty 256px mask into a centered 256px square, without changing orientation."""
    y, x = np.nonzero(m)
    require(len(x) and m.shape == (256, 256), "Expected a nonempty 256 x 256 mask")
    area = m[y.min() : y.max() + 1, x.min() : x.max() + 1].astype(np.uint8)
    h, w = area.shape
    longest = max(h, w)
    h, w = round(256 * h / longest), round(256 * w / longest)
    z = np.zeros_like(m, dtype=bool)
    top, left = (256 - h) // 2, (256 - w) // 2
    z[top : top + h, left : left + w] = cv2.resize(area, (w, h), interpolation=cv2.INTER_NEAREST)
    return z


def normalized_iou(masks, real):
    return overlaps(np.stack([crop(x) for x in masks]), np.stack([crop(y) for y in real]))


def compare_masks(doc, root, part, real, roi):
    rows = doc["rows"]
    k = len(part["support"])
    masks = np.stack([binary(root / r["mask"]) for r in rows])
    require(
        len(rows) == COUNT and (masks.sum((1, 2)) == [r["area"] for r in rows]).all(), "Mask mismatch"
    )
    for mask, r in zip(masks, rows, strict=True):
        require(r["sha"] == sha(root / r["mask"]), r["mask"])
    fractions = masks.mean((1, 2)) * 100
    target = real[k:].mean((1, 2)) * 100
    source = real[:k].mean((1, 2)) * 100
    sims = normalized_iou(masks, real)
    raw = overlaps(masks, real)
    ref = Counter(r["ref"] for r in rows)
    areas = np.array([r["area64"] for r in rows])
    counts = Counter(r["source"] for r in rows)
    result = dict(
        n=len(rows),
        mean_pct=float(fractions.mean()),
        median_pct=float(np.median(fractions)),
        q25=float(np.quantile(fractions, 0.25)),
        q75=float(np.quantile(fractions, 0.75)),
        support_pct=float(source.mean()),
        heldout_pct=float(target.mean()),
        area_w1_pp=float(wasserstein_distance(fractions, target)),
        mean_latent=float(areas.mean()),
        min_latent=int(areas.min()),
        tiny=int((areas <= 2).sum()),
        ref_counts=dict(ref),
        top_ref_count=max(ref.values()),
        source_counts=dict(counts),
        matched_iou=float(sims[:, k:].max(1).mean()),
        support_iou=float(sims[:, :k].max(1).mean()),
        raw_heldout_identical=int(np.any(raw[:, k:] == 1, axis=1).sum()),
        latent_unique=len({np.packbits(x[::4, ::4]).tobytes() for x in masks}),
        corrected_slots=sum(bool(row.get("refill")) for row in rows),
    )
    if roi:
        inside = np.array(
            [
                np.sum(m.repeat(2, 0).repeat(2, 1) & roi[doc["product"], i][-1]) / (4 * m.sum())
                for i, m in enumerate(masks)
            ]
        )
        result.update(
            mean_on_roi=float(inside.mean()),
            outside=int((inside == 0).sum()),
            under_half=int((inside < 0.5).sum()),
        )
    return result


def analyze(args):
    root = args.run
    cv2.setNumThreads(1)
    inputs = {p: checked(root / "checks" / f"{p}-inputs.json") for p in products(root)}
    normals = read(root / "normal.json")
    tasks = [
        dict(product=p, id=i, normal=normals[f"{p}/{i:03d}.png"]) for p in inputs for i in range(COUNT)
    ]
    roi = {}
    if args.foreground:
        roi = replay(snapshot(args.upstream), args.mvtec, dict(tasks=tasks), args.foreground)
    report = {}
    records = []
    for p, info in inputs.items():
        for d, part in info["roster"].items():
            docs = lock_inputs(root, p, d)
            real = []
            for f in part["support"] + part["test"]:
                key = f"{p}/ground_truth/{d}/{f[:3]}_mask.png"
                require(sha(args.mvtec / key) == info["real"][key], key)
                real.append(binary(args.mvtec / key))
            real = np.stack(real)
            for a in ARMS:
                require(ident(docs[a]) == info["labels"][d]["arms"][a]["plan"], d)
                rec = compare_masks(docs[a], root, part, real, roi)
                rec["same_reference"] = info["labels"][d]["matching_ref"]
                report.setdefault(f"{p}/{d}", {})[a] = rec
                records.append(
                    dict(
                        product=p,
                        defect=d,
                        arm=a,
                        **{k: v for k, v in rec.items() if not isinstance(v, dict)},
                    )
                )
                print(
                    p,
                    d,
                    a,
                    "mean",
                    round(rec["mean_pct"], 3),
                    "area W1",
                    round(rec["area_w1_pp"], 3),
                    "normalized IoU",
                    round(rec["matched_iou"], 3),
                    "off object",
                    rec.get("outside"),
                    flush=True,
                )
    data = dict(
        runner=sha(__file__),
        inputs={p: ident(v) for p, v in inputs.items()},
        labels=report,
        projected={f"{p}/{i}": dict(src=f, roi=h) for (p, i), (f, h, _) in roi.items()},
    )
    once(root / "checks/mask-analysis.json", dict(data, fingerprint=ident(data)))
    table(root / "review/masks.csv", records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("run", "mvtec", "upstream", "foreground"):
        parser.add_argument("--" + key, type=Path, required=key != "foreground")
    analyze(parser.parse_args())
