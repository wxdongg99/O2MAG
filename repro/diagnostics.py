"""Post-hoc checks only. No selection or model training imports these measurements."""

from collections import Counter
import csv
from pathlib import Path
from statistics import mean, stdev

import numpy as np
from PIL import Image

from repro.common import atomic, read, require


def binary(path, size=256):
    with Image.open(path) as image:
        return np.asarray(image.convert("L").resize((size, size), Image.Resampling.NEAREST)) > 127


def overlaps(masks, reference):
    a, b = [x.reshape(len(x), -1).astype(np.float64) for x in (masks, reference)]
    common = a @ b.T
    return common / (a.sum(1)[:, None] + b.sum(1) - common)


def mask_stats(args, plan, p, d):
    rows = [r for r in plan["tasks"] if r["product"] == p and r["defect"] == d]
    part = plan["roster"][p][d]

    def key(name):
        return args.mvtec / p / "ground_truth" / d / (Path(name).stem + "_mask.png")

    real = np.stack([binary(key(name)) for name in part["support"] + part["test"]])
    selected = [part["support"].index(r["ref"] + ".png") for r in rows]
    masks = np.stack([binary(args.run / r["target"]) for r in rows])
    sims = overlaps(masks, real)
    k = len(part["support"])
    ref, n = Counter(r["ref"] for r in rows).most_common(1)[0]
    return dict(
        product=p,
        defect=d,
        images=len(rows),
        support=k,
        holdout=len(part["test"]),
        most_used_ref=ref,
        uses=n,
        unique_targets=len({m.tobytes() for m in masks}),
        target_fraction=float(masks.mean()),
        real_test_fraction=float(real[k:].mean()),
        would_overlap=sum(r["ceil_would_leak"] for r in rows),
        reference_ssim=mean(r["ssim"] for r in rows),
        reference_iou=float(sims[np.arange(len(rows)), selected].mean()),
        max_holdout_iou=float(sims[:, k:].max()),
        identical_holdout_masks=int((sims[:, k:] == 1).any(1).sum()),
    )


def control_rows(run, plan):
    """Use only the fixed first index of each defect. Compare RGB changes, not quality."""
    from repro.generate import artifacts

    for row in plan["tasks"]:
        if row["index"] != 0:
            continue

        def load(root):
            path, _, receipt = artifacts(root, row)
            with Image.open(path) as im:
                return np.asarray(im.convert("RGB"), dtype=np.float32), read(receipt)

        full, main = load(run)
        mask = binary(run / row["target"], 512)
        for variant in ("literal", "no-ago"):
            root = run / "controls" / variant
            if not artifacts(root, row)[2].exists():
                continue
            other, control = load(root)
            require(
                main["inputs"] == control["inputs"] and main["spec"]["sd"] == control["spec"]["sd"],
                "Unpaired comparison",
            )
            delta = np.abs(full - other).mean(2)
            yield dict(
                key=row["key"],
                variation=variant,
                main_gpu=main["gpu"],
                control_gpu=control["gpu"],
                mae_full=float(delta.mean()),
                mae_inside=float(delta[mask].mean()),
                mae_outside=float(delta[~mask].mean()),
            )


def table(dest, rows):
    if not rows:
        return
    with atomic(dest) as tmp:
        with tmp.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def write_details(args, plan, quality, summary):
    rows = []
    for p, product in summary["products"].items():
        for i, d in enumerate(product["labels"]):
            row = mask_stats(args, plan, p, d)
            measures = quality["labels"][p + "/" + d]
            for k in ("kid_all", "kid_holdout", "ic_lpips", "contributing_clusters", "within_pairs"):
                row[k] = measures[k]
            for k in ("inside", "outside"):
                row[k] = mean(r[k] for r in measures["per_image"])
            counts = [r["final"]["confusion"][i][i] for r in product["classification"]["seeds"]]
            recalls = [n / row["holdout"] for n in counts]
            row.update(recall=mean(recalls), recall_sd=stdev(recalls) if len(counts) > 1 else None)
            rows.append(row)
    table(args.run / "report" / "defects.csv", rows)
    table(args.run / "report" / "controls.csv", list(control_rows(args.run, plan)))


def classification_fit(folder, receipt, dataset, holdout):
    """Reload the final classifier on CPU. Use the original generated inputs once each."""
    import torch
    from torchvision.models import resnet34
    from repro.metrics import classify

    state = torch.load(folder / "final.pt", map_location="cpu", weights_only=True)
    require(
        state["labels"] == receipt["labels"]
        and state["epoch"] == receipt["spec"]["epochs"]
        and state["task"] == "classification",
        "Checkpoint has wrong classes or epoch",
    )
    model = resnet34(weights=None, num_classes=len(state["labels"])).eval()
    model.load_state_dict(state["model"], strict=True)
    x, labels = dataset.datasets[0].tensors
    with torch.no_grad():
        train = classify(labels.numpy(), torch.cat([model(b) for b in x.split(16)]).numpy())
        logits = torch.cat([model(b) for b in holdout.images.split(16)]).numpy()
    with np.load(folder / "final.npz", allow_pickle=False) as stored:
        changed = int(np.count_nonzero(logits.argmax(1) != stored["logits"].argmax(1)))
    return dict(n=len(x), train=train, changed_on_cpu=changed)
