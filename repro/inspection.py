"""Visual review of held-out examples. This runs only after score and membership checks."""

from pathlib import Path

import numpy as np
from PIL import Image

from repro.common import atomic, read, require
from repro.diagnostics import table


def export_holdout(run, product, seeds, ids, holdout):
    """Combine the fixed endpoint predictions by relative MVTec path, never by folder order."""
    from matplotlib import colormaps

    root = run / "evaluation" / product
    answers = {name: [] for name in ids}
    mean = np.zeros_like(holdout.scorer.binary, dtype=np.float64)
    for seed in seeds:
        cls = root / "classification" / str(seed)
        loc = root / "localization" / str(seed)
        meta = read(cls / "done.json")
        require(read(loc / "done.json")["test_ids"] == ids, "Unexpected heatmap order")
        with np.load(cls / "final.npz", allow_pickle=False) as f:
            predictions = f["logits"].argmax(1)
        for key, j in zip(meta["test_ids"], predictions, strict=True):
            answers[key].append(meta["labels"][j])
        with np.load(loc / "final.npz", allow_pickle=False) as f:
            mean += f["maps"]
    mean /= len(seeds)
    require(
        np.isfinite(mean).all() and mean.min() >= 0 and mean.max() <= 1.000001, "Invalid probabilities"
    )
    ramp = colormaps["inferno"]
    results = {}
    for key, pixels, gt, score in zip(ids, holdout.images, holdout.scorer.binary, mean, strict=True):
        label = Path(key).parent.name
        require(
            len(answers[key]) == (0 if label == "good" else len(seeds)), f"Missing prediction for {key}"
        )
        folder = Path("heldout", product, label, Path(key).stem)
        panels = {
            "photo": (pixels.permute(1, 2, 0).numpy() * 255).round().astype("uint8"),
            "mask": gt.astype("uint8") * 255,
            "mean": ramp(score, bytes=True)[:, :, :3],
        }
        for name, values in panels.items():
            with atomic(run / "report" / folder / (name + ".png")) as tmp:
                Image.fromarray(values).save(tmp)
        results.setdefault(label, []).append(
            dict(id=key, folder=folder.as_posix(), pred=answers[key], peak=float(score.max()))
        )
    return results


def export_votes(run, summary):
    rows = []
    for p, product in summary["products"].items():
        for d, examples in product["localization"]["examples"].items():
            for sample in examples:
                if d == "good":
                    continue
                votes = {
                    f"seed_{seed}": v for seed, v in zip(summary["seeds"], sample["pred"], strict=True)
                }
                rows.append(dict(product=p, truth=d, file=sample["id"], **votes))
    table(run / "report/votes.csv", rows)
