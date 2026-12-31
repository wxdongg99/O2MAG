"""Post-lock diagnostic for the white background outside MVTec zipper tapes.

The available training ROI often covers the teeth alone. Darkness is an
independent proxy for the visible zipper, not a ground truth segmentation.
The script never changes a target, assignment, image or downstream score.
"""

import argparse
from pathlib import Path

import cv2
import numpy as np

from repro.common import ident, require, sha
from repro.diagnostics import binary, table
from repro.pair_audit import checked
from repro.pair_inputs import COUNT
from repro.pair_render import lock_inputs

THRESHOLDS = (180, 210, 240)


def coverage(gray, mask):
    require(
        gray.shape == mask.shape and mask.dtype == bool and mask.any(), "Empty or misaligned target"
    )
    return [float(np.mean(gray[mask] < t)) for t in THRESHOLDS]


def measure(root):
    data = checked(root / "checks/zipper-inputs.json")
    frames = []
    for i, expected in enumerate(data["normal512"]):
        path = root / f"normal512/zipper/{i:03d}.png"
        require(sha(path) == expected, path)
        frames.append(cv2.imread(str(path), cv2.IMREAD_GRAYSCALE))
    require(len(frames) == COUNT and all(x.shape == (512, 512) for x in frames), "Wrong normal images")
    normal_area = [float(np.mean([np.mean(x < t) for x in frames])) for t in THRESHOLDS]
    for label, record in data["labels"].items():
        for arm, doc in lock_inputs(root, "zipper", label).items():
            require(ident(doc) == record["arms"][arm]["plan"], label)
            fractions = []
            for row in doc["rows"]:
                path = root / row["mask"]
                require(sha(path) == row["sha"], path)
                fractions.append(coverage(frames[row["id"]], binary(path, 512)))
            for t, area, values in zip(THRESHOLDS, normal_area, np.asarray(fractions).T, strict=True):
                yield dict(
                    defect=label,
                    arm=arm,
                    threshold_lt=t,
                    normal_area_fraction=area,
                    n=len(values),
                    mean_fraction=float(np.mean(values)),
                    zero_overlap=int(np.sum(values == 0)),
                    below_half=int(np.sum(values < 0.5)),
                )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", required=True, type=Path)
    args = cli.parse_args()
    output = args.run / "review/zipper-placement.csv"
    table(output, list(measure(args.run)))
    print(output)
