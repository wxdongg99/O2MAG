"""Local gallery. Its photos are kept beside the private run, never under source control."""

import json
from pathlib import Path
import shutil

import numpy as np
from PIL import Image

from repro import ago, checks, generate
from repro.common import atomic, checked_plan, read, require, sha


def capture(src, dest, expected):
    if not dest.exists():
        require(sha(src) == expected, src)
        with atomic(dest) as tmp:
            shutil.copyfile(src, tmp)
    require(sha(dest) == expected, dest)


def output(run, task, plan, model, variant):
    base = run if variant == "full" else run / "controls" / variant
    image, mask, record = generate.artifacts(base, task)
    if not record.is_file():
        return None
    p, d, r = task["product"], task["defect"], task["ref"]
    bank = ago.bank_path(run, p, d, r) if variant != "no-ago" else None
    require(
        generate.verified(image, mask, record, generate.image_spec(plan, task, model, bank, variant)),
        record,
    )
    return "../" + image.relative_to(run).as_posix()


def contact_sheet(rows, out):
    """Record a fixed panel, one first example per defect in plan order."""
    from matplotlib import pyplot as plt

    groups = {}
    for row in rows:
        groups.setdefault(row["label"], row)
    fig, axes = plt.subplots(len(groups), 4, squeeze=False, figsize=(9.6, 2.43 * len(groups) + 0.36))
    fig.subplots_adjust(
        left=0.068,
        right=0.998,
        bottom=0.005,
        top=1 - 0.27 / fig.get_figheight(),
        wspace=0.018,
        hspace=0.035,
    )
    for j, title in enumerate(("Normal input", "Defect reference", "Target mask", "O2MAG output")):
        axes[0, j].set_title(title, fontsize=12, pad=5)
    for line, row in enumerate(groups.values()):
        for j, k in enumerate(("normal", "ref", "mask", "full")):
            ax = axes[line, j]
            with Image.open(out / row[k]) as im:
                ax.imshow(np.asarray(im.convert("RGB")))
            ax.set_xticks([])
            ax.set_yticks([])
            for border in ax.spines.values():
                border.set_visible(False)
            if j == 0:
                p, d = row["label"].split("/")
                ax.set_ylabel(p.title() + " · " + row["id"] + "\n" + d.replace("_", " "), fontsize=10)
    with atomic(out / "samples.png") as temp:
        fig.savefig(temp, dpi=145)
    plt.close(fig)


def viewport(mask):
    """Return a bounded, square view in relative image coordinates."""
    from scipy.ndimage import label

    ids, count = label(mask, structure=np.ones((3, 3), dtype=int))
    require(count > 0, "Empty gallery mask")
    # Small isolated pixels can span the image. Keep an unmodified full view
    # available, and center the optional crop on the largest connected component.
    largest = np.bincount(ids.ravel())[1:].argmax() + 1
    y, x = np.nonzero(ids == largest)
    height, width = mask.shape
    side = min(
        1.0, max(0.2, 1.55 * max((x.max() - x.min() + 1) / width, (y.max() - y.min() + 1) / height))
    )

    def origin(v, n):
        return float(np.clip((v.min() + v.max() + 1) / (2 * n) - side / 2, 0.0, 1.0 - side))

    return [origin(x, width), origin(y, height), float(side)]


def build(args, summary=None):
    plan = checked_plan(args.run)
    checks.check_tasks(plan)
    model = ago.model_id(args.model)
    out = args.run / "report"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    boxes = {}
    for t in plan["tasks"]:
        image = output(args.run, t, plan, model, "full")
        if not image:
            continue
        p, d, r = t["product"], t["defect"], t["ref"]
        ref = f"{p}/test/{d}/{r}.png"
        ref_mask = f"{p}/ground_truth/{d}/{r}_mask.png"
        for rel in (ref, ref_mask):
            capture(args.mvtec / rel, out / "assets" / rel, plan["real"][rel])
        for name in ("normal", "target"):
            require(sha(args.run / t[name]) == t[name + "_sha"], t["key"])
        rec = read(generate.artifacts(args.run, t)[2])
        with Image.open(args.run / t["target"]) as im:
            a = np.asarray(im.convert("L")) > 127
        if ref_mask not in boxes:
            with Image.open(out / "assets" / ref_mask) as im:
                boxes[ref_mask] = viewport(np.asarray(im.convert("L")) > 127)
        controls = {k: output(args.run, t, plan, model, k) for k in ("literal", "no-ago")}
        rows.append(
            dict(
                label=p + "/" + d,
                id=f"{t['index']:03d}",
                base=t["bank_id"],
                reference=r,
                mask="../" + t["target"],
                normal="../" + t["normal"],
                ref="assets/" + ref,
                refMask="assets/" + ref_mask,
                full=image,
                crop=viewport(a),
                refCrop=boxes[ref_mask],
                area=round(100 * float(a.mean()), 3),
                tokens=rec["dae_tokens"],
                prompt=rec["text"][2],
                controls=controls,
            )
        )
    require(rows, "No completed pairs")
    # A subsequent preview must not erase the final score panel.
    if summary is None and len(rows) == len(plan["tasks"]) and (out / "summary.json").is_file():
        candidate = read(out / "summary.json")
        if candidate["plan"] == sha(args.run / "plan.json"):
            _, info = checks.verify(args)
            if candidate["set_sha"] == info["set_sha"]:
                summary = candidate
    contact_sheet(rows, out)
    payload = json.dumps(
        dict(rows=rows, total=len(plan["tasks"]), scores=summary),
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    ).replace("<", "\\u003c")
    page = Path(__file__).with_name("gallery.html").read_text(encoding="utf-8")
    with atomic(out / "index.html") as tmp:
        tmp.write_text(page.replace("_RUN_DATA_", payload), encoding="utf-8")
    print(f"{len(rows)}/{len(plan['tasks'])}", (out / "index.html").as_uri(), flush=True)
