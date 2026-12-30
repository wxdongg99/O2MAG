"""Private, offline viewer for the pinned implementation and entry-specific diagnostics."""

import json
from pathlib import Path
import shutil

from repro.author import check_inputs, check_outputs, origin, plan_for, target
from repro.common import atomic, read, require, sha


def predictions(work, mvtec, plan):
    """Read untouched evaluation strips. Validate that the right half shows the expected annotation."""
    import cv2
    import numpy as np
    from PIL import Image

    groups = {}
    for p, parts in plan["roster"].items():
        folder = work / "evaluation" / f"localization-{p}"
        if not (folder / "result.csv").exists():
            continue
        order = read(folder / "evaluation-order.json")
        expected = {
            f"{p}/test/{label}/{name}" for label, part in parts.items() for name in part["test"]
        }
        expected.update(f"{p}/test/good/{f.name}" for f in (mvtec / p / "test/good").glob("*.png"))
        require(set(order) == expected and len(order) == len(expected), "Changed test membership")
        for idx, name in enumerate(order):
            label = Path(name).parent.name
            file = folder / "result" / f"{p}_{idx}_mask.jpg"
            with Image.open(file) as image:
                require(image.size == (512, 256), file)
                actual = np.asarray(image.convert("L"))[:, 256:] > 127
            if label == "good":
                require(not actual.any(), name)
            else:
                gt = mvtec / p / "ground_truth" / label / (Path(name).stem + "_mask.png")
                target = cv2.resize(cv2.imread(str(gt), cv2.IMREAD_GRAYSCALE), (256, 256)) > 127
                # The upstream output strip is a JPEG. Ignore small edge quantization differences.
                require(
                    (actual & target).sum() >= 0.90 * (actual | target).sum(),
                    f"Mislabeled overlay {name}",
                )
            groups.setdefault(p + "/" + label, []).append(
                dict(name=Path(name).name, path=file.relative_to(work).as_posix())
            )
    return groups


def view(work, mvtec):
    from repro.gallery import viewport
    from repro.diagnostics import binary

    plan = plan_for(work)
    check_inputs(work, mvtec, plan)
    rows = []
    present = []
    for t in plan["tasks"]:
        p, d, r, i = t["product"], t["defect"], t["ref"], t["id"]
        f = target(work, t)
        if not f.is_file():
            continue
        present.append(t)
        destination = work / "references" / p / d
        destination.mkdir(parents=True, exist_ok=True)
        for path, key in [
            (mvtec / p / "test" / d / (r + ".png"), "photo"),
            (mvtec / p / "ground_truth" / d / (r + "_mask.png"), "annotation"),
        ]:
            out = destination / path.name
            if not out.exists():
                shutil.copyfile(path, out)
            require(sha(out) == t[key], out)
        e = dict(
            category=p + "/" + d,
            id=i,
            ref=r,
            full=f.relative_to(work).as_posix(),
            mask=origin(work, t).relative_to(work).as_posix(),
            base=f"inputs/data_agument/{p}/{i:03d}.png",
            reference=f"references/{p}/{d}/{r}.png",
            gt=f"references/{p}/{d}/{r}_mask.png",
            overlay=f"raw_overlay/{p}/{d}/{i:03d}.png",
        )
        e["box"] = viewport(binary(work / e["mask"], 512))
        e["refBox"] = viewport(binary(work / e["gt"], 512))
        probe = work / "probes" / p / d / str(i)
        if (probe / "receipt.json").is_file():
            record = read(probe / "receipt.json")
            require(record["original"] == sha(f) and record["raw_mask"] == t["mask"], probe)
            e["parity"] = record["native"]["delta"]
            if "normal_only" in record:
                e["normalDiff"] = record["normal_only"]["original"]["max"]
                e["expandedChange"] = record["expanded"]["delta"]["inside"]
            for key in ("intersect", "expanded", "normal_only"):
                if key not in record:
                    continue
                name = probe / (key + ".png")
                require(
                    name.is_file() and (key == "normal_only" or record[key]["sha"] == sha(name)), name
                )
                e[key] = name.relative_to(work).as_posix()
        rows.append(e)
    require(rows, "No native outputs")
    check_outputs(work, present)
    counts = work / "mask-audit/stats.json"
    if counts.exists():
        coverage = {
            (r["product"] + "/" + r["defect"], r["id"]): r["counts"] for r in read(counts)["rows"]
        }
        for row in rows:
            row["counts"] = coverage[row["category"], row["id"]]

    def optional(name):
        path = work / name / "receipt.json"
        return read(path) if path.is_file() else None

    report = dict(
        rows=rows,
        total=len(plan["tasks"]),
        commit=plan["upstream"],
        ui=optional("ui"),
        notebook=optional("notebook"),
        attention=optional("attention"),
        test=predictions(work, mvtec, plan),
    )
    text = Path(__file__).with_name("author_view.html").read_text()
    data = json.dumps(report, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    with atomic(work / "index.html") as out:
        out.write_text(text.replace("_NATIVE_REPORT_", data))
    print(len(rows), "of", len(plan["tasks"]), (work / "index.html").as_uri())
