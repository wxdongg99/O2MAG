"""Replay real released samples. Keep author-comment interventions outside both training sets."""

import numpy as np
from PIL import Image
import torch

from edit_anomaly_moregpu_fewshot import load_mask_binary, save_output_image
from repro.author import check_inputs, check_outputs, origin, plan_for, target
from repro.common import dump, read, require, sha
from repro.generate import Renderer, STEPS


def compare(left, right, mask=None):
    with Image.open(left) as a, Image.open(right) as b:
        delta = np.abs(
            np.asarray(a.convert("RGB"), np.float32) - np.asarray(b.convert("RGB"), np.float32)
        )
    result = dict(mae=float(delta.mean()), max=int(delta.max()), changed=int((delta > 0).any(2).sum()))
    if mask is not None:
        result.update(inside=float(delta[mask].mean()), outside=float(delta[~mask].mean()))
    return result


def variants(t, counts):
    use = []
    if counts["native"] != counts["intersect"]:
        use.append("intersect")
    if counts["native"][1] == 0:
        use.append("expanded")
    # Always verify the first pair per defect, plus the cache-reuse case and every intervention.
    return (
        ["native", *use]
        if use or t["index"] == 0 or (t["defect"] == "bent" and t["index"] == 1)
        else []
    )


def run(work, mvtec, model, pair, device):
    plan = plan_for(work)
    check_inputs(work, mvtec, plan)
    masks = work / "mask-audit"
    indexed = {
        (r["product"], r["defect"], r["id"]): r["counts"] for r in read(masks / "stats.json")["rows"]
    }
    todo = [t for t in plan["tasks"] if pair is None or t["product"] + "+" + t["defect"] == pair]
    require(todo, "Unknown defect")
    check_outputs(work, todo)
    renderer = Renderer(model, device)
    for t in todo:
        p, d, i, ref = t["product"], t["defect"], t["id"], t["ref"]
        counts = indexed[p, d, i]
        tests = variants(t, counts)
        if not tests:
            continue
        folder = work / "probes" / p / d / str(i)
        require(not (folder / "receipt.json").exists(), f"Probe already exists: {folder}")
        base = work / "inputs/data_agument" / p / f"{i:03d}.png"
        real = mvtec / p / "test" / d / (ref + ".png")
        gt = mvtec / p / "ground_truth" / d / (ref + "_mask.png")
        bank = work / "embed_bank/mvtec" / p / d / (ref + ".pt")
        vec = torch.load(bank, map_location="cpu", weights_only=True)["embed"]
        result = dict(
            product=p,
            defect=d,
            id=i,
            ref=ref,
            bank=sha(bank),
            original=sha(target(work, t)),
            raw_mask=sha(origin(work, t)),
            device=str(device),
            counts=counts,
        )
        if device.startswith("cuda"):
            result["gpu"] = torch.cuda.get_device_name()
        for name in tests:
            path = origin(work, t) if name == "native" else masks / name / p / d / f"{i}.png"
            mask = load_mask_binary(path, "cpu").numpy().astype(bool)
            require(
                [int(mask[:: 512 // s, :: 512 // s].sum()) for s in (512, 64, 32, 16, 8)]
                == counts[name],
                path,
            )
            inputs = dict(ref=t["photo"], ref_mask=t["annotation"], base=t["normal"], mask=sha(path))
            image, rec = renderer.draw(p, d, real, base, gt, path, vec, inputs, literal=True)
            dest = folder / (name + ".png")
            save_output_image(image, dest)
            baseline = target(work, t) if name == "native" else folder / "native.png"
            result[name] = dict(
                sha=sha(dest), tokens=rec["dae_tokens"], delta=compare(dest, baseline, mask)
            )
        if counts["native"][1] == 0:
            # i=49 in the source loop. LocalBlend uses source_history[-1-i], not the clean RGB.
            _, history = renderer.inversion(base, t["normal"])
            require(len(history) == STEPS + 1, "Unexpected inversion length")
            src = renderer.pipe.latent2image(history[-STEPS], return_type="pt")
            dest = folder / "normal_only.png"
            save_output_image(src, dest)
            result["normal_only"] = dict(
                delta=compare(folder / "native.png", dest), original=compare(target(work, t), dest)
            )
        dump(folder / "receipt.json", result)
        print(
            p, d, i, {k: result[k]["delta"] for k in tests + ["normal_only"] if k in result}, flush=True
        )
