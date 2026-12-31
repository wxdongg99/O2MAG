"""Aggregate only complete, verified O2MAG pairs. All downstream summaries use matched seeds."""

import argparse
from collections import Counter
from pathlib import Path
from statistics import mean, stdev

import cv2
import numpy as np
from PIL import Image

from repro.author import COMMIT
from repro.common import atomic, dump, ident, read, require, sha
from repro.diagnostics import table, binary
from repro.metrics import classify, pixel_metrics
from repro.pair_audit import checked
from repro.pair_eval import SEEDS, TASKS, expected_ids, verify_files, verify_predictions
from repro.pair_gallery import page_template, publish, write_data, projection
from repro.pair_inputs import ARMS, COUNT
from repro.pair_quality import exhaustive_kid
from repro.pair_render import lock_inputs, outputs
from repro.pair_study import products, PILOT
from repro.pair_replay import compare


def stats(values):
    require(len(values) == len(SEEDS) and np.isfinite(values).all(), "Expected exactly three seeds")
    return dict(mean=mean(values), sd=stdev(values), values=values)


def comparison(a, b):
    """A delta SD must account for paired draws. Compute on differences, not the marginal SDs."""
    require(set(a) == set(b) == set(SEEDS), "Unmatched seeds")
    return dict(
        ad=stats([a[s] for s in SEEDS]),
        qwen=stats([b[s] for s in SEEDS]),
        delta=stats([b[s] - a[s] for s in SEEDS]),
    )


def aggregate(rows, key, p=None, label=None, scope=PILOT):
    combined = {}
    for arm in ARMS:
        combined[arm] = {}
        for seed in SEEDS:
            found = [
                r
                for r in rows
                if r["seed"] == seed
                and r["arm"] == arm
                and (p is None or r["product"] == p)
                and (label is None or r["label"] == label)
            ]
            require(
                Counter(r["product"] for r in found) == Counter(tuple(scope) if p is None else (p,)),
                key,
            )
            combined[arm][seed] = mean(float(r[key]) for r in found)
    return comparison(combined["ad"], combined["qwen"])


def quality(root, p, d, arm, inputs, groups):
    file = root / "quality" / p / arm / (d + ".json")
    row = checked(file)
    meta = row["config"]
    require((meta["product"], meta["defect"], meta["arm"]) == (p, d, arm), file)
    require(
        meta["inputs"] == ident(inputs) and meta["seed"] == 2025 and meta["vgg_tf32"] is False, file
    )
    require(meta["generation"] == (None if arm == "normal" else ident(groups[arm][d])), file)
    data = file.with_suffix(".npz")
    require(sha(data) == row["features"], data)
    with np.load(data, allow_pickle=False) as f:
        x, y = f["real"], f["generated"]
        k = row["n"]
        require(k == len(inputs["roster"][d]["support"]) and y.shape == (COUNT, 2048), file)
        require(abs(exhaustive_kid(x, y) - row["scores"]["exact_all"]) < 1e-8, data)
        require(abs(exhaustive_kid(x[k:], y) - row["scores"]["exact_heldout"]) < 1e-8, data)
    return row["scores"]


def characterize(root, p, inputs, generated, masks, edits):
    labels = {}
    for d in inputs["roster"]:
        key = f"{p}/{d}"
        info = masks["labels"][key]
        plans = lock_inputs(root, p, d)
        label = {}
        groups = generated["arms"]
        for a in (*ARMS, "normal"):
            scores = quality(root, p, d, a, inputs, groups)
            if a == "normal":
                label[a] = scores
                continue
            changes = []
            for r, t in zip(groups[a][d], plans[a]["rows"], strict=True):
                i = r["id"]
                file, stamp = outputs(root, p, d, i, a)
                x = read(stamp)
                require(
                    ident(x) == r["receipt"] and sha(file) == r["image"] and x["input"] == ident(t),
                    file,
                )
                require(t["base"] == inputs["originals"][i], file)
                pair = plans["qwen" if a == "ad" else "ad"]["rows"][i]
                record = dict(
                    product=p,
                    label=d,
                    arm=a,
                    index=i,
                    seed=t["seed"],
                    ref=t["ref"],
                    same_ref=int(t["ref"] == pair["ref"]),
                    area=t["area"],
                    latent=t["area64"],
                    coverage=projection(binary(root / t["mask"]))[1],
                    image=file.relative_to(root).as_posix(),
                    mask=t["mask"],
                    base=f"normal/{p}/{i:03d}.png",
                    **x["diagnostic"],
                )
                changes.append(record)
                edits.append(record)
            label[a] = dict(
                **scores,
                **info[a],
                grid_coverage_pct=100 * mean(r["coverage"] for r in changes),
                grid_under_half=sum(r["coverage"] < 0.5 for r in changes),
                inside=mean(r["inside"] for r in changes),
                outside_mae=mean(r["outside"] for r in changes),
                median_inside=float(np.median([r["inside"] for r in changes])),
                inside_not_above_outside=sum(r["inside"] <= r["outside"] for r in changes),
            )
        labels[key] = label
    return labels


def verify_fit(root, kit, p, a, task, seed):
    folder = root / "evaluation" / p / task / a / str(seed)
    rec = checked(folder / "verified.json")
    job = rec["job"]
    require(job == read(folder / "job.json") and job["original"] == COMMIT, folder)
    require((job["product"], job["arm"], job["task"], job["seed"]) == (p, a, task, seed), folder)
    require(
        job["kit_sha"] == sha(root / "kits" / p / "kit.json") and job["generated"] == kit["generated"],
        folder,
    )
    require(job["ids"] == expected_ids(kit, task) and job["labels"] == sorted(kit["roster"]), folder)
    require(verify_files(folder, job) == rec["files"], "Stale evaluator output")
    require(verify_predictions(folder, job) == rec["results"], "Scores no longer reproduce")
    return folder, rec


def diagnostics(root, kit, p, a, seed, items, per_class, assays):
    cls, pc = items["classification"]
    loc, pl = items["localization"]
    cs, ls = pc["results"], pl["results"]
    classes = pc["job"]["labels"]
    cls_ids, loc_ids = pc["job"]["ids"], pl["job"]["ids"]
    with np.load(cls / "selected.npz", allow_pickle=False) as predicted:
        c = classify(predicted["truth"], predicted["logits"])
        require(
            cs["selected"]["total"] == len(cls_ids) and c["correct"] == cs["selected"]["correct"],
            "Classification denominator or vote count changed",
        )
        votes = [classes[k] for k in predicted["logits"].argmax(-1)]
        for row, actual, pred in zip(cls_ids, predicted["truth"], votes, strict=True):
            require(classes[actual] == Path(row).parent.name, row)
            assays[row][a]["votes"].append(pred)
    with np.load(loc / "selected.npz", allow_pickle=False) as predicted:
        for row, score, gt, y in zip(
            loc_ids, predicted["scores"], predicted["masks"], predicted["maps"], strict=True
        ):
            item = assays[row]
            if "gt" not in item:
                item["gt"] = gt
            require(np.array_equal(item["gt"], gt), f"Ground truth drifted for {row}")
            item[a]["scores"].append(float(score))
            item[a]["maps"].append(y)
        for j, d in enumerate(classes):
            include = [Path(s).parent.name in (d, "good") for s in loc_ids]
            sub = pixel_metrics(
                predicted["masks"][include].astype(np.uint8).astype(bool), predicted["maps"][include]
            )
            n = len(kit["roster"][d]["test"])
            correct = c["confusion"][j][j]
            require(sum(c["confusion"][j]) == n, d)
            per_class.append(
                dict(
                    product=p,
                    label=d,
                    arm=a,
                    seed=seed,
                    images=n,
                    correct=correct,
                    recall=100 * correct / n,
                    **{k: v * 100 for k, v in sub.items()},
                )
            )
    return dict(
        product=p,
        arm=a,
        seed=seed,
        cls_epoch=cs["best_epoch"],
        top1=100 * c["accuracy"],
        correct=c["correct"],
        total=len(cls_ids),
        macro_recall=100 * c["macro_recall"],
        final_top1=100 * cs["final"]["accuracy"],
        late_top1=100 * mean(row["accuracy"] for row in cs["curve"][-10:]),
        loc_epoch=ls["best_epoch"],
        **{k: 100 * v for k, v in ls["selected"].items()},
        final_ap_p=100 * ls["final"]["ap_p"],
        final_pro_p=100 * ls["final"]["pro_p"],
    )


def export_test(root, mvtec, kit, assays):
    from matplotlib import colormaps

    ramp = colormaps["inferno"]
    views = []
    for key, row in assays.items():
        p, _, label, name = key.split("/")
        require(sha(mvtec / key) == kit["real"][key], key)
        photo = cv2.imread(str(mvtec / key), cv2.IMREAD_COLOR)
        photo = cv2.resize(photo, (256, 256))[:, :, ::-1]
        gt = row["gt"]
        if label == "good":
            require(not gt.any(), key)
        else:
            path = f"{p}/ground_truth/{label}/{Path(name).stem}_mask.png"
            require(sha(mvtec / path) == kit["real"][path], path)
            expected = cv2.resize(cv2.imread(str(mvtec / path), cv2.IMREAD_GRAYSCALE), (256, 256))
            require(np.array_equal(np.rint(gt * 255).astype(np.uint8), expected), key)
        folder = Path("test") / p / label / Path(name).stem
        files = dict(photo=photo, gt=np.rint(gt * 255).astype("uint8"))
        result = dict(id=key, folder=folder.as_posix())
        for a in ARMS:
            values = row[a]
            require(len(values["votes"]) == (0 if label == "good" else len(SEEDS)), key)
            require(len(values["maps"]) == len(SEEDS), key)
            result[a] = dict(votes=values["votes"], scores=values["scores"])
            # Same fixed 0..1 color scale for both arms and all seeds.
            maps = [np.mean(values["maps"], axis=0), *values["maps"]]
            for tag, x in zip(("avg", *SEEDS), maps, strict=True):
                files[f"{a}-{tag}"] = ramp(x, bytes=True)[:, :, :3]
        for tag, image in files.items():
            with atomic(root / "review" / folder / (tag + ".png")) as tmp:
                Image.fromarray(image).save(tmp)
        views.append(result)
    return views


def confusion_rows(samples, rows, scope=PILOT):
    """Count labels for each trained model separately. Exclude normal detector-only cases."""
    output = []
    for p in scope:
        photos = [
            s
            for s in samples
            if s["id"].startswith(p + "/test/") and Path(s["id"]).parent.name != "good"
        ]
        names = [Path(s["id"]).parent.name for s in photos]
        labels = sorted(set(names))
        require(photos and len(set(s["id"] for s in photos)) == len(photos), p)
        for a in ARMS:
            for j, seed in enumerate(SEEDS):
                correct = [r for r in rows if (r["product"], r["arm"], r["seed"]) == (p, a, seed)]
                counts = Counter(
                    (truth, s[a]["votes"][j]) for truth, s in zip(names, photos, strict=True)
                )
                require(set(y for x, y in counts) <= set(labels), p)
                hits = sum(counts[x, x] for x in labels)
                require(
                    len(correct) == 1
                    and (correct[0]["total"], correct[0]["correct"]) == (len(photos), hits),
                    "Confusion matrix differs from the selected checkpoint",
                )
                for x in labels:
                    for y in labels:
                        output.append(
                            dict(
                                product=p,
                                arm=a,
                                seed=seed,
                                truth=x,
                                predicted=y,
                                count=counts[x, y],
                                total=names.count(x),
                            )
                        )
    return output


def summarize(root, mvtec):
    masks = checked(root / "checks/mask-analysis.json")
    providers = checked(root / "checks/candidate-sources.json")
    samples, edit_rows, rows, classes, images, checks = [], [], [], [], {}, {}
    scope = products(root)
    replay = []
    for product in scope:
        replay.extend(compare(root, [product], 0, allow_roundoff=product not in PILOT))
    require(
        {(r["product"] + "/" + r["defect"], r["method"]) for r in replay}
        == {(key, a) for key in masks["labels"] for a in ARMS}
        and all(r["index"] == 0 for r in replay),
        "Missing native cross-check",
    )
    require(set(providers["groups"]) == set(masks["labels"]), "Different candidate rosters")
    table(root / "review/replay-errors.csv", replay)
    for p in scope:
        inputs = checked(root / "checks" / f"{p}-inputs.json")
        require(masks["inputs"][p] == ident(inputs), p)
        ready = root / "checks" / f"{p}-generated.json"
        generated = checked(ready)
        kit = checked(root / "kits" / p / "kit.json")
        require(
            generated["inputs"] == sha(root / "checks" / f"{p}-inputs.json")
            and generated["count"] == COUNT,
            p,
        )
        require(kit["generated"] == sha(ready) and kit["arms"] == generated["arms"], p)
        require(kit["roster"] == inputs["roster"] and kit["real"] == inputs["real"], p)
        info = characterize(root, p, inputs, generated, masks, edit_rows)
        images.update(info)
        assays = {
            s: {a: dict(maps=[], scores=[], votes=[]) for a in ARMS}
            for s in expected_ids(kit, "localization")
        }
        for seed in SEEDS:
            for a in ARMS:
                print("Rechecking", p, seed, a, flush=True)
                runs = {task: verify_fit(root, kit, p, a, task, seed) for task in TASKS}
                for task, (folder, entry) in runs.items():
                    checks[folder.relative_to(root).as_posix()] = ident(entry)
                rows.append(diagnostics(root, kit, p, a, seed, runs, classes, assays))
        samples += export_test(root, mvtec, kit, assays)
    require(len(rows) == len(scope) * len(ARMS) * len(SEEDS), "Incomplete fits")
    require(len(edit_rows) == COUNT * len(ARMS) * len(images), "Missing image statistics")
    require(len(checks) == len(rows) * len(TASKS), "Duplicate fit")
    metrics = (
        "top1",
        "macro_recall",
        "final_top1",
        "late_top1",
        "auroc_i",
        "ap_i",
        "f1_i",
        "auroc_p",
        "ap_p",
        "f1_p",
        "pro_p",
        "final_ap_p",
        "final_pro_p",
    )
    summary = {
        p or "mean": {name: aggregate(rows, name, p, scope=scope) for name in metrics}
        for p in (*scope, None)
    }
    multiclass = tuple(p for p in scope if sum(k.startswith(p + "/") for k in images) > 1)
    if multiclass and multiclass != scope:
        without_one = [row for row in rows if row["product"] in multiclass]
        summary["multiclass"] = {k: aggregate(without_one, k, scope=multiclass) for k in metrics}
    labels = []
    for key, details in images.items():
        p, d = key.split("/")
        for a in ARMS:
            current = details[a]
            current["recall"] = aggregate(classes, "recall", p, d)[a]
            current["ap_p"] = aggregate(classes, "ap_p", p, d)[a]
            labels.append(
                dict(
                    product=p,
                    defect=d,
                    arm=a,
                    **{
                        name: item
                        for name, item in current.items()
                        if not isinstance(item, (list, dict))
                    },
                    recall=current["recall"]["mean"],
                    recall_sd=current["recall"]["sd"],
                    ap_p=current["ap_p"]["mean"],
                    ap_p_sd=current["ap_p"]["sd"],
                )
            )
    dest = root / "review"
    table(dest / "per-seed.csv", rows)
    table(dest / "per-label-per-seed.csv", classes)
    table(dest / "per-label.csv", labels)
    table(dest / "generated.csv", edit_rows)
    vote_rows = [
        dict(
            id=s["id"],
            arm=a,
            seed=k,
            actual=Path(s["id"]).parent.name,
            predicted=s[a]["votes"][j] if s[a]["votes"] else "",
            detection_score=s[a]["scores"][j],
        )
        for s in samples
        for a in ARMS
        for j, k in enumerate(SEEDS)
    ]
    table(dest / "holdout.csv", vote_rows)
    confusion = confusion_rows(samples, rows, scope)
    table(dest / "confusion.csv", confusion)
    proof = dict(
        upstream=COMMIT,
        source=ident(providers),
        replays=len(replay),
        identical=sum(r["png_identical"] for r in replay),
        fits=checks,
        samples=len(samples),
        pairs=len(edit_rows) // 2,
    )
    return dict(
        products=list(scope),
        multiclass=list(multiclass),
        replay=replay,
        confusion=confusion,
        proof=proof,
        summary=summary,
        images=images,
        by_seed=rows,
        samples=samples,
        labels=classes,
        seeds=list(SEEDS),
    )


def render(root, data):
    dest = root / "review"
    dump(dest / "summary.json", data)
    write_data(dest / "scores.js", "scores", data)
    template = page_template("pair_results.html")
    with atomic(dest / "results.html") as tmp:
        tmp.write_text(template, encoding="utf8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--mvtec", type=Path, required=True)
    args = ap.parse_args()
    results = summarize(args.run, args.mvtec)
    render(args.run, results)
    publish(args.run, args.mvtec, 8)
    print("Verified", len(results["proof"]["fits"]), "fits", args.run / "review/results.html")
