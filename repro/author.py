"""Run pinned, unmodified O2MAG programs in an isolated workspace."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from repro.common import ROOT, dump, ident, read, require, setup, sha
from repro.data import mask_ok, split

COMMIT = "ff4d67827d6a0baf019de0d549b63f5ebf20aa61"
DIGEST = "cb6200ec128b36a2f9b6e30f7ae6fb2b7eeb0a3ed6a73f9937e2467cdb5984af"


def snapshot(work):
    source = work / "source"
    if not source.exists():
        work.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=work) as tmp:
            with subprocess.Popen(
                ["git", "archive", COMMIT], cwd=ROOT, stdout=subprocess.PIPE
            ) as stream:
                subprocess.run(["tar", "xf", "-", "-C", tmp], stdin=stream.stdout, check=True)
                require(stream.wait() == 0, "Missing upstream commit. Use a full git clone.")
            Path(tmp).rename(source)
    files = {
        p.relative_to(source).as_posix(): sha(p)
        for p in source.rglob("*")
        if p.is_file() and p.suffix in (".py", ".ipynb", ".pt", ".txt", ".yml", ".md")
    }
    require(ident(files) == DIGEST, "Source / reference weights differ from ff4d678")
    return source.resolve()


def execute(source, cwd, script, *args, visible=None):
    # Pin sys.path to the archived tree. Never import the working copy's attention hooks.
    cmd = [sys.executable, "-Bu", str(source / script), *map(str, args)]
    print("Running", cmd, "in", cwd, flush=True)
    env = dict(os.environ, PYTHONPATH=str(source), PYTHONDONTWRITEBYTECODE="1")
    if visible is not None:
        env["CUDA_VISIBLE_DEVICES"] = visible
    subprocess.run(cmd, cwd=cwd, env=env, check=True)


def augment(source, work, mvtec):
    folder = work / "aug"
    folder.mkdir(parents=True, exist_ok=True)
    require(not (folder / "data_agument").exists(), "Augmentation folder already exists")
    (folder / "mvtec_data").symlink_to(mvtec, target_is_directory=True)
    execute(source, folder, "img_augment.py")


def original_ids(mvtec, masks, p, parts, n):
    """Pre-generation feasibility only. No generated images or downstream scores exist yet."""
    import numpy as np
    from triag.mask_select import best_mvtec_mask_for_gen

    end = len(list((mvtec / p / "train/good").glob("*.png")))
    ids = sorted(
        set.intersection(
            *[
                {
                    int(f.stem)
                    for f in (masks / p / d).glob("*.jpg")
                    if f.stem.isdecimal() and int(f.stem) < 1000
                }
                for d in parts
            ]
        )
    )
    ids = [i for i in ids if all(mask_ok(masks / p / d / f"{i}.jpg") for d in parts)]
    chosen = {}
    rejected = []
    for pool, size in (
        ([i for i in ids if i < end], n // 2),
        ([i for i in ids if i >= end], n - n // 2),
    ):
        require(len(pool) >= size, f"Need more normal or augmented IDs for {p}")
        # Keep the author's exact search, including its ceil boundary. If it picks a held-out
        # reference, omit that whole ID for every label and record why. Never remap its label.
        for target in np.linspace(pool[0], pool[-1], size):
            for i in sorted(set(pool) - set(chosen), key=lambda i: (abs(i - target), i)):
                candidates = {}
                for d in sorted(parts, key=lambda d: not bool(parts[d]["extra_ceil"])):
                    match, _ = best_mvtec_mask_for_gen(
                        str(masks / p / d / f"{i}.jpg"),
                        mvtec / p / "ground_truth" / d,
                        size_ratio_min=0.7,
                        return_basename=True,
                    )
                    ref = match[:3]
                    if ref + ".png" not in parts[d]["support"]:
                        rejected.append(dict(id=i, defect=d, ref=ref))
                        break
                    candidates[d] = ref
                if len(candidates) == len(parts):
                    chosen[i] = candidates
                    break
                pool.remove(i)
            else:
                raise ValueError(f"Not enough safe matched IDs for {p}")
    return chosen, rejected


def prepare(source, work, mvtec, masks, products, n):
    import cv2

    cv2.setNumThreads(1)
    require(n >= 10, "Unmodified compute-kid.py samples up to 10 different images per defect")
    sys.path.insert(0, str(source))
    from triag import mask_select

    require(Path(mask_select.__file__).resolve().is_relative_to(source), "Wrong matcher import")
    roster = split(mvtec, products)
    dest = work / "inputs"
    require(not dest.exists(), dest)
    tasks = []
    excluded = {}
    with TemporaryDirectory(dir=work) as tmp:
        stage = Path(tmp)
        for p, parts in roster.items():
            location = work / "aug" / "data_agument" / p
            require(
                len(list(location.glob("*.png"))) == 1000, f"Run original augmentation first for {p}"
            )
            chosen, excluded[p] = original_ids(mvtec, masks, p, parts, n)
            print("locked", p, sorted(chosen), "excluded", len(excluded[p]), flush=True)
            good = stage / "data_agument" / p
            good.mkdir(parents=True)
            for i in sorted(chosen):
                shutil.copyfile(location / f"{i:03d}.png", good / f"{i:03d}.png")
            for d in parts:
                bank = stage / "generated_mask" / p / d
                bank.mkdir(parents=True)
                (stage / f"{p}+{d}.txt").write_text(f"{p}+{d}\n")
                for index, i in enumerate(sorted(chosen)):
                    mask = bank / f"{i}.jpg"
                    ref = chosen[i][d]
                    shutil.copyfile(masks / p / d / mask.name, mask)
                    tasks.append(
                        dict(
                            product=p,
                            defect=d,
                            index=index,
                            id=i,
                            ref=ref,
                            normal=sha(good / f"{i:03d}.png"),
                            mask=sha(mask),
                            photo=sha(mvtec / p / "test" / d / f"{ref}.png"),
                            annotation=sha(mvtec / p / "ground_truth" / d / f"{ref}_mask.png"),
                        )
                    )
        dump(
            stage / "plan.json",
            dict(
                upstream=COMMIT, source=DIGEST, roster=roster, count=n, tasks=tasks, excluded=excluded
            ),
        )
        (stage / "plan.sha256").write_text(sha(stage / "plan.json") + "\n")
        stage.rename(dest)
    print("Prepared", len(tasks), "pairs", flush=True)


def plan_for(work):
    path = work / "inputs/plan.json"
    require(sha(path) == path.with_suffix(".sha256").read_text().strip(), "Inputs changed")
    plan = read(path)
    require(plan["source"] == DIGEST and plan["upstream"] == COMMIT, "Wrong source")
    return plan


def target(work, t):
    return work / "raw" / t["product"] / t["defect"] / f"{t['id']:03d}_{t['ref']}_triag.png"


def origin(work, t):
    return work / "inputs/generated_mask" / t["product"] / t["defect"] / f"{t['id']}.jpg"


def check_inputs(work, mvtec, plan):
    require(plan["roster"] == split(mvtec, plan["roster"]), "Wrong reference/test split")
    for t in plan["tasks"]:
        p, d, r = t["product"], t["defect"], t["ref"]
        require(r + ".png" in plan["roster"][p][d]["support"], "Reference overlaps test")
        required = {
            "mask": origin(work, t),
            "normal": work / "inputs/data_agument" / p / f"{t['id']:03d}.png",
            "photo": mvtec / p / "test" / d / f"{r}.png",
            "annotation": mvtec / p / "ground_truth" / d / f"{r}_mask.png",
        }
        for k, f in required.items():
            require(sha(f) == t[k], f)


def generate(source, work, mvtec, model, pair, devices):
    from repro.common import lease

    plan = plan_for(work)
    check_inputs(work, mvtec, plan)
    entries = sorted(f"{p}+{d}" for p, labels in plan["roster"].items() for d in labels)
    require(pair is None or pair in entries, "Use product+defect from the active plan")
    cache = work / "embed_bank/mvtec"
    with lease(work / "locks/initial-bank.lock", wait=True):
        if not cache.exists():
            shutil.copytree(source / "embed_bank/mvtec", cache)
    if "," not in devices:
        devices += ","
    for name in [pair] if pair else entries:
        p, d = name.split("+")
        jobs = [t for t in plan["tasks"] if (t["product"], t["defect"]) == (p, d)]
        with lease(work / "locks" / (name + ".lock")) as owned:
            require(owned, "A worker is already processing this pair")
            if all(target(work, t).is_file() for t in jobs):
                check_outputs(work, jobs)
                print("Validated existing", name)
                continue
            require(not any(target(work, t).exists() for t in jobs), f"Partial outputs for {name}")
            require(
                (work / "inputs" / (name + ".txt")).read_text().strip() == name, "Changed pair file"
            )
            execute(
                source,
                work,
                "edit_anomaly_moregpu_fewshot.py",
                "--root",
                mvtec,
                "--normal_path",
                work / "inputs/data_agument",
                "--sourece_image_mask",
                work / "inputs/generated_mask",
                "--embedding_file",
                cache,
                "--outputs_path",
                work / "raw",
                "--pairs-file",
                work / "inputs" / (name + ".txt"),
                "--devices",
                devices,
                "--model-path",
                model,
            )
            check_outputs(work, jobs)


def check_outputs(work, tasks):
    from PIL import Image
    import torch

    files = {}
    embeddings = {}
    for t in tasks:
        f = target(work, t)
        p, d, r = t["product"], t["defect"], t["ref"]
        overlay = work / "raw_overlay" / p / d / f"{t['id']:03d}.png"
        for path in (f, overlay):
            with Image.open(path) as im:
                require(im.format == "PNG" and (path != f or im.size == (512, 512)), path)
                im.verify()
        bank = work / "embed_bank/mvtec" / p / d / f"{r}.pt"
        key = bank.relative_to(work).as_posix()
        if key not in embeddings:
            e = torch.load(bank, map_location="cpu", weights_only=True)["embed"]
            require(tuple(e.shape) == (1, 77, 768) and torch.isfinite(e).all().item(), bank)
            embeddings[key] = sha(bank)
        files[f.relative_to(work).as_posix()] = sha(f)
    require(len(files) == len(tasks), "Task collision")
    return dict(images=files, embeddings=embeddings)


def verify(work, mvtec):
    plan = plan_for(work)
    check_inputs(work, mvtec, plan)
    result = check_outputs(work, plan["tasks"])
    require(
        set(result["images"])
        == {f.relative_to(work).as_posix() for f in (work / "raw").glob("*/*/*.png")},
        "Unexpected extra output",
    )
    result.update(commit=COMMIT, inputs=sha(work / "inputs/plan.json"))
    dest = work / "native.json"
    if dest.exists():
        require(read(dest) == result, "Changed native output")
    else:
        dump(dest, result)
    print(
        "Verified original batch", len(result["images"]), "pairs,", len(result["embeddings"]), "vectors"
    )
    return plan


def link(path, src):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.symlink_to(os.path.relpath(src, path.parent))


def pack(work, mvtec):
    """Expose the same PNG through all three incompatible upstream naming conventions."""
    from PIL import Image
    import numpy as np

    plan = verify(work, mvtec)
    dest = work / "views"
    require(not dest.exists(), "Views already exist")
    with TemporaryDirectory(dir=work) as tmp:
        folder = Path(tmp)
        for t in plan["tasks"]:
            p, d, i = t["product"], t["defect"], t["index"]
            base = folder / "training" / p / d
            f = target(work, t)
            link(folder / "kid" / p / d / f.name, f)
            link(base / "image" / f"{i}.jpg", f)  # PIL detects the original PNG by header
            link(base / "image" / f"{i:03d}_{t['ref']}_triag.png", f)
            # Exactly the binary 512x512 mask used by load_mask_binary. Align before joint crops.
            with Image.open(origin(work, t)) as opened:
                mask = (
                    np.asarray(opened.convert("L").resize((512, 512), Image.Resampling.NEAREST)) > 127
                )
            binary = folder / "binary" / p / d / f"{i}.png"
            binary.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(mask.astype("uint8") * 255).save(binary)
            link(base / "mask" / f"{i}.jpg", binary)
        folder.rename(dest)
    verify_views(work, plan)
    print("Built native KID, ResNet and U-Net file views", dest)


def verify_views(work, plan):
    from PIL import Image
    import numpy as np

    root = work / "views"
    for t in plan["tasks"]:
        p, d, i = t["product"], t["defect"], t["index"]
        base = root / "training" / p / d
        f = target(work, t)
        require(
            (root / "kid" / p / d / f.name).samefile(f)
            and (base / "image" / f"{i}.jpg").samefile(f)
            and (base / "image" / f"{i:03d}_{t['ref']}_triag.png").samefile(f),
            f,
        )
        with Image.open(base / "mask" / f"{i}.jpg") as actual, Image.open(origin(work, t)) as raw:
            expected = np.asarray(raw.convert("L").resize((512, 512), Image.Resampling.NEAREST)) > 127
            require(
                np.array_equal(np.asarray(actual), expected.astype("uint8") * 255),
                f"Misaligned mask {f}",
            )
    for p, labels in plan["roster"].items():
        for d in labels:
            for path in (root / "kid" / p / d, root / "training" / p / d / "mask"):
                require(len(list(path.iterdir())) == plan["count"], f"Wrong number of inputs in {path}")


def test_order(mvtec, p, roster):
    # test-localization.py names files by batch index; use the launch filesystem's order.
    names = []
    for label in os.listdir(mvtec / p / "test"):
        files = sorted(os.listdir(mvtec / p / "test" / label), key=lambda x: int(x[:3]))
        if label != "good":
            files = files[len(files) // 3 :]
            require(files == roster[label]["test"], "Wrong test membership")
        names.extend(f"{p}/test/{label}/{f}" for f in files)
    return names


def evaluate(source, work, mvtec, task, p, portable):
    """The original test script clears ./result. Each invocation gets its own fresh cwd."""
    import torch
    from repro.checks import pretrained

    plan = verify(work, mvtec)
    require(p in plan["roster"], f"Unknown product {p}")
    verify_views(work, plan)
    data = work / "views/training"
    require(data.is_dir(), "Prepare file views with pack")
    out = work / "evaluation" / (task if task == "kid" else f"{task}-{p}")
    require(not out.exists(), "Use a new output location. Upstream test-localization deletes ./result.")
    base = ["--mvtec_path", mvtec, "--sample_name", p]
    weights = out / "weights"
    if task == "kid":
        pretrained("inception_v3_google-0cc3c7bd.pth")
        out.mkdir(parents=True)
        execute(
            source,
            out,
            "eval/compute-kid.py",
            "--real_path",
            mvtec,
            "--generated_path",
            work / "views/kid",
        )
        return
    if task == "classification":
        pretrained("resnet34-b627a593.pth")
        base.extend(["--generated_data_path", data, "--checkpoint_path", weights])
        order = os.listdir(data / p)
        require(set(order) == set(plan["roster"][p]), "Unexpected class names")
        out.mkdir(parents=True)
        dump(out / "class_order.json", order)
        execute(source, out, "eval/train-classification.py", *base)
        require(order == os.listdir(data / p), "Classification label order changed")
        execute(source, out, "eval/test-classification.py", *base)
    else:
        require(
            portable or torch.cuda.device_count() >= 7,
            "Original training uses cuda:6. Use --portable-device on a smaller machine.",
        )
        out.mkdir(parents=True)
        names = test_order(mvtec, p, plan["roster"][p])
        dump(out / "evaluation-order.json", names)
        script = source / "eval/train-localization.py"
        if portable:
            # Only the device index changes. Use a private copy beside the original unet_utils.
            tree = out / "portable"
            shutil.copytree(source / "eval", tree, ignore=shutil.ignore_patterns("__pycache__"))
            script = tree / script.name
            text = script.read_text()
            require(text.count('"cuda:6"') == 1, script)
            script.write_text(text.replace('"cuda:6"', '"cuda:0"'))
        execute(
            source,
            out,
            script,
            *base,
            "--generated_data_path",
            data,
            "--mask_root",
            work / "inputs/generated_mask",
            "--save_path",
            weights,
            "--gpu_id",
            "0" if portable else "6",
        )
        require((weights / (p + ".pckl")).is_file(), "Missing selected U-Net")
        execute(
            source,
            out,
            "eval/test-localization.py",
            *base,
            "--checkpoint_path",
            weights,
            "--gpu_id",
            "0",
            visible=None
            if portable
            else os.environ.get("CUDA_VISIBLE_DEVICES", "0,1,2,3,4,5,6").split(",")[6],
        )
        require((out / "result.csv").is_file(), "Missing native scores")
        require(names == test_order(mvtec, p, plan["roster"][p]), "Test file enumeration changed")
        require(len(list((out / "result").glob("*_mask.jpg"))) == len(names), "Incomplete test images")


def main(argv):
    setup()
    ap = argparse.ArgumentParser(prog="tools/reproduce author", description=__doc__)
    ap.add_argument(
        "stage",
        choices=(
            "source",
            "augment",
            "prepare",
            "batch",
            "verify",
            "pack",
            "kid",
            "classification",
            "localization",
            "notebook",
            "ui",
            "attention",
            "masks",
            "probe",
            "review",
        ),
    )
    ap.add_argument("--run", type=Path)
    ap.add_argument("--products", nargs="+", default=["bottle", "grid"])
    ap.add_argument("--count", type=int, default=12)
    ap.add_argument("--pair", help="one preselected product+defect")
    ap.add_argument("--devices", default="cuda:0,")
    ap.add_argument("--smoke", action="store_true", help="ui only: test example 1, then close")
    ap.add_argument("--portable-device", action="store_true")
    for name in ("mvtec", "model", "masks", "foreground"):
        ap.add_argument("--" + name, type=Path)
    args = ap.parse_args(argv)
    config = read(ROOT / "paths.local.json") if (ROOT / "paths.local.json").exists() else {}

    def path(k):
        value = getattr(args, k, None) or os.environ.get("O2MAG_" + k.upper())
        return (
            Path(value).expanduser().absolute()
            if value
            else (ROOT / config.get(k, "outputs" if k == "output" else k)).absolute()
        )

    work = (args.run or path("output") / "author").absolute()
    require(
        args.stage != "prepare" or len(args.products) == len(set(args.products)), "Duplicate product"
    )
    source = snapshot(work)
    stage = args.stage
    print(COMMIT, source, flush=True)
    require(stage == "ui" or not args.smoke, "Use --smoke only with ui")
    if stage == "source":
        return
    if stage == "augment":
        return augment(source, work, path("mvtec"))
    if stage == "prepare":
        return prepare(source, work, path("mvtec"), path("masks"), args.products, args.count)
    if stage == "batch":
        return generate(source, work, path("mvtec"), path("model"), args.pair, args.devices)
    if stage == "review":
        from repro.author_view import view

        return view(work, path("mvtec"))
    if stage == "probe":
        from repro.author_probe import run

        return run(work, path("mvtec"), path("model"), args.pair, args.devices.split(",")[0])
    if stage == "masks":
        from repro.author_masks import run

        return run(source, work, path("mvtec"), path("foreground"))
    if stage == "ui":
        python = work / "ui-env/bin/python"
        require(python.exists(), "Set up the isolated Gradio environment in docs/AUTHOR_PROTOCOL_zh.md")
        cmd = [
            str(python),
            "-Bu",
            "-m",
            "repro.author_ui",
            "--run",
            str(work),
            "--model",
            str(path("model")),
        ]
        if args.smoke:
            cmd.append("--smoke")
        return subprocess.run(cmd, cwd=ROOT, check=True)
    if stage in ("notebook", "attention"):
        extra = []
        if stage == "attention":
            normal = work / "aug/data_agument/hazelnut/400.png"
            if not normal.is_file():
                normal = work / "attention_inputs/400.png"
            extra = ["--normal", normal, "--mask", path("masks") / "hazelnut/crack/1.jpg"]
        return execute(
            source,
            work,
            ROOT / "repro" / f"author_{stage}.py",
            "--source",
            source,
            "--out",
            work / stage,
            "--model",
            path("model"),
            *extra,
        )
    if stage in ("verify", "pack"):
        return (verify if stage == "verify" else pack)(work, path("mvtec"))
    for product in args.products[:1] if stage == "kid" else args.products:
        evaluate(source, work, path("mvtec"), stage, product, args.portable_device)
