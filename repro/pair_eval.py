"""Run the pinned author evaluators, one isolated workspace per method, product, seed and task."""

import argparse
import csv
import os
from pathlib import Path
import re
import runpy
import subprocess
import sys
from types import SimpleNamespace

import numpy as np

from repro.author import COMMIT, link, snapshot
from repro.common import ROOT, dump, fix_seed, ident, read, require, setup, sha
from repro.data import pairs, split
from repro.pair_audit import checked, once
from repro.pair_inputs import COUNT, ARMS
from repro.pair_render import outputs

SEEDS = (0, 1, 7)
TASKS = ("classification", "localization")
FIELDS = ("auroc_i", "ap_i", "f1_i", "auroc_p", "ap_p", "f1_p", "pro_p")
SCORE_KEYS = ("auroc_i", "auroc_p", "ap_p", "pro_p")


def file_in_kit(base, d, row):
    i = row["id"]
    return (
        base / d / "image" / f"{i:03d}_{row['ref']}_triag.png",
        base / d / "image" / f"{i}.jpg",
        base / d / "mask" / f"{i}.jpg",
    )


def pack(run, product, dest):
    """A movable, self-contained input tree. The .jpg aliases point to actual lossless PNGs."""
    before = run / "checks" / f"{product}-inputs.json"
    after = run / "checks" / f"{product}-generated.json"
    inputs, out = checked(before), checked(after)
    require(out["inputs"] == sha(before) and out["original"] == COMMIT and out["count"] == COUNT, after)
    require(inputs["product"] == out["product"] == product and set(out["arms"]) == set(ARMS), product)
    for arm, groups in out["arms"].items():
        require(set(groups) == set(inputs["roster"]), arm)
        for d, rows in groups.items():
            require([e["id"] for e in rows] == list(range(COUNT)), d)
            for r in rows:
                image, alias, mask = file_in_kit(dest / arm / product, d, r)
                original, record = outputs(run, product, d, r["id"], arm)
                require(ident(read(record)) == r["receipt"], record)
                binary = run / "binary" / arm / product / d / f"{r['id']:03d}.png"
                for source, target, key in ((original, image, "image"), (binary, mask, "mask")):
                    target.parent.mkdir(parents=True, exist_ok=True)
                    if not target.exists():
                        os.link(source, target)
                    require(target.samefile(source) and sha(target) == r[key], target)
                if not alias.is_symlink():
                    link(alias, image)
                require(alias.samefile(image), alias)
    config = dict(
        product=product,
        original=COMMIT,
        generated=sha(after),
        real=inputs["real"],
        roster=inputs["roster"],
        arms=out["arms"],
        seeds=list(SEEDS),
    )
    once(dest / "kit.json", dict(config, fingerprint=ident(config)))
    print("Packed", product, dest, flush=True)


def verify_kit(folder, mvtec, arm):
    kit = checked(folder / "kit.json")
    p = kit["product"]
    require(kit["original"] == COMMIT and kit["seeds"] == list(SEEDS), folder)
    require(kit["roster"] == split(mvtec, [p])[p], "Different MVTec split")
    real = {f.relative_to(mvtec).as_posix(): sha(f) for f in (mvtec / p).glob("*/*/*") if f.is_file()}
    require(real == kit["real"], "MVTec files changed")
    base = folder / arm / p
    require(sorted(os.listdir(base)) == sorted(kit["roster"]) == sorted(kit["arms"][arm]), base)
    for d, rows in kit["arms"][arm].items():
        require([r["id"] for r in rows] == list(range(COUNT)), d)
        require(
            len(os.listdir(base / d / "image")) == COUNT * 2
            and len(os.listdir(base / d / "mask")) == COUNT,
            d,
        )
        for r in rows:
            image, alias, mask = file_in_kit(base, d, r)
            require(
                image.samefile(alias) and sha(image) == r["image"] and sha(mask) == r["mask"], image
            )
    return kit


def sort_dataset_io(mvtec, generated):
    # Only fix directory enumeration. The upstream loaders, augmentation RNG and sampler are untouched.
    roots = (str(mvtec) + os.sep, str(generated) + os.sep)
    original = os.listdir

    def ordered(path="."):
        values = original(path)
        if isinstance(path, (str, Path)) and str(path).startswith(roots):
            return sorted(values)
        return values

    os.listdir = ordered


def expected_ids(kit, task):
    p = kit["product"]
    files = [f"{p}/test/{d}/{name}" for d, part in kit["roster"].items() for name in part["test"]]
    if task == "localization":
        files.extend(key for key in kit["real"] if key.startswith(f"{p}/test/good/"))
    return sorted(files)


def dataset_check(opts, kit, task, training):
    from unet_utils import data_loader as data

    p = kit["product"]
    classes = sorted(kit["roster"])
    base = Path(opts.generated_data_path) / p
    if task == "classification":
        tr = data.MVTec_classification_train(opts, p)
        require(len(tr) == len(classes) * COUNT * 5 and tr.anomaly_names == classes, p)
        require(
            tr.img_paths
            == [str(base / d / "image" / f"{i}.jpg") for d in classes for i in range(COUNT)],
            base,
        )
        test = data.MVTec_classification_test(opts, p, classes)
        ids = test.img_paths
        require(len(ids) <= 100, "The published classifier only reports the last batch")
    else:
        if training:
            tr = data.MVTec_Anomaly_Detection(opts, p, length=500)
            require(len(tr) == 500 and tr.anomaly_names == tr.extra_anomaly_names == classes, p)
            for j, d in enumerate(classes):
                support = kit["roster"][d]["support"]
                require([Path(x).name for x in tr.extra_img_paths[j]] == support, d)
                require(
                    [Path(x).name for x in tr.extra_mask_paths[j]]
                    == [s[:3] + "_mask.png" for s in support],
                    d,
                )
                arm = base.parent.name
                expected = [file_in_kit(base, d, r) for r in kit["arms"][arm][d]]
                require(
                    tr.img_paths[j] == [str(x[0]) for x in expected]
                    and tr.mask_paths[j] == [str(x[2]) for x in expected],
                    d,
                )
        test = data.MVTecDRAEMTestDataset_partial(
            str(Path(opts.mvtec_path) / p / "test") + "/", [256, 256]
        )
        ids = test.images
    ids = [Path(f).relative_to(opts.mvtec_path).as_posix() for f in ids]
    require(ids == expected_ids(kit, task), "Unexpected test membership or order")
    return test, ids


def capture_selected(task, dataset, labels, weights):
    """A separate checkpoint reload. Keep exact per-photo votes and probability maps, not just stdout."""
    import torch
    from torch.utils.data import DataLoader

    if task == "classification":
        from torchvision.models import resnet34

        model = resnet34(weights=None, num_classes=len(labels))
    else:
        from unet_utils.model_unet import DiscriminativeSubNetwork

        model = DiscriminativeSubNetwork(in_channels=3, out_channels=2)
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    model.cuda().eval()
    with torch.no_grad():
        if task == "classification":
            x, truth = next(iter(DataLoader(dataset, batch_size=100, shuffle=False)))
            return dict(logits=model(x.cuda()).cpu().numpy(), truth=truth.numpy())
        maps, scores, targets, truth = [], [], [], []
        for b in DataLoader(dataset, batch_size=1, shuffle=False):
            rgb = b["image"].cuda()[:, [2, 1, 0], :, :]
            prob = torch.softmax(model(rgb), dim=1)[:, 1:2]
            scores.append(torch.nn.functional.avg_pool2d(prob, 21, 1, 10).max().item())
            maps.append(prob[0, 0].cpu().numpy())
            targets.append(b["mask"][0, 0].numpy())
            truth.append(b["has_anomaly"][0, 0].item())
        return dict(
            maps=np.stack(maps),
            scores=np.asarray(scores),
            masks=np.stack(targets),
            truth=np.asarray(truth),
        )


def execute(job, phase):
    """Called in a fresh Python process. Training runs the author's actual __main__."""
    import torch
    from repro.checks import pretrained

    setup()
    kit = checked(Path(job["kit"]) / "kit.json")
    p, a, task = job["product"], job["arm"], job["task"]
    source = snapshot(Path(job["upstream"]))
    sys.path.insert(0, str(source / "eval"))
    mvtec = Path(job["mvtec"])
    path = Path(job["kit"]) / a
    sort_dataset_io(mvtec, path)
    opts = SimpleNamespace(mvtec_path=str(mvtec), generated_data_path=str(path))
    train = phase == "train"
    loc = task == "localization"
    device = 6 if train and loc else 0
    torch.cuda.set_device(device)
    require(torch.cuda.get_device_name(device) == job["gpu"], "GPU mapping changed")
    if job.get("memory_mib"):
        limit = job["memory_mib"] * 2**20
        free, total = torch.cuda.mem_get_info(device)
        require(free > limit + 512 * 2**20, f"Only {free // 2**20} MiB free")
        torch.cuda.set_per_process_memory_fraction(min(limit / total, 1.0), device)
    if not loc:
        pretrained("resnet34-b627a593.pth")
    test, ids = dataset_check(opts, kit, task, train)
    require(ids == job["ids"], "Dataloader order changed")
    weights = Path.cwd() / "weights"
    fix_seed(job["seed"])
    if phase == "capture":
        data = capture_selected(task, test, job["labels"], weights / (p + ".pckl"))
        np.savez("selected.npz", **data)
        return
    script = source / "eval" / f"{phase}-{task}.py"
    sys.argv = [str(script), "--mvtec_path", str(mvtec), "--sample_name", p]
    if train or not loc:
        sys.argv.extend(["--generated_data_path", str(path)])
    sys.argv.extend(["--save_path" if train and loc else "--checkpoint_path", str(weights)])
    if loc:
        sys.argv.extend(["--gpu_id", str(device)])
        if train:
            sys.argv.extend(["--mask_root", str(path)])
    if loc and not train:
        require(not Path("result").exists(), "The test script clears its result directory")
    print(task, phase, p, a, job["seed"], len(ids), "test images", flush=True)
    runpy.run_path(str(script), run_name="__main__")
    print("peak_mib", torch.cuda.max_memory_allocated(device) // 2**20, flush=True)


def extract(log, prefix):
    matches = re.findall(r"^" + re.escape(prefix) + r"\s*(\S+)", log, flags=re.MULTILINE)
    arr = [float(s) for s in matches]
    require(arr and all(np.isfinite(x) and -1e-12 <= x <= 1 + 1e-12 for x in arr), prefix)
    return arr


def scores(log):
    prefixes = ("AUC Image:", "AP Image:", "AUC Pixel:", "AP Pixel:", "PRO Pixel:")
    keys = ("auroc_i", "ap_i", "auroc_p", "ap_p", "pro_p")
    values = [extract(log, p) for p in prefixes]
    return [dict(zip(keys, row, strict=True)) for row in zip(*values, strict=True)]


def cls_score(log, n):
    nums = [float(x) for x in re.findall(r"Accuracy:\s*(\S+)", log)]
    results = []
    for v in nums:
        correct = round(v * n)
        require(0 <= correct <= n and abs(correct / n - v) < 5.001e-5, "Bad rounded accuracy")
        results.append(dict(accuracy=correct / n, correct=correct, total=n))
    return results


def history(task, log, n):
    epochs = 30 if task == "classification" else 200
    ids = list(map(int, re.findall(r"^Epoch: (\d+)", log, flags=re.MULTILINE)))
    require(ids == list(range(epochs)), "Missing training epochs")
    if task == "classification":
        rows = cls_score(log, n)
        best = max(range(len(rows)), key=lambda i: rows[i]["correct"])
    else:
        rows = scores(log)
        best = max(range(len(rows)), key=lambda i: sum(rows[i][k] for k in SCORE_KEYS))
    require(len(rows) == epochs, "Incomplete evaluation curve")
    return rows, best


def verify_predictions(folder, job):
    test = (folder / "test.log").read_text()
    train = (folder / "train.log").read_text()
    ids = job["ids"]
    rows, best = history(job["task"], train, len(ids))
    chosen = rows[best]
    n = len(ids)
    with np.load(folder / "selected.npz", allow_pickle=False) as f:
        truth = f["truth"]
        if job["task"] == "classification":
            labels = job["labels"]
            require([labels[j] for j in truth] == [Path(s).parent.name for s in ids], folder)
            pred = f["logits"]
            require(pred.shape == (n, len(labels)) and np.isfinite(pred).all(), folder)
            require(
                cls_score(test, n) == [chosen]
                and (pred.argmax(axis=1) == truth).sum() == chosen["correct"],
                "Saved classifier differs from best epoch",
            )
            metrics = chosen
        else:
            from repro.metrics import Localization
            from PIL import Image

            require(truth.tolist() == [int(Path(s).parent.name != "good") for s in ids], folder)
            masks = f["masks"]
            require(
                masks.shape == (n, 256, 256) and len(list((folder / "result").glob("*_mask.jpg"))) == n,
                folder,
            )
            for i, gt in enumerate(masks):
                name = folder / "result" / f"{job['product']}_{i}_mask.jpg"
                with Image.open(name) as pic:
                    require(pic.size == (512, 256), name)
                    right = np.asarray(pic.convert("L"))[:, 256:] > 127
                expected = gt > 0.5
                require((right & expected).sum() >= 0.90 * (right | expected).sum(), name)
            scorer = Localization(truth, masks)
            metrics = scorer.score(f["scores"], f["maps"])
            scorer.crosscheck(f["maps"], metrics)
            names = (
                "AUC Image:",
                "AP Image:",
                "f1_max   ",
                "AUC Pixel:",
                "AP Pixel:",
                "max_f1 Pixel:",
                "Pro Pixel:",
            )
            with (folder / "result.csv").open() as src:
                header, record = csv.reader(src)
            require(len(header) == len(record) == 8 and record[0] == job["product"], folder)
            for key, tag, c in zip(FIELDS, names, record[1:], strict=True):
                val = extract(test, tag)[0]
                require(abs(val - round(float(c) / 100, 3)) <= 0.000501, f"Native CSV mismatch {key}")
                if key in chosen:
                    require(abs(val - chosen[key]) < 1e-8, f"{key} differs from selected epoch")
                require(abs(val - metrics[key]) < 1e-8, f"{key}: native {val}, verified {metrics[key]}")
    return dict(best_epoch=best + 1, selected=metrics, final=rows[-1], curve=rows)


def training_devices(slot):
    """The training script fixes cuda:6. Map only that logical device to our allocated GPU."""
    all_ids = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"], text=True
    ).splitlines()
    require(
        len(all_ids) >= 7 and slot in all_ids,
        "Pass one physical GPU UUID on a host with at least 7 devices",
    )
    return ",".join([s for s in all_ids if s != slot][:6] + [slot])


def verify_files(out, job):
    files = [
        "train.log",
        "test.log",
        "capture.log",
        "selected.npz",
        f"weights/{job['product']}.pckl",
        "job.json",
    ]
    if job["task"] == "localization":
        files += ["result.csv"] + [
            f"result/{job['product']}_{i}_mask.jpg" for i in range(len(job["ids"]))
        ]
    result = {}
    for k in files:
        file = out / k
        require(file.stat().st_size > 0, file)
        result[k] = sha(file)
    return result


def finish(folder):
    job = read(folder / "job.json")
    receipt = dict(job=job, results=verify_predictions(folder, job), files=verify_files(folder, job))
    once(folder / "verified.json", dict(receipt, fingerprint=ident(receipt)))
    print(
        job["product"],
        job["task"],
        job["arm"],
        job["seed"],
        receipt["results"]["best_epoch"],
        receipt["results"]["selected"],
        flush=True,
    )


def run(args):
    import torch

    setup()
    snapshot(args.upstream)
    kit = verify_kit(args.kit, args.mvtec, args.arm)
    p = kit["product"]
    slot = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    require(slot.startswith("GPU-") and "," not in slot, "Expose exactly one GPU by UUID")
    # Query its name without opening a CUDA context in the parent.
    gpu = subprocess.check_output(
        ["nvidia-smi", "-i", slot, "--query-gpu=name", "--format=csv,noheader"], text=True
    ).strip()
    train_slot = training_devices(slot) if args.task == "localization" else slot
    job = dict(
        product=p,
        task=args.task,
        arm=args.arm,
        seed=args.seed,
        original=COMMIT,
        runner=sha(__file__),
        generated=kit["generated"],
        kit_sha=sha(args.kit / "kit.json"),
        kit=str(args.kit.resolve()),
        mvtec=str(args.mvtec.resolve()),
        upstream=str(args.upstream.resolve()),
        labels=sorted(kit["roster"]),
        ids=expected_ids(kit, args.task),
        slot=slot,
        gpu=gpu,
        torch=str(torch.__version__),
        memory_mib=args.memory_mib,
    )
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    dump(out / "job.json", job)
    for phase in ("train", "test", "capture"):
        env = dict(
            os.environ,
            CUDA_VISIBLE_DEVICES=train_slot if phase == "train" else slot,
            PYTHONPATH=str(ROOT),
            PYTHONHASHSEED=str(args.seed),
            PYTHONDONTWRITEBYTECODE="1",
        )
        cmd = [sys.executable, "-Bu", "-m", "repro.pair_eval", "worker", "--phase", phase]
        print(p, args.arm, args.seed, args.task, phase, flush=True)
        with (out / (phase + ".log")).open("x") as log:
            subprocess.run(cmd, env=env, cwd=out, stdout=log, stderr=subprocess.STDOUT, check=True)
    finish(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="stage", required=True)
    pkg = subs.add_parser("pack")
    pkg.add_argument("--run", type=Path, required=True)
    pkg.add_argument("--product", choices=tuple(pairs()), required=True)
    pkg.add_argument("--kit", type=Path, required=True)
    fit = subs.add_parser("run")
    for k in ("kit", "out", "upstream", "mvtec"):
        fit.add_argument("--" + k, type=Path, required=True)
    fit.add_argument("--task", choices=TASKS, required=True)
    fit.add_argument("--seed", type=int, choices=SEEDS, required=True)
    fit.add_argument("--arm", choices=ARMS, required=True)
    fit.add_argument("--memory-mib", type=int)
    check = subs.add_parser("verify")
    check.add_argument("--out", type=Path, required=True)
    worker = subs.add_parser("worker")
    worker.add_argument("--phase", choices=("train", "test", "capture"), required=True)
    args = parser.parse_args()
    if args.stage == "pack":
        pack(args.run.resolve(), args.product, args.kit.resolve())
    elif args.stage == "verify":
        finish(args.out)
    elif args.stage == "run":
        run(args)
    else:
        job = read("job.json")
        require(
            job["kit_sha"] == sha(Path(job["kit"]) / "kit.json") and job["runner"] == sha(__file__),
            "Launch changed",
        )
        execute(job, args.phase)


if __name__ == "__main__":
    main()
