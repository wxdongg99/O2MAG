"""Read-only validation of the split, source weights, fit receipts and the generated set."""

from collections import Counter
from pathlib import Path
import platform

from PIL import Image

from repro import ago, data
from repro.common import checked_plan, ident, read, require, sha, unit_key

PRETRAINED = {
    "resnet34-b627a593.pth": "b627a593bcbe140c234610266fe4f8ae95ea42fc881d091c9b6052e6b1d0590f",
    "inception_v3_google-0cc3c7bd.pth": "0cc3c7bd75056d25e46cba549dc184522069b81e9787eff6df84f397bd52a5ef",
}


def pretrained(name):
    import torch

    path = Path(torch.hub.get_dir()) / "checkpoints" / name
    require(path.is_file(), f"Missing local file {path} (automatic downloads disabled)")
    require(sha(path) == PRETRAINED[name], f"Unexpected model checksum: {path}")
    return path


def doctor(args):
    import importlib.metadata as md
    import torch
    import repro.generate  # noqa: F401
    from eval.unet_utils import data_loader, loss, model_unet  # noqa: F401

    print("Python", platform.python_version())
    for pkg in ("torch", "torchvision", "diffusers", "transformers", "numpy", "imgaug"):
        print(pkg, md.version(pkg))
    print("CUDA runtime", torch.version.cuda, "visible GPUs", torch.cuda.device_count())
    for i in range(torch.cuda.device_count()):
        print(i, torch.cuda.get_device_name(i), "free MiB", torch.cuda.mem_get_info(i)[0] // 2**20)
    print("SD 1.5", ago.model_id(args.model))
    if args.demo_only:
        return
    from repro.quality import validate_lpips

    validate_lpips()
    print("LPIPS", md.version("lpips"))
    for name in PRETRAINED:
        print("local weights", pretrained(name))
    split = data.split(args.mvtec, args.products)
    for p, labels in split.items():
        data.choose_ids(args.masks / p, labels, args.count)
        print(p, {k: (len(v["support"]), len(v["test"])) for k, v in labels.items()}, "support/test")


def check_tasks(plan):
    expected = {
        unit_key(p, d, i)
        for p, by_label in plan["roster"].items()
        for d in by_label
        for i in range(plan["count"])
    }
    keys = set()
    base = {}
    for row in plan["tasks"]:
        p, d, i = row["product"], row["defect"], row["index"]
        k = unit_key(p, d, i)
        require(k not in keys and row["key"] == k and k in expected, f"Unexpected task: {k}")
        keys.add(k)
        partition = plan["roster"][p][d]
        require(not set(partition["support"]).intersection(partition["test"]), f"Leaked split: {k}")
        require(row["ref"] + ".png" in partition["support"], f"Reference not in training split: {k}")
        pair = row["normal_sha"], row["bank_id"]
        require(base.setdefault((p, i), pair) == pair, f"Different backgrounds for defect labels: {k}")
    require(keys == expected, "Incomplete task list")


def products(plan, product=None):
    if product is None:
        return list(plan["roster"])
    require(product in plan["roster"], f"Unknown product {product}")
    return [product]


def verify(args, product=None, stage="images"):
    """Fail before downstream training on incomplete data, stale settings or unmatched paths."""
    plan = checked_plan(args.run)
    check_tasks(plan)
    data.verify_real(args.mvtec, plan)
    selected = products(plan, product)
    weights = ago.model_id(args.model)
    paths = {}
    rows = [r for r in plan["tasks"] if r["product"] in selected]
    for r in rows:
        for k in ("normal", "target"):
            path = args.run / r[k]
            if path not in paths:
                paths[path] = sha(path)
            require(paths[path] == r[k + "_sha"], f"Changed {path}")
    info = dict(inputs=len(rows), would_overlap=sum(r["ceil_would_leak"] for r in rows))
    if stage == "plan":
        return plan, info
    for p, d, ref in ago.refs(plan):
        if p in selected:
            path = ago.bank_path(args.run, p, d, ref)
            require(ago.cached(path, ago.spec(plan, p, d, ref, weights)), f"Missing AGO receipt {path}")
    info["fitted"] = len({(r["product"], r["defect"], r["ref"]) for r in rows})
    if stage == "bank":
        return plan, info
    from repro.generate import artifacts, image_spec, verified, STEPS, GUIDANCE

    digests = {}
    inventory = set()
    hosts = Counter()
    for r in rows:
        p, d, ref = r["product"], r["defect"], r["ref"]
        image, mask, receipt = artifacts(args.run, r)
        spec = image_spec(plan, r, weights, ago.bank_path(args.run, p, d, ref), "full")
        require(verified(image, mask, receipt, spec), f"Missing accepted output {r['key']}")
        rec = read(receipt)
        require(rec["key"] == r["key"] and rec["mask"] == r["target_sha"], receipt)
        require(
            rec["attention_steps"] == rec["steps"] == STEPS
            and rec["guidance"] == GUIDANCE
            and rec["attention_layers"] == 32
            and rec["ago"]
            and rec["dae_tokens"],
            receipt,
        )
        with Image.open(image) as im:
            require((im.format, im.size, im.mode) == ("PNG", (512, 512), "RGB"), image)
            im.verify()
        hosts[rec["gpu"] or "cpu"] += 1
        digests[r["key"]] = (rec["image"], rec["mask"])
        inventory.update([image, mask])
    found = {f for p in selected for f in (args.run / "generated" / p).rglob("*") if f.is_file()}
    require(found == inventory, "Unexpected generated files; do not mix experiments")
    info.update(
        images=len(digests),
        unique_png=len({x[0] for x in digests.values()}),
        set_sha=ident(digests),
        gpu=dict(hosts),
    )
    return plan, info
