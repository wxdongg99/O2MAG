"""Audit inputs and generated pairs separately. Only a complete product can become a baseline."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
from PIL import Image

from repro import pair_render as render
from repro.ago import model_id, prompts
from repro.author import COMMIT, link, snapshot
from repro.common import atomic, dump, ident, read, require, sha
from repro.data import pairs, split, sources
from repro.pair_bank import config, path_for, valid
from repro.pair_inputs import ARMS, COUNT, GENERATORS, classify_mask, decode


def once(path, obj):
    """Never make a verification failure disappear on a rerun."""
    if path.exists():
        require(read(path) == obj, f"Changed record in {path}")
    else:
        dump(path, obj)


def write_image(path, pixels):
    if not path.exists():
        with atomic(path) as tmp:
            Image.fromarray(pixels).save(tmp)
    with Image.open(path) as img:
        require(img.format == "PNG" and np.array_equal(pixels, np.asarray(img)), path)


def normal(root, p, i, expected, api):
    file = root / "normal" / p / f"{i:03d}.png"
    require(expected == sha(file), file)
    rgb = api.load_image_512(str(file), "cpu")[0].permute(1, 2, 0)
    dest = root / "normal512" / p / file.name
    # This is only a viewing aid; inversion reads the original, unrounded float tensor.
    write_image(dest, ((rgb + 1) * 127.5).round().clamp(0, 255).byte().numpy())
    return sha(dest)


def mask_check(root, p, d, arm, t, api):
    import torch

    i = t["id"]
    path = root / t["mask"]
    data = path.read_bytes()
    mask = decode(data)
    require(sha256(data).hexdigest() == t["sha"] and classify_mask(mask) == "pass", path)
    require(sha256(np.packbits(mask)).hexdigest() == t["pixels"], path)
    require(int(mask.sum()) == t["area"] and t["kind"] == arm, path)
    if arm == "qwen":
        require(t["model_seed"] == GENERATORS[i % len(GENERATORS)], "Unbalanced mask seeds")
    binary = api.load_mask_binary(path, "cpu")
    require(np.array_equal(mask.repeat(2, 0).repeat(2, 1), binary.numpy()), path)
    latent = torch.nn.functional.interpolate(binary[None, None], size=(64, 64))[0, 0]
    require(np.array_equal(mask[::4, ::4], latent.numpy()) and int(latent.sum()) == t["area64"], path)
    dest = root / "binary" / arm / p / d / f"{i:03d}.png"
    write_image(dest, binary.byte().numpy() * 255)
    return sha(dest)


def bank_check(root, mvtec, p, d, part, sd, seed, source):
    import torch

    entries = {}
    for filename in part["support"]:
        ref = Path(filename).stem
        file = path_for(root, p, d, ref)
        cfg = config(p, d, ref, mvtec, seed)
        require(valid(file, cfg, sd), file)
        r = read(file.with_suffix(".json"))
        require(r["ago"] == sha(source / "triag/prompt_optimize.py"), file)
        upstream = source / "embed_bank/mvtec" / p / d / file.name
        if upstream.is_file():
            require(r["origin"] == "release" and r["sha"] == sha(upstream), file)
        else:
            require(r["origin"] == "seeded-fit" and np.isfinite(r["loss"]).all(), file)
        vector = torch.load(file, map_location="cpu", weights_only=True)["embed"]
        require(tuple(vector.shape) == (1, 77, 768) and torch.isfinite(vector).all().item(), file)
        entries[ref] = dict(vector=r["sha"], record=ident(r), photo=cfg["photo"], gt=cfg["mask"])
    return entries


def audit_inputs(args, p, sd, api, source):
    root = args.run
    roster = split(args.mvtec, [p])
    real, _ = sources(args.mvtec, roster)
    manifest = read(root / "normal.json")
    photos = [manifest[f"{p}/{i:03d}.png"] for i in range(COUNT)]
    records = {}
    with ThreadPoolExecutor(args.workers) as pool:
        display = list(pool.map(lambda i: normal(root, p, i, photos[i], api), range(COUNT)))
        for d, part in roster[p].items():
            docs = render.lock_inputs(root, p, d)
            bank = bank_check(root, args.mvtec, p, d, part, sd, args.seed, source)
            done = {}
            for arm, doc in docs.items():
                require(part["support"] == doc["support"] and part["test"] == doc["holdout"], d)
                rows = doc["rows"]
                for row in rows:
                    v = bank[row["ref"]]
                    require(row["photo"] == v["photo"] and row["gt"] == v["gt"], "Reference mismatch")
                    require(row["base"] == photos[row["id"]], "Normal file mismatch")
                binary = list(pool.map(lambda row: mask_check(root, p, d, arm, row, api), rows))
                done[arm] = dict(plan=ident(doc), binary=binary)
            same = sum(
                x["ref"] == y["ref"] for x, y in zip(*(a["rows"] for a in docs.values()), strict=True)
            )
            records[d] = dict(bank=bank, matching_ref=same, arms=done)
            print(p, d, len(bank), "refs", same, "same match", flush=True)
    result = dict(
        product=p,
        sd=sd,
        original=COMMIT,
        runner=sha(render.__file__),
        roster=roster[p],
        real=real,
        originals=photos,
        normal512=display,
        labels=records,
    )
    if args.engine != "native":
        result.update(
            engine=args.engine, fast_sha=sha(Path(render.__file__).with_name("paired_fast.py"))
        )
    if args.engine == "cache-fp16":
        result["cache_sha"] = sha(Path(render.__file__).with_name("paired_cache.py"))
    once(root / "checks" / f"{p}-inputs.json", dict(result, fingerprint=ident(result)))
    print("Verified inputs", p, COUNT * len(records) * len(ARMS), flush=True)


def checked(path):
    body = read(path)
    digest = body.pop("fingerprint")
    require(ident(body) == digest, f"Changed manifest {path}")
    return body


def inspect_one(root, inputs, d, arm, row):
    p, i = inputs["product"], row["id"]
    rec = inputs["labels"][d]
    vector = rec["bank"][row["ref"]]["vector"]
    image, receipt = render.outputs(root, p, d, i, arm)
    require(render.valid_draw(root, p, d, i, arm, row, vector), f"Missing {receipt}")
    result = read(receipt)
    for key, label in (("target", "sha"), ("normal", "base"), ("ref", "ref"), ("seed", "seed")):
        require(result[key] == row[label], receipt)
    require(result["sd"] == inputs["sd"] and result["adapter"] == inputs["runner"], receipt)
    require(result["text"] == prompts(p, d), receipt)
    require(result.get("engine", "native") == inputs.get("engine", "native"), receipt)
    if "fast_sha" in inputs:
        require(result["fast_sha"] == inputs["fast_sha"] and result["batch"] == 2, receipt)
    if inputs.get("engine") == "cache-fp16":
        require(result["cache_sha"] == inputs["cache_sha"], receipt)
    require(bool(result["dae_tokens"]) == ("_" not in d), f"Unexpected literal DAE behavior {receipt}")
    diag = result["diagnostic"]
    require(diag["changed"] > 0 and np.isfinite(list(diag.values())).all(), receipt)
    with Image.open(image) as rgb:
        require(rgb.mode == "RGB" and rgb.size == (512, 512) and rgb.format == "PNG", image)
        pixels = np.asarray(rgb)
        require(pixels.std() > 1, image)
        digest = sha256(pixels).hexdigest()
    binary = root / "binary" / arm / p / d / f"{i:03d}.png"
    mask_hash = rec["arms"][arm]["binary"][i]
    require(sha(binary) == mask_hash and sha(root / row["mask"]) == row["sha"], binary)
    return dict(
        id=i,
        ref=row["ref"],
        worker=result["worker"],
        image=result["image"],
        mask=mask_hash,
        rgb=digest,
        receipt=ident(result),
    )


def bind(dest, src):
    if not dest.is_symlink():
        link(dest, src)
    require(dest.samefile(src), dest)


def pack_one(root, arm, p, d, entry):
    i = entry["id"]
    image, _ = render.outputs(root, p, d, i, arm)
    stem = f"{i:03d}.png"
    mask = root / "binary" / arm / p / d / stem
    dest = root / "dataset" / arm / p / d
    for folder, src in (("image", image), ("mask", mask), ("ori", root / "normal512" / p / stem)):
        bind(dest / folder / stem, src)
    dest = root / "views" / arm / p / d
    bind(dest / "image" / f"{i}.jpg", image)
    bind(dest / "image" / f"{i:03d}_{entry['ref']}_triag.png", image)
    bind(dest / "mask" / f"{i}.jpg", mask)


def seal(args, p):
    root = args.run
    inp = root / "checks" / f"{p}-inputs.json"
    data = checked(inp)
    require(data["product"] == p and data["original"] == COMMIT, inp)
    for i, (src, disp) in enumerate(zip(data["originals"], data["normal512"], strict=True)):
        require(
            sha(root / "normal" / p / f"{i:03d}.png") == src
            and sha(root / "normal512" / p / f"{i:03d}.png") == disp,
            i,
        )
    require(set(x.name for x in (root / "generated" / p).iterdir()) == set(data["labels"]), p)
    results = {a: {} for a in ARMS}
    with ThreadPoolExecutor(args.workers) as pool:
        for d, info in data["labels"].items():
            plans = render.lock_inputs(root, p, d)
            observed = {
                x.relative_to(root / "generated" / p / d).as_posix()
                for x in (root / "generated" / p / d).rglob("*")
                if x.is_file()
            }
            expected = {
                f"{i:04d}/{a}.{ext}" for a in ARMS for ext in ("png", "json") for i in range(COUNT)
            }
            require(
                observed == expected,
                f"{p}/{d}: {len(expected - observed)} missing, {len(observed - expected)} extra",
            )
            for ref, v in info["bank"].items():
                f = path_for(root, p, d, ref)
                require(sha(f) == v["vector"] and ident(read(f.with_suffix(".json"))) == v["record"], f)
            for a in ARMS:
                require(ident(plans[a]) == info["arms"][a]["plan"], d)
                rows = list(pool.map(lambda t: inspect_one(root, data, d, a, t), plans[a]["rows"]))
                require(len({r["rgb"] for r in rows}) == COUNT, f"Repeated RGB in {p}/{d}/{a}")
                results[a][d] = rows
            both = list(zip(results["ad"][d], results["qwen"][d], strict=True))
            require(all(x["worker"] == y["worker"] for x, y in both), "Split pair across workers")
            print(
                "Verified",
                p,
                d,
                len(both),
                "pairs",
                Counter(x["worker"] for x, y in both),
                "identical across arms",
                sum(x["rgb"] == y["rgb"] for x, y in both),
                flush=True,
            )
    for a, groups in results.items():
        for d, rows in groups.items():
            for r in rows:
                pack_one(root, a, p, d, r)
    report = dict(product=p, inputs=sha(inp), arms=results, original=COMMIT, count=COUNT)
    once(root / "checks" / f"{p}-generated.json", dict(report, fingerprint=ident(report)))
    print("Sealed", p, len(data["labels"]) * COUNT * len(ARMS), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("inputs", "seal"))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--products", nargs="+", choices=tuple(pairs()), default=["bottle", "grid"])
    parser.add_argument("--engine", choices=render.ENGINES, default="native")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=2025)
    for k in ("upstream", "model", "mvtec"):
        parser.add_argument("--" + k, type=Path)
    args = parser.parse_args()
    args.run = args.run.resolve()
    if args.stage == "inputs":
        import torch

        require(args.model and args.upstream and args.mvtec, "Supply --model, --upstream and --mvtec")
        torch.set_num_threads(1)
        source = snapshot(args.upstream)
        sys.path.insert(0, str(source))
        import edit_anomaly_moregpu_fewshot as api

        require(Path(api.__file__).resolve().is_relative_to(source), source)
        sd = model_id(args.model)
        for p in args.products:
            audit_inputs(args, p, sd, api, source)
    else:
        for p in args.products:
            seal(args, p)


if __name__ == "__main__":
    main()
