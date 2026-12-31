"""Replay fixed slot IDs through the untouched upstream entry, outside the production dataset."""

import argparse
import gc
from pathlib import Path
import sys

import numpy as np
from PIL import Image

from repro.ago import NEGATIVE, model_id, prompts
from repro.author import snapshot, COMMIT
from repro.common import dump, fix_seed, ident, read, require, setup, sha
from repro.data import split
from repro.pair_bank import config, path_for, valid
from repro.pair_inputs import ARMS, COUNT
from repro.pair_render import ENGINES, lock_inputs, outputs, valid_draw


def replay(args):
    import torch
    import matplotlib.pyplot as plt

    source = snapshot(args.upstream)
    sys.path.insert(0, str(source))
    import edit_anomaly_moregpu_fewshot as api

    require(Path(api.__file__).resolve().is_relative_to(source), source)
    sd = model_id(args.model)
    free, total = torch.cuda.mem_get_info()
    require(free > 27000 * 2**20, "Insufficient free memory for unmodified upstream replay")
    torch.cuda.set_per_process_memory_fraction(min(1, 30000 * 2**20 / total))
    root = args.run
    for p, roster in split(args.mvtec, args.products).items():
        for d in sorted(roster):
            plans = lock_inputs(root, p, d)
            for a in ARMS:
                i = args.index
                row = plans[a]["rows"][i]
                dest = root / "replay" / p / d / f"{i:04d}"
                dest.mkdir(parents=True, exist_ok=True)
                image = dest / f"{a}.png"
                done = dest / f"{a}.json"
                if done.is_file():
                    previous = read(done)
                    require(previous["input"] == ident(row) and previous["image"] == sha(image), done)
                    continue
                ref = row["ref"]
                vector = path_for(root, p, d, ref)
                require(valid(vector, config(p, d, ref, args.mvtec, 2025), sd), vector)
                v = sha(vector)
                task = {
                    "class": p,
                    "anomaly": d,
                    "stem": f"{i:03d}",
                    "src_image": str(root / "normal" / p / f"{i:03d}.png"),
                    "ref_image": str(args.mvtec / p / "test" / d / f"{ref}.png"),
                    "source_mask": str(root / row["mask"]),
                    "ref_mask": str(args.mvtec / p / "ground_truth" / d / f"{ref}_mask.png"),
                    "src_prompt": "",
                    "ref_prompt": "",
                    "prompts": prompts(p, d),
                    "save_path": str(image),
                    "bank_path": str(root / "bank"),
                    "overlay_path": str(dest / f"{a}-overlay.png"),
                }
                for file, attr in (
                    ("src_image", "base"),
                    ("ref_image", "photo"),
                    ("source_mask", "sha"),
                    ("ref_mask", "gt"),
                ):
                    require(sha(task[file]) == row[attr], file)
                fix_seed(row["seed"])
                api.run_one_task("cuda:0", task, str(args.model), 50, 7.5, NEGATIVE)
                plt.close("all")
                gc.collect()
                torch.cuda.empty_cache()
                require(sha(vector) == v, "Upstream should only read an existing AGO vector")
                dump(
                    done,
                    dict(
                        input=ident(row),
                        image=sha(image),
                        overlay=sha(task["overlay_path"]),
                        vector=v,
                        original=COMMIT,
                        sd=sd,
                        gpu=torch.cuda.get_device_name(),
                        torch=str(torch.__version__),
                    ),
                )
                print("Native replay", p, d, i, a, sha(image), flush=True)


def within_tolerance(row):
    # RGB byte units. Keep a separate local guard so tiny defects cannot
    # hide a drift behind near-identical background pixels.
    return row["mae"] <= 0.5 and row["inside"] <= 3.0 and row["p99"] <= 3


def compare(root, products, i, allow_roundoff=False):
    results = []
    for p in products:
        for folder in sorted((root / "plans" / p).iterdir()):
            d = folder.name
            plans = lock_inputs(root, p, d)
            for a in ARMS:
                t = plans[a]["rows"][i]
                f = root / "replay" / p / d / f"{i:04d}" / f"{a}.png"
                native = read(f.with_suffix(".json"))
                out, rec = outputs(root, p, d, i, a)
                run = read(rec)
                require(native["image"] == sha(f) and native["input"] == ident(t), f)
                require(valid_draw(root, p, d, i, a, t, native["vector"]), rec)
                require(all(native[k] == run[k] for k in ("sd", "original", "gpu", "torch")), rec)
                with Image.open(f) as x, Image.open(out) as y:
                    delta = np.abs(np.asarray(x, dtype=np.int16) - np.asarray(y, dtype=np.int16))
                from repro.diagnostics import binary

                mask = binary(root / t["mask"], 512)
                require(0 < mask.sum() < mask.size, "Invalid comparison mask")
                row = dict(
                    engine=run.get("engine", "native"),
                    inside=float(delta[mask].mean()),
                    outside=float(delta[~mask].mean()),
                    p99=float(np.percentile(delta, 99)),
                    pixel_sha=run["image"],
                    native_sha=native["image"],
                    product=p,
                    defect=d,
                    index=i,
                    method=a,
                    png_identical=sha(out) == sha(f),
                    max_abs=int(delta.max()),
                    mae=float(delta.mean()),
                )
                print(row, flush=True)
                results.append(row)
    dump(root / "qa" / f"replay-{'-'.join(products)}-{i:04d}.json", results)
    require(
        results
        and all(
            (not r["max_abs"])
            or (allow_roundoff and r["engine"] in set(ENGINES) - {"native"} and within_tolerance(r))
            for r in results
        ),
        "Investigate replay differences before reporting equivalence",
    )
    return results


if __name__ == "__main__":
    setup()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("draw", "compare"))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--products", nargs="+", default=["bottle", "grid"])
    for key in ("upstream", "mvtec", "model"):
        parser.add_argument("--" + key, type=Path)
    parser.add_argument("--allow-roundoff", action="store_true")
    opts = parser.parse_args()
    require(0 <= opts.index < COUNT, "Invalid slot")
    if opts.stage == "draw":
        require(opts.upstream and opts.mvtec and opts.model, "Pass --upstream, --mvtec, --model")
        replay(opts)
    else:
        compare(opts.run, opts.products, opts.index, opts.allow_roundoff)
