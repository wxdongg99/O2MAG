"""Restartable paired sampling with the released sampler, per-normal inversion reuse and strict receipts."""

import argparse
from functools import lru_cache
from pathlib import Path
import sys
import time

from repro.ago import model_id
from repro.author import COMMIT, snapshot
from repro.common import atomic, dump, fix_seed, ident, lease, read, require, setup, sha
from repro.pair_bank import config, path_for, valid
from repro.pair_inputs import ARMS, COUNT, seed_for


ENGINES = ("native", "sdpa-fp16", "sdpa-fp32", "cache-fp16")


def lock_inputs(root, p, d):
    arms = {}
    for a in ARMS:
        doc = read(root / "plans" / p / d / (a + ".json"))
        fingerprint = doc.pop("fingerprint")
        require(
            ident(doc) == fingerprint and (doc["product"], doc["defect"], doc["method"]) == (p, d, a),
            f"Plan mismatch for {p}/{d}/{a}",
        )
        arms[a] = doc
        rows = doc["rows"]
        require(
            [t["id"] for t in rows] == list(range(COUNT)) and len({t["pixels"] for t in rows}) == COUNT,
            f"Duplicate slot or target mask in {p}/{d}/{a}",
        )
        for t in rows:
            require(
                0 < t["area64"] < 4096
                and t["ref"] + ".png" in doc["support"]
                and t["ref"] + ".png" not in doc["holdout"]
                and t["seed"] == seed_for(p, d, t["id"]),
                f"Bad reference, latent area or seed {p}/{d}/{a}/{t['id']}",
            )
    left, right = (arms[a] for a in ARMS)
    require(
        left["support"] == right["support"] and left["holdout"] == right["holdout"], "Different rosters"
    )
    for x, y in zip(left["rows"], right["rows"], strict=True):
        require((x["base"], x["seed"]) == (y["base"], y["seed"]), "Unpaired input")
    return arms


def outputs(root, p, d, i, a):
    folder = root / "generated" / p / d / f"{i:04d}"
    return folder / f"{a}.png", folder / f"{a}.json"


def valid_draw(root, p, d, i, a, t, bank_sha=None):
    image, rec = outputs(root, p, d, i, a)
    if not rec.exists():
        return False
    v = read(rec)
    require(
        v["key"] == [p, d, i, a]
        and v["input"] == ident(t)
        and v["image"] == sha(image)
        and v["original"] == COMMIT
        and (bank_sha is None or v["vector"] == bank_sha)
        and v["steps"] == v["attention_steps"] == 50
        and v["attention_layers"] == 32
        and v["literal"]
        and v["ago"]
        and v["guidance"] == 7.5
        and v["area64"] == t["area64"],
        rec,
    )
    return True


def backend(upstream):
    # Import the pinned code BEFORE selecting the local I/O and inversion cache helpers.
    sys.path.insert(0, str(upstream))
    from repro import generate
    from triag import diffuser_utils, mca_utils, mca_p2p, ptp_utils
    import edit_anomaly_moregpu_fewshot as orig

    for module in (orig, diffuser_utils, mca_utils, mca_p2p, ptp_utils):
        require(Path(module.__file__).resolve().is_relative_to(upstream), f"Unpinned {module}")

    def register(pipe, controller, *, defer_self):
        # Ignore the optional deferred-self optimization: this experiment uses eager upstream.
        return mca_utils.regiter_attention_editor_diffusers(pipe, controller)

    generate.regiter_attention_editor_diffusers = register
    return generate


class Worker:
    def __init__(self, args):
        import torch

        self.args = args
        self.source = snapshot(args.upstream)
        self.native = backend(self.source)
        self.model = model_id(args.model)
        free, total = torch.cuda.mem_get_info()
        require(free >= (args.memory_mib + 600) * 2**20, f"Free memory {free // 2**20} MiB")
        torch.cuda.set_per_process_memory_fraction(args.memory_mib * 2**20 / total)
        self.engine = None

    @lru_cache(None)
    def embedding(self, p, d, ref):
        import torch

        a = self.args
        path = path_for(a.run, p, d, ref)
        cfg = config(p, d, ref, a.mvtec, a.seed)
        require(valid(path, cfg, self.model), f"Missing or stale {path}")
        return torch.load(path, map_location="cpu", weights_only=True)["embed"], sha(path), cfg

    def draw_pair(self, p, d, i, doc):
        # A complete pair is one scheduling unit. If interrupted between saves,
        # re-evaluate that same batch shape, verifying the existing side first.
        rows = [doc[a]["rows"][i] for a in ARMS]
        base = self.args.run / "normal" / p / f"{i:03d}.png"
        todo = []
        items = []
        for a, t in zip(ARMS, rows, strict=True):
            embedding, vector, cfg = self.embedding(p, d, t["ref"])
            if not valid_draw(self.args.run, p, d, i, a, t, vector):
                todo.append(a)
            else:
                stamp = read(outputs(self.args.run, p, d, i, a)[1])
                require(stamp.get("engine", "native") == self.args.engine, "Cannot mix render engines")
            require(cfg["photo"] == t["photo"] and cfg["mask"] == t["gt"], "Unexpected reference")
            masks = self.args.mvtec / p / "ground_truth" / d / (t["ref"] + "_mask.png")
            ref = self.args.mvtec / p / "test" / d / (t["ref"] + ".png")
            checks = dict(ref=t["photo"], ref_mask=t["gt"], base=t["base"], mask=t["sha"])
            items.append((p, d, ref, base, masks, self.args.run / t["mask"], embedding, checks))
        if not todo:
            return 0
        if self.engine is None:
            if self.args.engine == "native":
                self.engine = self.native.Renderer(self.args.model, "cuda:0")
            elif self.args.engine == "cache-fp16":
                from repro.paired_cache import CachedRenderer

                self.engine = CachedRenderer(self.native, self.args.model)
            else:
                from repro.paired_fast import FastRenderer

                self.engine = FastRenderer(
                    self.native, self.args.model, self.args.engine.split("-")[-1]
                )
        fix_seed(rows[0]["seed"])
        start = time.monotonic()
        if self.args.engine == "native":
            for a, t, item in zip(ARMS, rows, items, strict=True):
                if a in todo:
                    fix_seed(t["seed"])
                    start = time.monotonic()
                    y, extra = self.engine.draw(*item, literal=True)
                    self.store(p, d, i, a, t, base, y, extra, time.monotonic() - start)
        else:
            result = self.engine.batch(items)
            seconds = (time.monotonic() - start) / len(ARMS)
            for a, t, (y, extra) in zip(ARMS, rows, result, strict=True):
                if a in todo:
                    self.store(p, d, i, a, t, base, y, extra, seconds)
        return len(todo)

    def store(self, p, d, i, arm, t, base, y, extra, seconds):
        import torch
        from PIL import Image
        import numpy as np

        r = self.args.run
        image, receipt = outputs(r, p, d, i, arm)
        _, vector, _ = self.embedding(p, d, t["ref"])
        mask = r / t["mask"]
        binary = self.native.load_mask_binary(mask, "cpu")
        count = int(torch.nn.functional.interpolate(binary[None, None], (64, 64)).sum())
        require(count == t["area64"] and count > 0, mask)
        with atomic(image) as tmp:
            self.native.save_output_image(y, tmp)
        with Image.open(image) as im:
            require(im.mode == "RGB" and im.size == (512, 512), image)
            rgb = np.asarray(im, dtype=np.float32)
        require(rgb.std() > 1.0, f"Constant output {image}")
        # This exact trajectory is used outside the mask in the final LocalBlend.
        # Compare against its VAE decoding, not against the unencoded normal PNG alone.
        fp = self.background(base, t["base"])
        diff = np.abs(rgb - fp).mean(2)
        fg = binary.bool().numpy()
        diagnostic = dict(
            inside=float(diff[fg].mean()),
            outside=float(diff[~fg].mean()),
            changed=int((diff > 0).sum()),
            max_change=float(diff.max()),
        )
        require(diagnostic["changed"] > 0, f"Unedited output {image}")
        dump(
            receipt,
            dict(
                key=[p, d, i, arm],
                input=ident(t),
                image=sha(image),
                area64=count,
                ref=t["ref"],
                normal=t["base"],
                seed=t["seed"],
                target=t["sha"],
                vector=vector,
                sd=self.model,
                original=COMMIT,
                worker=self.args.host,
                gpu=torch.cuda.get_device_name(),
                torch=str(torch.__version__),
                adapter=sha(__file__),
                diagnostic=diagnostic,
                peak_mib=torch.cuda.max_memory_allocated() // 2**20,
                seconds=seconds,
                **extra,
            ),
        )
        print(
            time.strftime("%T"),
            "accepted",
            p,
            d,
            i,
            arm,
            round(seconds, 2),
            flush=True,
        )
        return True

    @lru_cache(2)
    def background(self, path, expected):
        import numpy as np

        _, history = self.engine.inversion(path, expected)
        image = self.engine.pipe.latent2image(history[-50], return_type="pt")[0]
        return (image.permute(1, 2, 0) * 255).byte().cpu().numpy().astype(np.float32)

    def run(self):
        args = self.args
        n = 0
        for p in args.products:
            names = args.defects or sorted(
                x.name for x in (args.run / "plans" / p).iterdir() if x.is_dir()
            )
            if not args.defects:
                from repro.data import pairs

                require(names == sorted(pairs()[p]), f"Incomplete plan for {p}")
            group = {d: lock_inputs(args.run, p, d) for d in names}
            # One lock covers both arms and all available defects for the same normal.
            for i in range(args.start, args.end):
                if i % 100 not in args.buckets:
                    continue
                done = args.run / "complete" / p / f"{i:04d}.json"
                if not args.defects and done.exists():
                    require(read(done)["labels"] == names, done)
                    continue
                with lease(done.with_suffix(".lock")) as own:
                    if not own:
                        continue
                    if not args.defects and done.exists():
                        continue
                    for d, doc in group.items():
                        if args.ready_only and any(
                            not path_for(args.run, p, d, doc[a]["rows"][i]["ref"])
                            .with_suffix(".json")
                            .is_file()
                            for a in ARMS
                        ):
                            continue
                        n += self.draw_pair(p, d, i, doc)
                        if args.limit and n >= args.limit:
                            print("limit", n, flush=True)
                            return
                    if not args.defects and all(
                        outputs(args.run, p, d, i, a)[1].exists() for d in names for a in ARMS
                    ):
                        dump(done, dict(product=p, id=i, labels=names, host=args.host))
        print("Finished", n, flush=True)


def main():
    setup()
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("upstream", "run", "mvtec", "model"):
        parser.add_argument("--" + k, type=Path, required=True)
    parser.add_argument("--host", required=True)
    parser.add_argument("--engine", choices=ENGINES, default="native")
    parser.add_argument("--products", nargs="+", default=["bottle", "grid"])
    parser.add_argument("--defects", nargs="+")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=COUNT)
    parser.add_argument("--buckets", nargs="+", type=int, default=list(range(100)))
    parser.add_argument("--memory-mib", type=int, default=20480)
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--ready-only", action="store_true")
    args = parser.parse_args()
    require(
        0 <= args.start < args.end <= COUNT and all(0 <= i < 100 for i in args.buckets),
        "Bad slot range",
    )
    Worker(args).run()


if __name__ == "__main__":
    main()
