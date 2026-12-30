"""Small, offline MVTec-AD reproduction. Run 'tools/reproduce --help'."""

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import sys

from repro.common import ROOT, read, require, setup

COMMANDS = {
    "author": "run pinned upstream programs (see tools/reproduce author --help)",
    "doctor": "check imports, local weights, dataset and mask coverage",
    "demo": "generate one Hazelnut/crack from the repository example and its published vector",
    "prepare": "lock support, holdout, source masks and healthy backgrounds",
    "ago": "fit a fresh positive embedding per reference (500 Adam steps)",
    "render": "run the original 50-step three-branch sampler and write PNG/mask receipts",
    "verify": "check every required source, fit, output and receipt",
    "gallery": "openable HTML preview of completed pairs, even while rendering",
    "background": "diagnose KID and IC-LPIPS on the unchanged input backgrounds after quality",
    "quality": "score the RGB images against real data and measure diversity",
    "eval": "fit ResNet-34 or U-Net on accepted outputs only",
    "report": "aggregate fixed-endpoint scores and build the local gallery",
    "run": "prepare, optimize, render, verify, measure quality, train and report",
}


def parse(argv=None):
    parser = argparse.ArgumentParser(prog="tools/reproduce", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, help_text in COMMANDS.items():
        sub = commands.add_parser(name, help=help_text, description=help_text)
        sub.add_argument("--config", type=Path, default=ROOT / "paths.local.json")
        sub.add_argument(
            "--model", type=Path, help="local SD 1.5 Diffusers folder with fp32 safetensors"
        )
        if name != "doctor":
            sub.add_argument("--run", type=Path, help="one experiment directory")
        if name != "demo":
            sub.add_argument("--mvtec", type=Path, help="folder containing bottle, grid, ...")
        if name in ("prepare", "doctor", "run"):
            sub.add_argument("--masks", type=Path, help="AnomalyDiffusion generated_mask directory")
            sub.add_argument("--products", nargs="+", default=["bottle", "grid"])
            sub.add_argument("--count", type=int, default=32, help="generated pairs per defect")
        if name in ("prepare", "run"):
            sub.add_argument("--seed", type=int, default=2025)
        if name in ("demo", "ago", "render", "quality", "background", "eval", "run"):
            sub.add_argument("--device", default="auto", help="auto, cpu, cuda or cuda:<logical ID>")
        if name in ("eval", "report", "run"):
            sub.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 7])
        if name in ("render", "verify", "eval"):
            sub.add_argument("--product", help="limit work to one planned product")
        if name in ("run", "eval"):
            sub.add_argument(
                "--workers", type=int, default=4, help="localization loader worker processes"
            )
        if name == "doctor":
            sub.add_argument("--demo-only", action="store_true")
        elif name == "ago":
            sub.add_argument("--ref", help="limit work, e.g. bottle/broken_large/003")
        elif name == "render":
            sub.add_argument("--key", help="limit work, e.g. bottle/broken_large/000")
            sub.add_argument("--variant", choices=("full", "literal", "no-ago"), default="full")
            sub.add_argument(
                "--ready-only", action="store_true", help="skip references without AGO receipts"
            )
        elif name == "verify":
            sub.add_argument("--stage", choices=("plan", "bank", "images"), default="images")
        elif name == "eval":
            sub.add_argument(
                "--task", choices=("classification", "localization", "both"), default="both"
            )
    args = parser.parse_args(argv)
    require(args.config == ROOT / "paths.local.json" or args.config.is_file(), args.config)
    config = read(args.config) if args.config.is_file() else {}

    def path(key):
        value = getattr(args, key, None) or os.environ.get("O2MAG_" + key.upper()) or config.get(key)
        if not value:
            return None
        value = Path(value).expanduser()
        if not getattr(args, key, None) and not os.environ.get("O2MAG_" + key.upper()):
            value = args.config.parent / value
        return value.absolute()

    for key in ("model", "mvtec", "masks"):
        if hasattr(args, key):
            if getattr(args, "demo_only", False) and key != "model":
                continue
            value = path(key)
            require(value and value.is_dir(), f"Set --{key} or {key!r} in {args.config}")
            setattr(args, key, value)
    if hasattr(args, "run"):
        default = (
            datetime.now().strftime("demo-%Y%m%d-%H%M%S-%f") if args.command == "demo" else "pilot"
        )
        args.run = (args.run or (path("output") or ROOT / "outputs") / default).expanduser().absolute()
    if hasattr(args, "seeds"):
        require(
            len(set(args.seeds)) == len(args.seeds) and all(0 <= s < 2**32 for s in args.seeds),
            "Seeds must be distinct unsigned 32-bit numbers",
        )
    if hasattr(args, "workers"):
        require(0 <= args.workers <= 32, "Expected 0 to 32 workers")
    return args


def device_for(request, action):
    import torch

    if request == "auto":
        devices = [(torch.cuda.mem_get_info(i)[0], i) for i in range(torch.cuda.device_count())]
        minimum_gib = {"ago": 9, "quality": 4}.get(action, 12)
        if not devices or max(devices)[0] < minimum_gib * 2**30:
            print(f"No GPU with {minimum_gib} GiB free. Using CPU.", flush=True)
            return "cpu"
        request = f"cuda:{max(devices)[1]}"
    device = torch.device(request)
    require(device.type in ("cpu", "cuda"), "Only CPU and CUDA are supported")
    if device.type == "cuda":
        require(torch.cuda.is_available(), "No visible CUDA device")
        torch.cuda.set_device(device.index or 0)
    return str(device)


def execute(args):
    name = args.command
    if hasattr(args, "device"):
        args.device = device_for(args.device, name)
        print("Using", args.device, flush=True)
    if name == "doctor":
        from repro.checks import doctor

        return doctor(args)
    print("Run", args.run, flush=True)
    if name == "demo":
        from repro.generate import demo

        return demo(args)

    if name in ("prepare", "run"):
        from repro.data import prepare

        if name == "run" and args.run.exists():
            from repro.checks import verify

            plan, _ = verify(args, stage="plan")
            require(
                (plan["count"], plan["seed"], list(plan["roster"]))
                == (args.count, args.seed, args.products),
                "Existing plan differs. Choose a fresh --run.",
            )
        else:
            prepare(args.mvtec, args.masks, args.run, args.products, args.count, args.seed)
    if name in ("ago", "run"):
        from repro.ago import optimize
        from repro.checks import verify

        if name == "run":
            args.ref = None
        verify(args, stage="plan")
        optimize(args)
    if name in ("render", "run"):
        from repro.generate import render

        if name == "run":
            args.key = args.product = None
            args.variant = "full"
            args.ready_only = False
        render(args)
        if name == "run":
            import gc
            import torch

            gc.collect()
            torch.cuda.empty_cache()
    if name in ("verify", "run"):
        from repro.checks import verify

        print(json.dumps(verify(args, args.product, getattr(args, "stage", "images"))[1], indent=2))
    if name == "gallery":
        from repro.gallery import build

        return build(args)
    if name == "background":
        from repro.background import measure

        return measure(args)
    if name in ("quality", "run"):
        from repro.quality import measure

        measure(args)
    if name in ("eval", "run"):
        from repro.downstream import evaluate

        if name == "run":
            args.task = "both"
        evaluate(args)
    if name in ("report", "run"):
        from repro.report import report

        report(args)


def main():
    setup()
    try:
        if sys.argv[1:2] == ["author"]:
            from repro import author

            return author.main(sys.argv[2:])
        execute(parse())
    except (ValueError, FileNotFoundError) as e:
        print(f"reproduce: {e}", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
