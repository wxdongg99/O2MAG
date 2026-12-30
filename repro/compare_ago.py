"""Replay one pilot fit with the original uncached loss, holding the post-init RNG state fixed."""

import argparse
import gc
import os
from pathlib import Path
import sys

import numpy as np
from safetensors.torch import load_file
import torch

from repro.ago import bank_path, cached, create_model, fit, model_id, spec
from repro.author import snapshot
from repro.common import checked_plan, dump, fix_seed, read, require, setup, sha


@torch.no_grad()
def check_posterior(net, uncached, photo, seed):
    from PIL import Image
    from torchvision.transforms.functional import pil_to_tensor

    with Image.open(photo) as im:
        pixels = pil_to_tensor(im.convert("RGB").resize((512, 512))).half() / 255.0
    x = pixels.to(net.device, dtype=net.dtype).unsqueeze(0)
    diffs = []
    previous = None
    for i in range(8):
        fix_seed(seed + i)
        fresh = uncached(net, x)
        fix_seed(seed + i)
        reused = net.encode_imgs(x)
        require(
            previous is None or not torch.equal(previous, reused), "VAE posterior sample was frozen"
        )
        previous = reused.clone()
        diffs.append((fresh - reused).abs().max().item())
    return diffs


def replay(args):
    source = snapshot(args.work)
    sys.path.insert(0, str(source))
    from edit_anomaly_moregpu_fewshot import StableDiffusion, load_image, pil_to_tensor
    import triag.prompt_optimize as original

    require(Path(original.__file__).resolve().is_relative_to(source), "Unexpected training module")
    p, d, r = args.ref.split("/")
    plan = checked_plan(args.run)
    cfg = spec(plan, p, d, r, model_id(args.model))
    photo = args.mvtec / p / "test" / d / (r + ".png")
    path = bank_path(args.run, p, d, r)
    require(sha(photo) == cfg["photo"] and cached(path, cfg), "Missing or stale cache")
    device = torch.device(args.device)
    folder = args.work / ("ago-deterministic" if args.strict else "ago-replay")
    if args.strict:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        torch.use_deterministic_algorithms(True)
    dest = folder / (args.ref + ".json")
    posterior_deltas = None
    require(not dest.exists(), "Replay result already exists")
    original_cache = path
    if args.refit:
        path = bank_path(folder, p, d, r)
        require(not path.exists(), "Choose a fresh workspace for this paired fit")
        model = create_model(args.model, device)
        posterior_deltas = check_posterior(model, StableDiffusion.encode_imgs, photo, cfg["seed"])
        print("Paired VAE maximum differences", posterior_deltas, flush=True)
        fit(model, photo, cfg, path)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    model = StableDiffusion(device=device, model_path=str(args.model), fp16=False)
    # Same seed point as the previously saved pilot, after model construction.
    fix_seed(cfg["seed"])
    model.get_text_embeds([cfg["instruction"]], [cfg["negative"]])
    for param in model.parameters():
        param.requires_grad_(False)
    positive = model.embeddings["pos"].requires_grad_(True)
    opt = torch.optim.Adam([positive], lr=cfg["lr"])
    img = load_image(str(photo)).resize((512, 512))
    x = (pil_to_tensor(img).to(torch.float16) / 255.0).to(device).unsqueeze(0)
    history = []
    for step in range(1, cfg["steps"] + 1):
        opt.zero_grad()
        loss = model.train_step(x.clone().detach())
        loss.backward(retain_graph=True)
        opt.step()
        history.append(loss.item())
        if step % 100 == 0:
            print(step, history[-1], flush=True)
    require(all(param.grad is None for param in model.parameters()), "Unexpected model gradient")
    ref = load_file(str(path))["embed"]
    delta = (model.get_embedding().cpu() - ref).abs()
    changes = np.abs(np.array(read(path.with_suffix(".json"))["loss"]) - history)
    result = dict(
        config=cfg,
        same_device_refit=args.refit,
        deterministic=args.strict,
        posterior_deltas=posterior_deltas,
        device=torch.cuda.get_device_name() if device.type == "cuda" else "cpu",
        cached_embedding_sha=sha(path),
        pilot_embedding_sha=sha(original_cache),
        reference_mode="original VAE encoding at every step",
        loss=history,
        equal_losses=int(np.count_nonzero(changes == 0)),
        max_loss_delta=float(changes.max()),
        elements=delta.numel(),
        different=int(torch.count_nonzero(delta)),
        max_embedding_delta=delta.max().item(),
        mean_embedding_delta=delta.mean().item(),
    )
    dump(dest, result)
    print({k: v for k, v in result.items() if k not in ("loss", "config")})


def main():
    setup()
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("work", "run", "mvtec", "model"):
        ap.add_argument("--" + key, required=True, type=Path)
    ap.add_argument(
        "--refit", action="store_true", help="also rerun the cached implementation on this device"
    )
    ap.add_argument("--strict", action="store_true", help="compare in a separate deterministic process")
    ap.add_argument("--ref", default="grid/bent/002")
    ap.add_argument("--device", default="cuda:0")
    replay(ap.parse_args())


if __name__ == "__main__":
    main()
