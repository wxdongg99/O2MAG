"""Fit a missing AnomalyDiffusion mask embedding, then sample extra candidates.

Run in the original AD environment. No O2MAG, CLIP editing, ground-truth substitutions or Qwen here.
Keep a frozen posterior per training image, sampling it anew at every update.
"""

import argparse
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
import torch


def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def fit(net, native, config, args):
    ds = native.Personalized_mvtec_mask(
        str(args.mvtec), args.product, args.defect, repeats=2000, size=256
    )
    b = int(config.data.params.batch_size)
    n = len(ds.mask_files)
    support = {Path(f).name: digest(Path(f)) for f in ds.mask_files}
    expected = sorted((args.mvtec / args.product / "ground_truth" / args.defect).glob("*_mask.png"))
    if [p.name for p in expected[: len(expected) // 3]] != list(support):
        raise ValueError("Reference split")
    if b != 4 or not n or len(ds) % b:
        raise ValueError("Wrong batch")
    net.train()
    # The upstream custom activation checkpoint cannot receive non-tensor arguments
    # on all Torch versions. Computing the same forward once is sufficient.
    for block in net.model.modules():
        if hasattr(block, "use_checkpoint"):
            block.use_checkpoint = False
        if isinstance(getattr(block, "checkpoint", None), bool):
            block.checkpoint = False
    net.learning_rate = b * config.model.base_learning_rate
    net.logvar = net.logvar.to(net.device)
    opt = net.configure_optimizers()
    params = list(net.embedding_manager.embedding_parameters())
    if len(params) != 1 or any(t.requires_grad for t in net.model.parameters()):
        raise RuntimeError("Trainable parameters")
    with torch.no_grad():
        x = (
            torch.from_numpy(np.stack([ds[i]["image"] for i in range(n)]))
            .cuda()
            .permute(0, 3, 1, 2)
            .contiguous()
        )
        post = net.encode_first_stage(x)
        mu, sigma = post.mean.detach(), post.std.detach()
    net.first_stage_model.cpu()
    torch.cuda.empty_cache()
    tags = dict(
        product=args.product,
        defect=args.defect,
        seed=23,
        batch=b,
        support=support,
        steps=args.steps,
        lr=net.learning_rate,
        init="crack",
        optimizer="AdamW",
        raw=str(Path.cwd().name),
        model=digest(Path("generate_mask.py")),
    )
    print("train", tags, flush=True)
    output = args.out / "resume.pt"
    start = 0
    order = None
    if output.exists():
        state = torch.load(output, map_location="cpu", weights_only=False)
        if state["spec"] != tags:
            raise ValueError("Wrong resume protocol")
        start = state["step"]
        with torch.no_grad():
            params[0].copy_(state["embedding"])
        opt.load_state_dict(state["opt"])
        torch.set_rng_state(state["torch"])
        torch.cuda.set_rng_state(state["cuda"])
        random.setstate(state["python"])
        order = state["order"]
    from ldm.data.personalized import imagenet_templates_small

    window = 0.0
    for s in range(start, args.steps):
        pos = s * b % len(ds)
        if not pos:
            order = torch.randperm(len(ds)).remainder(n)
        ids = order[pos : pos + b]
        with torch.no_grad():
            latent = net.scale_factor * (mu[ids] + sigma[ids] * torch.randn((b, *mu.shape[1:])).cuda())
        captions = [random.choice(imagenet_templates_small).format("*") for _ in ids]
        opt.zero_grad(set_to_none=True)
        loss, _ = net(latent, captions)
        loss.backward()
        opt.step()
        window = window + loss.detach()
        if s in (0, 9, 99) or (s + 1) % 250 == 0 or s + 1 == args.steps:
            if not torch.isfinite(window).item() or not torch.isfinite(params[0]).all().item():
                raise ValueError("Nonfinite loss")
            print(
                time.strftime("%T"),
                s + 1,
                float(loss),
                torch.cuda.max_memory_allocated() // 2**20,
                flush=True,
            )
            window = 0.0
        if (s + 1) % 1000 == 0 or (s + 1) == args.steps:
            stage = output.with_suffix(".tmp")
            torch.save(
                dict(
                    spec=tags,
                    step=s + 1,
                    embedding=params[0].detach().cpu(),
                    opt=opt.state_dict(),
                    order=order,
                    torch=torch.get_rng_state(),
                    cuda=torch.cuda.get_rng_state(),
                    python=random.getstate(),
                ),
                stage,
            )
            stage.replace(output)
    net.embedding_manager.save(str(args.out / "embeddings.pt"))
    (args.out / "training.json").write_text(json.dumps(tags, indent=2))
    net.first_stage_model.cuda()
    return ds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--mvtec", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--product", required=True)
    parser.add_argument("--defect", required=True)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--steps", type=int, default=30001)
    parser.add_argument("--mem", type=int, default=14000)
    args = parser.parse_args()
    args.out = args.out.resolve()
    args.mvtec = args.mvtec.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.out / "results.json").exists():
        raise FileExistsError("Already sampled")
    os.chdir(args.source)
    sys.path.insert(0, str(Path.cwd()))
    import generate_mask as native

    random.seed(23)
    np.random.seed(23)
    torch.manual_seed(23)
    free, total = torch.cuda.mem_get_info()
    if free < (args.mem + 1000) * 2**20:
        raise ValueError("Insufficient GPU")
    torch.cuda.set_per_process_memory_fraction(args.mem * 2**20 / total)
    cfg = native.OmegaConf.load("configs/latent-diffusion/txt2img-1p4B-finetune.yaml")
    cfg.model.params.personalization_config.params.initializer_words[0] = "crack"
    net = native.load_model_from_config(cfg, "./models/ldm/text2img-large/model.ckpt").cuda()
    ds = fit(net, native, cfg, args)
    seed = 81375
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    net.eval().requires_grad_(False)
    records = []
    seen = set()
    with torch.no_grad(), net.ema_scope():
        for i, batch in enumerate(native.DataLoader(ds, batch_size=8, shuffle=False, drop_last=True)):
            y = net.log_images(
                batch, sample=True, inpaint=False, unconditional_only=True, ddim_steps=100
            )
            for j, x in enumerate(y["samples_scaled"]):
                m = (x.mean(0).unsqueeze(0) > 0.8).float()
                if not native.check_mask(m) or not m.any():
                    continue
                f = args.out / f"{8 * i + j:05}.jpg"
                native.save_image(m, str(f))
                with Image.open(f) as im:
                    mask = np.asarray(im.convert("L")) > 127
                if mask.shape != (256, 256):
                    raise ValueError("Invalid mask")
                key = hashlib.sha256(np.packbits(mask)).hexdigest()
                if mask[::4, ::4].any() and not mask[::4, ::4].all():
                    seen.add(key)
                records.append(dict(name=f.name, sha=digest(f), pixels=key))
            print(time.strftime("%T"), args.defect, i, len(seen), args.count, flush=True)
            if len(seen) >= args.count:
                break
    if len(seen) < args.count:
        raise ValueError("Insufficient valid masks")
    data = dict(
        sha=digest(args.out / "embeddings.pt"),
        source="b85297f333ebfc59b3863338445b81363efb9761",
        seed=seed,
        batch=8,
        rows=records,
        training=digest(args.out / "training.json"),
    )
    (args.out / "results.json").write_text(json.dumps(data, indent=2))


if __name__ == "__main__":
    main()
